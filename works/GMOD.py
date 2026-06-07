import os
import sys
import random
import numpy as np
from typing import List, Dict, Tuple

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

from utils import my_parser, seed_util, wb_util, model_util, pickle_util
from utils.eval_shortcut import Cut
from utils.eva_emb_full import EmbEva
from utils.config import face_emb_dict, voice_emb_dict
from utils.path_util import look_up

from loaders import v5_voxceleb_cluster_ordered_loader
from models import gmod_model
import faiss
import json

def orthogonal_disentangle_loss(v_id, f_id, v_n, f_n, eps: float = 1e-8):
    # L2 normalize
    v_idn = F.normalize(v_id, p=2, dim=1, eps=eps)
    f_idn = F.normalize(f_id, p=2, dim=1, eps=eps)
    v_nn  = F.normalize(v_n,  p=2, dim=1, eps=eps)
    f_nn  = F.normalize(f_n,  p=2, dim=1, eps=eps)

    # per-sample dot
    v_dot = (v_idn * v_nn).sum(dim=1)  # (B,)
    f_dot = (f_idn * f_nn).sum(dim=1)  # (B,)

    loss = (v_dot ** 2).mean() + (f_dot ** 2).mean()

    return loss



# =========================================================
# movie -> instance index
# =========================================================
def build_movie_index():
    name2movies = pickle_util.read_pickle(look_up("./dataset/info/name2movies.pkl"))
    train_names = pickle_util.read_pickle(look_up("./dataset/info/train_valid_test_names.pkl"))["train"]

    movie2wavs: Dict[str, List[str]] = {}
    movie2jpgs: Dict[str, List[str]] = {}

    for name in train_names:
        for mv in name2movies[name]:
            for wav in mv["wavs"]:
                movie = "/".join(wav.split("/")[:2])
                movie2wavs.setdefault(movie, []).append(wav)
            for jpg in mv["jpgs"]:
                movie = "/".join(jpg.split("/")[:2])
                movie2jpgs.setdefault(movie, []).append(jpg)

    valid = set(movie2wavs.keys()) & set(movie2jpgs.keys())
    movie2wavs = {m: movie2wavs[m] for m in valid}
    movie2jpgs = {m: movie2jpgs[m] for m in valid}
    return movie2wavs, movie2jpgs


def sample_feat(bank: Dict, keys: List[str]) -> torch.Tensor:
    k = random.choice(keys)
    x = bank[k]
    if isinstance(x, np.ndarray):
        return torch.from_numpy(x).float()
    if torch.is_tensor(x):
        return x.float()
    return torch.tensor(x, dtype=torch.float32)


# =========================================================
# Mining utilities
# =========================================================
def l2n(x: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    return F.normalize(x, dim=1, eps=eps)


def _l2norm_np(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    x = x.astype(np.float32, copy=False)
    n = np.linalg.norm(x, axis=1, keepdims=True)
    n = np.maximum(n, eps)
    return x / n

def mine_v2f_graph_faiss(emb_v: np.ndarray,
                         emb_f: np.ndarray,
                         top_p: int):
    top_p = max(2, int(top_p))
    topk = top_p - 1  

    Vn = _l2norm_np(emb_v)
    Fn = _l2norm_np(emb_f)

    d = Fn.shape[1]
    index = faiss.IndexFlatIP(d)
    index.add(Fn)

    sim, idx = index.search(Vn, topk)  
    N = idx.shape[0]
    pos_v2f = [[] for _ in range(N)]
    pos_f2v = [[] for _ in range(N)]

    for i in range(N):
        neigh = idx[i].tolist()
        pos = [i] + neigh
        pos_v2f[i] = pos
        for j in pos:
            pos_f2v[j].append(i)

    for j in range(N):
        if j not in pos_f2v[j]:
            pos_f2v[j].append(j)

    return pos_v2f, pos_f2v


def mine_f2v_graph_faiss(emb_v: np.ndarray,
                         emb_f: np.ndarray,
                         top_p: int):
    
    top_p = max(2, int(top_p))
    topk = top_p - 1

    Vn = _l2norm_np(emb_v)
    Fn = _l2norm_np(emb_f)

    d = Vn.shape[1]
    index = faiss.IndexFlatIP(d)
    index.add(Vn)

    sim, idx = index.search(Fn, topk) 

    N = idx.shape[0]
    pos_f2v = [[] for _ in range(N)]
    pos_v2f = [[] for _ in range(N)]

    for j in range(N):
        neigh = idx[j].tolist()
        pos = [j] + neigh
        pos_f2v[j] = pos
        for i in pos:
            pos_v2f[i].append(j)

    for i in range(N):
        if i not in pos_v2f[i]:
            pos_v2f[i].append(i)

    return pos_v2f, pos_f2v


def mine_bidir_graph_faiss(emb_v: np.ndarray,
                           emb_f: np.ndarray,
                           top_p: int):
    
    # V->F
    pos_v2f_a, pos_f2v_a = mine_v2f_graph_faiss(emb_v, emb_f, top_p)
    # F->V
    pos_v2f_b, pos_f2v_b = mine_f2v_graph_faiss(emb_v, emb_f, top_p)

    pos_v2f = pos_v2f_a      
    pos_f2v = pos_f2v_b     

    N = len(pos_v2f)
    for i in range(N):
        if i not in pos_v2f[i]:
            pos_v2f[i].insert(0, i)
        if i not in pos_f2v[i]:
            pos_f2v[i].append(i)

    return pos_v2f, pos_f2v


# =========================================================
# Dataset: sample (v_feat, f_feat, idx) for same movie
# =========================================================
class MovieDataset(Dataset):
    def __init__(self, movies: List[str], movie2wavs, movie2jpgs, full_length: int = None):
        self.movies = movies
        self.movie2wavs = movie2wavs
        self.movie2jpgs = movie2jpgs
        self.full_length = full_length
        self.N = len(movies)

    def __len__(self):
        return self.full_length if self.full_length is not None else self.N

    def __getitem__(self, idx):
        if self.full_length is not None:
            gidx = random.randrange(self.N)
        else:
            gidx = idx
        m = self.movies[gidx]
        v = sample_feat(voice_emb_dict, self.movie2wavs[m])
        f = sample_feat(face_emb_dict, self.movie2jpgs[m])
        return v, f, gidx


# =========================================================
# Multi-positive InfoNCE
# =========================================================
def mp_infonce(logits: torch.Tensor, pos_mask: torch.Tensor) -> torch.Tensor:

    lse_all = torch.logsumexp(logits, dim=1)
    neg_inf = torch.tensor(-1e9, device=logits.device, dtype=logits.dtype)
    logits_pos = torch.where(pos_mask, logits, neg_inf)
    lse_pos = torch.logsumexp(logits_pos, dim=1)
    return (lse_all - lse_pos).mean()


class MPBiInfoNCE(nn.Module):
    def __init__(self, temperature: float = 0.07):
        super().__init__()
        self.temperature = temperature

    def forward(self, V, Fm, mask_v2f, mask_f2v):
        logits = (V @ Fm.t()) / self.temperature
        loss_v2f = mp_infonce(logits, mask_v2f)
        loss_f2v = mp_infonce(logits.t(), mask_f2v)
        return 0.5 * (loss_v2f + loss_f2v)


@torch.no_grad()
def build_masks(batch_idx: torch.Tensor, pos_v2f, pos_f2v):
    idx = batch_idx.detach().cpu().tolist()
    B = len(idx)
    g2b = {g: b for b, g in enumerate(idx)}

    # 构造正样本 mask
    mv = torch.zeros((B, B), dtype=torch.bool)
    mf = torch.zeros((B, B), dtype=torch.bool)

    for b_i, g_i in enumerate(idx):
        for g_j in pos_v2f[g_i]:
            if g_j in g2b:
                mv[b_i, g2b[g_j]] = True
        if not mv[b_i].any():
            mv[b_i, b_i] = True

        for g_j in pos_f2v[g_i]:
            if g_j in g2b:
                mf[b_i, g2b[g_j]] = True
        if not mf[b_i].any():
            mf[b_i, b_i] = True
    return mv.cuda(non_blocking=True), mf.cuda(non_blocking=True)

# =========================================================
# Train / Mine
# =========================================================
@torch.no_grad()
def mine_epoch(epo: int):
    model.eval()
    keys, emb_all, emb_v, emb_f = v5_voxceleb_cluster_ordered_loader.extract_embeddings(
        face_emb_dict, voice_emb_dict, model
    )

    top_p = args.top_p
    if args.top_p_end > 0 and args.top_p_end < args.top_p:
        t = min(1.0, epo / max(1, args.top_p_ramp))
        top_p = int(round(args.top_p * (1 - t) + args.top_p_end * t))

    pos_v2f, pos_f2v = mine_v2f_graph_faiss(
        emb_v=emb_v,
        emb_f=emb_f,
        top_p=top_p
    )


    return keys, pos_v2f, pos_f2v


def train_epoch(epo: int, keys_use, pos_v2f, pos_f2v, movie2wavs, movie2jpgs):
    model.train()
    full_length = args.batch_per_epoch * args.batch_size if getattr(args, "batch_per_epoch", 0) > 0 else None
    ds = MovieDataset(keys_use, movie2wavs, movie2jpgs, full_length=full_length)
    dl = DataLoader(ds, batch_size=args.batch_size, shuffle=True,
                    drop_last=True, pin_memory=True)

    for v_raw, f_raw, bidx in dl:
        v_raw = v_raw.cuda(non_blocking=True)
        f_raw = f_raw.cuda(non_blocking=True)
        bidx = bidx.cuda(non_blocking=True)

        optimizer.zero_grad()
        v_id, f_id, v_n, f_n, v_rec, f_rec = model(v_raw, f_raw, need_nuisance=True)

        V = l2n(v_id)
        Fm = l2n(f_id)
        mv, mf = build_masks(bidx, pos_v2f, pos_f2v)

        loss_ortho = orthogonal_disentangle_loss(v_id, f_id, v_n, f_n)
        loss_rec_v = F.mse_loss(v_rec, v_raw)
        loss_rec_f = F.mse_loss(f_rec, f_raw)
        loss_rec = loss_rec_v + loss_rec_f
        loss = mp_loss(V, Fm, mv, mf)
        
        full_loss = args.lambda_nce * loss + args.lambda_ortho * loss_ortho + args.lambda_rec * loss_rec

        full_loss.backward()
        optimizer.step()

        global_step[0] += 1
        if global_step[0] % 50 == 0:
            log = {
                "train/epoch": epo,
                "train/step": global_step[0],
                "train/loss_mp": float(loss.item()),
                "train/loss_ortho": float(loss_ortho.item()),
                "train/loss_rec": float(loss_rec.item()),
                "train/loss_full": float(full_loss.item())
            }
            print(log)
            wb_util.log(log)

        if global_step[0] % args.eval_step == 0:
            if eval_cut.eval_short_cut():
                return True
    return False


def main():
    seed_util.set_seed(args.seed)

    global model, optimizer, mp_loss, eval_cut, global_step
    model = gmod_model.GMODModel().cuda()
    if args.load_model and os.path.exists(args.load_model):
        model_util.load_model(args.load_model, model, strict=True)

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    mp_loss = MPBiInfoNCE(temperature=args.temperature).cuda()

    emb_eva = EmbEva()
    eval_cut = Cut(emb_eva, model, args)
    global_step = [0]

    movie2wavs, movie2jpgs = build_movie_index()
    print(f"[Index] movies_with_both_modalities={len(movie2wavs)}")

    for epo in range(args.epoch):
        keys_use, pos_v2f, pos_f2v = mine_epoch(epo)

        stop = train_epoch(epo, keys_use, pos_v2f, pos_f2v, movie2wavs, movie2jpgs)
        if stop:
            return


if __name__ == "__main__":
    parser = my_parser.MyParser(epoch=200, batch_size=256, model_save_folder="./output/", early_stop=10)
    parser.custom({
        # ===== mining =====
        "batch_per_epoch": 0, 
        "top_p": 20,         
        "top_p_end": 8,       
        "top_p_ramp": 20,

        "min_deg": 3,         

        # ===== train =====
        "temperature": 0.07,
        "eval_step": 200,
        "lambda_ortho": 0.1,    
        "lambda_rec": 1.0,     
        "lambda_nce": 1.0,    

        "load_model": "",
    })
    parser.use_wb("GMOD", "gmod")
    
    args = parser.parse()
    main()