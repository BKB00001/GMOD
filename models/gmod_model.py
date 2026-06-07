# works/sl_model_ortho.py
# -*- coding: utf-8 -*-
import torch
import torch.nn.functional as F


def _make_mlp(in_dim: int, mid_dim: int, out_dim: int):
    return torch.nn.Sequential(
        torch.nn.Dropout(),
        torch.nn.Linear(in_dim, mid_dim),
        torch.nn.ReLU(),
        torch.nn.Linear(mid_dim, mid_dim),
        torch.nn.ReLU(),
        torch.nn.Linear(mid_dim, out_dim),
    )


def _make_decoder(in_dim: int, mid_dim: int, out_dim: int):
    """简单的 MLP 解码器，用于从 embeddings 重建原始输入特征"""
    return torch.nn.Sequential(
        torch.nn.Linear(in_dim, mid_dim),
        torch.nn.ReLU(),
        torch.nn.Linear(mid_dim, mid_dim),
        torch.nn.ReLU(),
        torch.nn.Linear(mid_dim, out_dim),
    )


class GMODModel(torch.nn.Module):
    def __init__(
        self,
        voice_size=192,
        face_size=512,
        mid_dim=256,
        embedding_size=128,
        shared_id=True,
        shared_nuisance=False,
    ):
        super().__init__()

        # --- Encoders ---
        # 1. Identity Encoders
        if shared_id:
            id_rare = _make_mlp(mid_dim, mid_dim, embedding_size)
            voice_id_rare = id_rare
            face_id_rare = id_rare
        else:
            voice_id_rare = _make_mlp(mid_dim, mid_dim, embedding_size)
            face_id_rare = _make_mlp(mid_dim, mid_dim, embedding_size)

        self.voice_encoder = torch.nn.Sequential(
            torch.nn.Dropout(),
            torch.nn.Linear(voice_size, mid_dim),
            torch.nn.ReLU(),
            voice_id_rare
        )
        self.face_encoder = torch.nn.Sequential(
            torch.nn.Dropout(),
            torch.nn.Linear(face_size, mid_dim),
            torch.nn.ReLU(),
            face_id_rare
        )

        # 2. Nuisance Encoders
        if shared_nuisance:
            n_rare = _make_mlp(mid_dim, mid_dim, embedding_size)
            voice_n_rare = n_rare
            face_n_rare = n_rare
        else:
            voice_n_rare = _make_mlp(mid_dim, mid_dim, embedding_size)
            face_n_rare = _make_mlp(mid_dim, mid_dim, embedding_size)

        self.voice_n_encoder = torch.nn.Sequential(
            torch.nn.Dropout(),
            torch.nn.Linear(voice_size, mid_dim),
            torch.nn.ReLU(),
            voice_n_rare
        )
        self.face_n_encoder = torch.nn.Sequential(
            torch.nn.Dropout(),
            torch.nn.Linear(face_size, mid_dim),
            torch.nn.ReLU(),
            face_n_rare
        )

        self.v_decoder = _make_decoder(embedding_size * 2, mid_dim, voice_size)
        self.f_decoder = _make_decoder(embedding_size * 2, mid_dim, face_size)


    def forward(self, voice_data, face_data, need_nuisance: bool = False):
        # 1. Encode
        v_id = self.voice_encoder(voice_data)
        f_id = self.face_encoder(face_data)

        if not need_nuisance:
            return v_id, f_id
        
        v_n = self.voice_n_encoder(voice_data)
        f_n = self.face_n_encoder(face_data)

        # 2. Reconstruct
        v_emb_cat = torch.cat([v_id, v_n], dim=1)
        f_emb_cat = torch.cat([f_id, f_n], dim=1)

        v_rec = self.v_decoder(v_emb_cat)
        f_rec = self.f_decoder(f_emb_cat)

        return v_id, f_id, v_n, f_n, v_rec, f_rec