from __future__ import annotations

import torch
from torch import nn

from xqt.model.minicpm5_paroquant import (
    apply_paroquant_minicpm5,
    build_paroquant_rotation_from_stats,
)


def test_paroquant_givens_rotation_is_strictly_orthogonal() -> None:
    dim = 64
    acts = torch.randn(32, dim)
    rot, pairs, angles = build_paroquant_rotation_from_stats(dim, acts)

    assert rot.shape == (dim, dim)
    assert pairs.shape == (dim // 2, 2)
    assert angles.shape == (dim // 2,)

    eye = torch.eye(dim, dtype=rot.dtype)
    assert torch.allclose(rot @ rot.T, eye, atol=1e-12, rtol=1e-12)
    assert torch.allclose(rot.T @ rot, eye, atol=1e-12, rtol=1e-12)


class DummyLayer(nn.Module):
    def __init__(self, hidden: int):
        super().__init__()
        self.self_attn = nn.Module()
        self.self_attn.q_proj = nn.Linear(hidden, hidden, bias=False)
        self.self_attn.k_proj = nn.Linear(hidden, hidden, bias=False)
        self.self_attn.v_proj = nn.Linear(hidden, hidden, bias=False)
        self.self_attn.o_proj = nn.Linear(hidden, hidden, bias=False)
        self.mlp = nn.Module()
        self.mlp.gate_proj = nn.Linear(hidden, hidden * 2, bias=False)
        self.mlp.up_proj = nn.Linear(hidden, hidden * 2, bias=False)
        self.mlp.down_proj = nn.Linear(hidden * 2, hidden, bias=False)
        self.input_layernorm = nn.LayerNorm(hidden)
        self.post_attention_layernorm = nn.LayerNorm(hidden)


class DummyModel(nn.Module):
    def __init__(self, hidden: int = 64):
        super().__init__()
        self.config = type("Config", (), {"hidden_size": hidden})()
        self.model = nn.Module()
        self.model.embed_tokens = nn.Embedding(100, hidden)
        self.model.norm = nn.LayerNorm(hidden)
        self.model.layers = nn.ModuleList([DummyLayer(hidden), DummyLayer(hidden)])
        self.lm_head = nn.Linear(hidden, 100, bias=False)


def test_apply_paroquant_minicpm5_dummy() -> None:
    model = DummyModel(64)
    acts = torch.randn(16, 64)
    report = apply_paroquant_minicpm5(model, activations=acts, fuse_norms=True)

    assert report.hidden_size == 64
    assert report.num_pairs == 32
    assert report.transformed_linear_count == 15  # lm_head + 2*(5+2)
    assert hasattr(model, "_xqt_paroquant_report")
