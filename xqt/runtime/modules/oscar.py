"""OScaR (Orthogonalized Scaled Cache Rotation) Runtime Attention Module.

Provides runtime orchestration for Hadamard-rotated KV cache compression (INT4/INT8)
with exact inner-product preservation and Tensor Core fused decoding.
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch
from torch import Tensor, nn

from xqt.core.errors import XQTBackendError
from xqt.kernels.ops.quantization.oscar import (
    hadamard_matrix,
    oscar_rotate,
    oscar_unrotate,
    oscar_quantize_int4_packed,
    oscar_quantize_int8,
)
from xqt.kernels.ops._impl.triton.decode_kernels import (
    decode_attention_forward_triton_tc,
    pack_write_kv_int4_triton,
    rope_write_qkv_int8_triton,
)


class OscarKVCache:
    """Manages an OScaR-compressed KV cache buffer on GPU."""

    def __init__(
        self,
        kv_heads: int,
        max_len: int,
        head_dim: int,
        bits: int = 4,
        device: torch.device | str = "cuda",
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        if bits not in {4, 8}:
            raise ValueError(f"OScaR KV cache supports bits in {{4, 8}}, got {bits}")
        if head_dim % 2 != 0:
            raise ValueError(f"head_dim must be even, got {head_dim}")

        self.kv_heads = kv_heads
        self.max_len = max_len
        self.head_dim = head_dim
        self.bits = bits
        self.device = device
        self.dtype = dtype

        self.H = hadamard_matrix(head_dim, device=device, dtype=dtype)

        if bits == 4:
            half_dim = head_dim // 2
            self.k_cache = torch.zeros((1, kv_heads, max_len, half_dim), dtype=torch.int8, device=device)
            self.v_cache = torch.zeros((1, kv_heads, max_len, half_dim), dtype=torch.int8, device=device)
        else:
            self.k_cache = torch.zeros((1, kv_heads, max_len, head_dim), dtype=torch.int8, device=device)
            self.v_cache = torch.zeros((1, kv_heads, max_len, head_dim), dtype=torch.int8, device=device)

        self.k_scale = torch.zeros((1, kv_heads, max_len), dtype=torch.float32, device=device)
        self.v_scale = torch.zeros((1, kv_heads, max_len), dtype=torch.float32, device=device)

    def write_token(
        self,
        k: Tensor,
        v: Tensor,
        position: Tensor,
    ) -> None:
        """Rotate and write a single step's KV into the cache."""
        k_rot = oscar_rotate(k, self.H)
        v_rot = oscar_rotate(v, self.H)

        if self.bits == 4:
            pack_write_kv_int4_triton(
                k_rot,
                v_rot,
                self.k_cache,
                self.v_cache,
                self.k_scale,
                self.v_scale,
                position,
            )
        else:
            kv_h = k_rot.shape[1]
            pos_val = int(position.item())
            kp, ks = oscar_quantize_int8(k_rot)
            vp, vs = oscar_quantize_int8(v_rot)
            self.k_cache[:, :, pos_val, :] = kp.reshape(1, kv_h, self.head_dim)
            self.v_cache[:, :, pos_val, :] = vp.reshape(1, kv_h, self.head_dim)
            self.k_scale[:, :, pos_val] = ks.reshape(1, kv_h)
            self.v_scale[:, :, pos_val] = vs.reshape(1, kv_h)

    def decode_attention(
        self,
        q: Tensor,
        valid_len: Tensor,
        splits: int = 16,
    ) -> Tensor:
        """Perform rotated Tensor-Core decode attention and unrotate output."""
        q_rot = oscar_rotate(q, self.H)
        out_rot = decode_attention_forward_triton_tc(
            q_rot,
            self.k_cache,
            self.v_cache,
            valid_len,
            k_scale=self.k_scale,
            v_scale=self.v_scale,
            splits=splits,
        )
        out = oscar_unrotate(out_rot, self.H)
        return out
