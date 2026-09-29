"""OScaR (Orthogonalized Scaled Cache Rotation / Omni-Token Scaling) primitives.

Implements Hadamard-based orthogonal rotation to eliminate KV cache activation outliers,
paired with token-wise symmetric quantization (INT4 packed or INT8) and exact inner-product preservation.
"""

from __future__ import annotations

import math
from typing import Tuple

import torch
from torch import Tensor

from xqt.core.errors import XQTBackendError


def hadamard_matrix(
    n: int,
    device: torch.device | str = "cuda",
    dtype: torch.dtype = torch.bfloat16,
) -> Tensor:
    """Generate normalized Hadamard matrix H_n where H_n @ H_n^T = I.

    Args:
        n: Dimension (must be a positive power of 2).
        device: Target torch device.
        dtype: Output tensor data type.

    Returns:
        [n, n] symmetric orthogonal tensor.
    """
    if n < 1 or (n & (n - 1)) != 0:
        raise ValueError(f"Hadamard dimension must be a power of 2, got {n}")
    h = torch.tensor([[1.0]], device=device, dtype=torch.float32)
    while h.shape[0] < n:
        h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
    h = h / math.sqrt(n)
    return h.to(dtype)


def oscar_rotate(x: Tensor, H: Tensor) -> Tensor:
    """Rotate tensor along its last dimension using orthogonal matrix H.

    Supports arbitrary leading dimensions: [..., D] @ [D, D] -> [..., D].
    """
    if x.shape[-1] != H.shape[0] or H.shape[0] != H.shape[1]:
        raise ValueError(
            f"Shape mismatch in oscar_rotate: x.shape={x.shape}, H.shape={H.shape}"
        )
    return torch.matmul(x, H)


def oscar_unrotate(x: Tensor, H: Tensor) -> Tensor:
    """Apply inverse orthogonal rotation along last dimension (x @ H.T)."""
    if x.shape[-1] != H.shape[1] or H.shape[0] != H.shape[1]:
        raise ValueError(
            f"Shape mismatch in oscar_unrotate: x.shape={x.shape}, H.shape={H.shape}"
        )
    return torch.matmul(x, H.transpose(0, 1))


def oscar_quantize_int4_packed(x: Tensor) -> Tuple[Tensor, Tensor]:
    """Token-wise symmetric INT4 quantization with 2-nibbles-per-byte packing.

    Channel packing convention:
      - Lower half channels [..., :D//2] in low nibble (bits 0..3)
      - Upper half channels [..., D//2:] in high nibble (bits 4..7)

    Args:
        x: Float or bfloat16 tensor of shape [..., D], where D is even.

    Returns:
        packed: int8 tensor of shape [..., D // 2]
        scale: float32 tensor of shape [...] containing per-token scale
    """
    d = x.shape[-1]
    if d % 2 != 0:
        raise ValueError(f"oscar_quantize_int4_packed requires even dimension, got {d}")
    half_d = d // 2

    x_f = x.to(torch.float32)
    scale = (x_f.abs().amax(dim=-1) / 7.0).clamp_min(1e-8)
    q = (x_f / scale.unsqueeze(-1)).round().clamp(-8, 7).to(torch.int8)

    q1 = q[..., :half_d]
    q2 = q[..., half_d:]
    packed = (q1 & 0x0F) | ((q2 & 0x0F) << 4)
    return packed.contiguous(), scale


def oscar_unpack_int4(
    packed: Tensor,
    scale: Tensor,
    head_dim: int,
    dtype: torch.dtype = torch.bfloat16,
) -> Tensor:
    """Dequantize packed INT4 tensor back to floating point.

    Args:
        packed: int8 tensor of shape [..., head_dim // 2]
        scale: scale tensor of shape [...]
        head_dim: original head dimension (must equal packed.shape[-1] * 2)
        dtype: target output floating point data type

    Returns:
        Tensor of shape [..., head_dim] in specified dtype
    """
    if packed.shape[-1] * 2 != head_dim:
        raise ValueError(
            f"packed dim {packed.shape[-1]} does not match head_dim // 2 for head_dim={head_dim}"
        )
    half_d = head_dim // 2

    u = packed.to(torch.int32) & 0xFF
    low = u & 0x0F
    high = u >> 4

    # Sign extend from 4-bit to 32-bit: if bit 3 is set (val >= 8), subtract 16
    q1 = torch.where(low >= 8, low - 16, low).to(torch.float32)
    q2 = torch.where(high >= 8, high - 16, high).to(torch.float32)

    scale_f = scale.to(torch.float32).unsqueeze(-1)
    out1 = q1 * scale_f
    out2 = q2 * scale_f

    out = torch.cat([out1, out2], dim=-1)
    return out.to(dtype)


def oscar_quantize_int8(x: Tensor) -> Tuple[Tensor, Tensor]:
    """Token-wise symmetric INT8 quantization.

    Args:
        x: [..., D] float or bfloat16 tensor

    Returns:
        q: [..., D] int8 tensor
        scale: [...] float32 per-token scale
    """
    x_f = x.to(torch.float32)
    scale = (x_f.abs().amax(dim=-1) / 127.0).clamp_min(1e-8)
    q = (x_f / scale.unsqueeze(-1)).round().clamp(-128, 127).to(torch.int8)
    return q.contiguous(), scale


def oscar_dequantize_int8(
    q: Tensor,
    scale: Tensor,
    dtype: torch.dtype = torch.bfloat16,
) -> Tensor:
    """Dequantize INT8 tensor back to float."""
    q_f = q.to(torch.float32)
    scale_f = scale.to(torch.float32).unsqueeze(-1)
    return (q_f * scale_f).to(dtype)
