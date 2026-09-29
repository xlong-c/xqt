"""HyQuant: Hybrid-Precision Quantization for LLM Attention.

Provides:
- Vertical-line token identification (column-wise attention accumulator from tail queries)
- KV cache segmentation into full-precision anchors (top-k vertical lines + local window)
  and compact low-bit prefix
- Staging buffer management for autoregressive generation
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import torch
from torch import Tensor

from xqt.kernels.ops.quantization.oscar import (
    oscar_quantize_int4_packed,
    oscar_rotate,
)


def identify_vertical_line_tokens(
    query_tail: Tensor,
    key_prefix: Tensor,
    window_size: int = 128,
    top_ratio: float = 0.05,
    kv_repeat: int = 1,
) -> Tuple[Tensor, Tensor]:
    """Identify vertical-line tokens from tail prefill queries.

    Computes column-wise attention mass from the last W queries against all
    non-window prefix keys. For GQA models, query heads within each KV group
    are averaged first.

    Args:
        query_tail: [B, H_Q, W, D] or [H_Q, W, D] tail query vectors from prefill.
        key_prefix: [B, H_KV, prefix_len, D] or [H_KV, prefix_len, D] non-window prefix keys.
        window_size: Length of the tail query window (W).
        top_ratio: Fraction of prefix tokens to select as vertical lines (rho, default 0.05).
        kv_repeat: Ratio of query heads to key/value heads (heads_q // heads_kv).

    Returns:
        vertical_indices: [B, H_KV, topk] LongTensor of sorted vertical line indices.
        scores: [B, H_KV, prefix_len] FloatTensor of column attention scores.
    """
    has_batch = query_tail.dim() == 4
    if not has_batch:
        query_tail = query_tail.unsqueeze(0)
        key_prefix = key_prefix.unsqueeze(0)

    B, H_Q, W, D = query_tail.shape
    _, H_KV, prefix_len, _ = key_prefix.shape

    if prefix_len == 0:
        empty_idx = torch.empty((B, H_KV, 0), dtype=torch.long, device=key_prefix.device)
        empty_scores = torch.empty((B, H_KV, 0), dtype=torch.float32, device=key_prefix.device)
        return (empty_idx.squeeze(0), empty_scores.squeeze(0)) if not has_batch else (empty_idx, empty_scores)

    # 1. Average queries across GQA group if applicable: [B, H_KV, W, D]
    if kv_repeat > 1:
        q_grouped = query_tail.view(B, H_KV, kv_repeat, W, D).mean(dim=2)
    else:
        q_grouped = query_tail

    # 2. Mean-pool queries across window: [B, H_KV, 1, D]
    q_mean = q_grouped.mean(dim=2, keepdim=True).to(torch.float32)

    # 3. Inner product with prefix keys: [B, H_KV, 1, D] @ [B, H_KV, D, prefix_len] -> [B, H_KV, prefix_len]
    scores = torch.matmul(q_mean, key_prefix.to(torch.float32).transpose(-2, -1)).squeeze(-2)

    # 4. Select top-rho positions
    topk_count = max(1, min(prefix_len, int(math_floor(top_ratio * prefix_len))))
    _, raw_vidx = scores.topk(topk_count, dim=-1, largest=True, sorted=True)

    # Sort indices in ascending sequence order for coalesced memory access
    vertical_indices, _ = raw_vidx.sort(dim=-1)

    if not has_batch:
        return vertical_indices.squeeze(0), scores.squeeze(0)
    return vertical_indices, scores


def math_floor(x: float) -> int:
    return int(x)


def partition_kv_hyquant(
    keys: Tensor,
    values: Tensor,
    vertical_indices: Tensor,
    window_size: int = 128,
) -> Tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Partition keys and values into vertical-line, window, and compact prefix subsets.

    Args:
        keys: [B, H_KV, N, D]
        values: [B, H_KV, N, D]
        vertical_indices: [B, H_KV, topk] indices within the non-window prefix (0 <= idx < N - W).
        window_size: Local sliding window size W.

    Returns:
        k_topk: [B, H_KV, topk, D] (BF16)
        v_topk: [B, H_KV, topk, D] (BF16)
        k_window: [B, H_KV, W, D] (BF16)
        v_window: [B, H_KV, W, D] (BF16)
        k_compact: [B, H_KV, N - W - topk, D] (BF16, non-topk prefix ready for INT4)
        v_compact: [B, H_KV, N - W - topk, D] (BF16, non-topk prefix ready for INT4)
    """
    B, H_KV, N, D = keys.shape
    device = keys.device
    dtype = keys.dtype

    W = min(window_size, N)
    prefix_len = N - W

    k_window = keys[:, :, -W:, :].contiguous()
    v_window = values[:, :, -W:, :].contiguous()

    if prefix_len == 0:
        empty = torch.empty((B, H_KV, 0, D), device=device, dtype=dtype)
        return empty, empty, k_window, v_window, empty, empty

    k_prefix = keys[:, :, :prefix_len, :]
    v_prefix = values[:, :, :prefix_len, :]
    topk_count = vertical_indices.shape[-1]

    if topk_count > 0:
        # Gather top-k anchors
        gather_d = vertical_indices.unsqueeze(-1).expand(-1, -1, -1, D)
        k_topk = k_prefix.gather(2, gather_d).contiguous()
        v_topk = v_prefix.gather(2, gather_d).contiguous()

        # Build compact prefix containing non-topk positions (avoid double-counting)
        all_pos = torch.arange(prefix_len, device=device, dtype=torch.int64).view(1, 1, prefix_len).expand(B, H_KV, prefix_len)
        marked = all_pos.scatter(2, vertical_indices.to(torch.int64), -1)
        sorted_marked, _ = marked.sort(dim=2)
        compact_idx = sorted_marked[:, :, topk_count:]  # [B, H_KV, prefix_len - topk]

        gather_compact = compact_idx.unsqueeze(-1).expand(-1, -1, -1, D)
        k_compact = k_prefix.gather(2, gather_compact).contiguous()
        v_compact = v_prefix.gather(2, gather_compact).contiguous()
    else:
        empty_topk = torch.empty((B, H_KV, 0, D), device=device, dtype=dtype)
        k_topk, v_topk = empty_topk, empty_topk
        k_compact, v_compact = k_prefix.contiguous(), v_prefix.contiguous()

    return k_topk, v_topk, k_window, v_window, k_compact, v_compact


@dataclass
class HyQuantKVCacheState:
    """In-memory 4-segment KV cache state for HyQuant inference."""

    k_quant_packed: Tensor  # [BH_KV, N_quant, D // 2] int8
    v_quant_packed: Tensor  # [BH_KV, N_quant, D // 2] int8
    k_scale: Tensor         # [BH_KV, N_quant] float32
    v_scale: Tensor         # [BH_KV, N_quant] float32
    k_topk: Tensor          # [BH_KV, N_topk, D] bf16
    v_topk: Tensor          # [BH_KV, N_topk, D] bf16
    k_window: Tensor        # [BH_KV, W, D] bf16
    v_window: Tensor        # [BH_KV, W, D] bf16
    k_staging: Tensor       # [BH_KV, S_staging, D] bf16
    v_staging: Tensor       # [BH_KV, S_staging, D] bf16
    staging_ptr: int = 0
    flush_group_size: int = 128
    use_oscar: bool = False
    hadamard_h: Optional[Tensor] = None

    @classmethod
    def create_from_prefill(
        cls,
        keys: Tensor,
        values: Tensor,
        query_tail: Tensor,
        window_size: int = 128,
        top_ratio: float = 0.05,
        kv_repeat: int = 1,
        use_oscar: bool = False,
        hadamard_h: Optional[Tensor] = None,
        flush_group_size: int = 128,
    ) -> HyQuantKVCacheState:
        """Construct a HyQuant state from full prefill keys/values."""
        B, H_KV, N, D = keys.shape
        BH = B * H_KV
        device = keys.device
        dtype = keys.dtype

        W = min(window_size, N)
        prefix_len = N - W

        if prefix_len > 0:
            k_prefix = keys[:, :, :prefix_len, :]
            vidx, _ = identify_vertical_line_tokens(
                query_tail, k_prefix, window_size=W, top_ratio=top_ratio, kv_repeat=kv_repeat
            )
        else:
            vidx = torch.empty((B, H_KV, 0), dtype=torch.long, device=device)

        k_topk, v_topk, k_win, v_win, k_compact, v_compact = partition_kv_hyquant(
            keys, values, vidx, window_size=W
        )

        # Reshape to [BH, N, D]
        k_topk_bh = k_topk.reshape(BH, -1, D).contiguous()
        v_topk_bh = v_topk.reshape(BH, -1, D).contiguous()
        k_win_bh = k_win.reshape(BH, -1, D).contiguous()
        v_win_bh = v_win.reshape(BH, -1, D).contiguous()

        k_comp_bh = k_compact.reshape(BH, -1, D).contiguous()
        v_comp_bh = v_compact.reshape(BH, -1, D).contiguous()

        # Optional OScaR orthogonal rotation across all KV segments
        if use_oscar and hadamard_h is not None:
            if k_topk_bh.shape[1] > 0:
                k_topk_bh = oscar_rotate(k_topk_bh, hadamard_h)
                v_topk_bh = oscar_rotate(v_topk_bh, hadamard_h)
            if k_win_bh.shape[1] > 0:
                k_win_bh = oscar_rotate(k_win_bh, hadamard_h)
                v_win_bh = oscar_rotate(v_win_bh, hadamard_h)
            if k_comp_bh.shape[1] > 0:
                k_comp_bh = oscar_rotate(k_comp_bh, hadamard_h)
                v_comp_bh = oscar_rotate(v_comp_bh, hadamard_h)

        if k_comp_bh.shape[1] > 0:
            k_packed, k_scale = oscar_quantize_int4_packed(k_comp_bh)
            v_packed, v_scale = oscar_quantize_int4_packed(v_comp_bh)
        else:
            half_d = D // 2
            k_packed = torch.empty((BH, 0, half_d), dtype=torch.int8, device=device)
            v_packed = torch.empty((BH, 0, half_d), dtype=torch.int8, device=device)
            k_scale = torch.empty((BH, 0), dtype=torch.float32, device=device)
            v_scale = torch.empty((BH, 0), dtype=torch.float32, device=device)

        # Pre-allocate staging buffer
        k_staging = torch.zeros((BH, flush_group_size, D), dtype=dtype, device=device)
        v_staging = torch.zeros((BH, flush_group_size, D), dtype=dtype, device=device)

        return cls(
            k_quant_packed=k_packed,
            v_quant_packed=v_packed,
            k_scale=k_scale,
            v_scale=v_scale,
            k_topk=k_topk_bh,
            v_topk=v_topk_bh,
            k_window=k_win_bh,
            v_window=v_win_bh,
            k_staging=k_staging,
            v_staging=v_staging,
            staging_ptr=0,
            flush_group_size=flush_group_size,
            use_oscar=use_oscar,
            hadamard_h=hadamard_h,
        )

    def append_staging(self, k: Tensor, v: Tensor) -> None:
        """Append a newly generated token to staging buffer (BH, 1, D)."""
        BH, S, D = k.shape
        if self.use_oscar and self.hadamard_h is not None:
            k = oscar_rotate(k, self.hadamard_h)
            v = oscar_rotate(v, self.hadamard_h)

        if self.staging_ptr + S <= self.flush_group_size:
            self.k_staging[:, self.staging_ptr : self.staging_ptr + S, :] = k
            self.v_staging[:, self.staging_ptr : self.staging_ptr + S, :] = v
            self.staging_ptr += S
            if self.staging_ptr == self.flush_group_size:
                self.flush_staging()
        else:
            # Flush existing staging buffer to quantized prefix
            self.flush_staging()
            self.k_staging[:, :S, :] = k
            self.v_staging[:, :S, :] = v
            self.staging_ptr = S

    def flush_staging(self) -> None:
        """Quantize the active staging buffer and append to quantized prefix."""
        if self.staging_ptr == 0:
            return
        active_k = self.k_staging[:, : self.staging_ptr, :].contiguous()
        active_v = self.v_staging[:, : self.staging_ptr, :].contiguous()

        new_kp, new_ks = oscar_quantize_int4_packed(active_k)
        new_vp, new_vs = oscar_quantize_int4_packed(active_v)

        self.k_quant_packed = torch.cat([self.k_quant_packed, new_kp], dim=1)
        self.v_quant_packed = torch.cat([self.v_quant_packed, new_vp], dim=1)
        self.k_scale = torch.cat([self.k_scale, new_ks], dim=1)
        self.v_scale = torch.cat([self.v_scale, new_vs], dim=1)
        self.staging_ptr = 0
