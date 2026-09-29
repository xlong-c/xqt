"""HyQuant Triton Fused Split-K Decode Attention Kernels.

Implements fused split-K Flash-Decoding with Tensor Core multi-head batching:
- Splits 0..S-1: Scan token-wise packed INT4 KV cache chunks on Tensor Cores
- Split S: Scan merged full-precision (BF16/FP16) KV cache (top-k + staging + window)
- Unified online-softmax reduce kernel across all splits
"""

from __future__ import annotations

from functools import lru_cache
import math
from typing import Optional, Tuple

import torch
import triton
import triton.language as tl
from torch import Tensor

from xqt.core.errors import XQTBackendError


@lru_cache(maxsize=2048)
def _cached_device_len(val: int, device: torch.device) -> torch.Tensor:
    return torch.tensor([val], dtype=torch.int32, device=device)



@triton.jit
def _hyquant_splitk_partial_kernel(
    Q_ptr,
    K_packed_ptr,
    V_packed_ptr,
    K_scale_ptr,
    V_scale_ptr,
    K_bf16_ptr,
    V_bf16_ptr,
    part_max_ptr,
    part_sum_ptr,
    part_acc_ptr,
    sm_scale,
    stride_q_h,
    stride_q_d,
    stride_kp_kv,
    stride_kp_n,
    stride_kp_d,
    stride_vp_kv,
    stride_vp_n,
    stride_vp_d,
    stride_ks_kv,
    stride_ks_n,
    stride_vs_kv,
    stride_vs_n,
    stride_kb_kv,
    stride_kb_n,
    stride_kb_d,
    stride_vb_kv,
    stride_vb_n,
    stride_vb_d,
    stride_pm_h,
    stride_pm_s,
    stride_ps_h,
    stride_ps_s,
    stride_pa_h,
    stride_pa_s,
    stride_pa_d,
    N_quant,
    N_bf16,
    HEAD_DIM: tl.constexpr,
    HALF_DIM: tl.constexpr,
    KV_REPEAT: tl.constexpr,
    BM: tl.constexpr,
    BLOCK_QUANT: tl.constexpr,
    BLOCK_BF16: tl.constexpr,
    S_SPLIT: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    TOKENS_PER_SPLIT: tl.constexpr,
):
    """Partial attention accumulator kernel for both quantized and BF16 segments.

    Grid: (kv_heads, NUM_SPLITS)
    """
    kv_head = tl.program_id(0)
    split_id = tl.program_id(1)

    offs_m = tl.arange(0, BM)
    offs_d = tl.arange(0, HEAD_DIM)
    offs_half = tl.arange(0, HALF_DIM)
    row_valid = offs_m < KV_REPEAT
    head_ids = kv_head * KV_REPEAT + offs_m

    # -------------------------------------------------------------
    # Case A: Quantized Prefix Chunk (split_id < S_SPLIT)
    # -------------------------------------------------------------
    if split_id < S_SPLIT:
        start_token = split_id * TOKENS_PER_SPLIT
        end_token = tl.minimum(start_token + TOKENS_PER_SPLIT, N_quant)

        # Load Q split into upper and lower half
        q1 = tl.load(
            Q_ptr + head_ids[:, None] * stride_q_h + offs_half[None, :] * stride_q_d,
            mask=row_valid[:, None],
            other=0.0,
        )
        q2 = tl.load(
            Q_ptr + head_ids[:, None] * stride_q_h + (HALF_DIM + offs_half)[None, :] * stride_q_d,
            mask=row_valid[:, None],
            other=0.0,
        )

        running_max = tl.full([BM], -1e30, tl.float32)
        running_sum = tl.zeros([BM], tl.float32)
        acc1 = tl.zeros([BM, HALF_DIM], tl.float32)
        acc2 = tl.zeros([BM, HALF_DIM], tl.float32)

        kp_base = K_packed_ptr + kv_head * stride_kp_kv
        vp_base = V_packed_ptr + kv_head * stride_vp_kv
        ks_base = K_scale_ptr + kv_head * stride_ks_kv
        vs_base = V_scale_ptr + kv_head * stride_vs_kv

        if start_token < end_token:
            for start_l in range(start_token, end_token, BLOCK_QUANT):
                offs_l = start_l + tl.arange(0, BLOCK_QUANT)
                in_range = offs_l < end_token

                # Load INT4 packed K [BLOCK_QUANT, HALF_DIM]
                k_packed = tl.load(
                    kp_base + offs_l[:, None] * stride_kp_n + offs_half[None, :] * stride_kp_d,
                    mask=in_range[:, None],
                    other=0,
                )
                k_s = tl.load(ks_base + offs_l * stride_ks_n, mask=in_range, other=0.0)

                low_k = k_packed & 0x0F
                k1_s = tl.where(low_k >= 8, low_k - 16, low_k)
                k2_s = k_packed >> 4

                k1_fp = (k1_s.to(tl.float32) * k_s[:, None]).to(q1.dtype)
                k2_fp = (k2_s.to(tl.float32) * k_s[:, None]).to(q2.dtype)

                scores = (tl.dot(q1, tl.trans(k1_fp)) + tl.dot(q2, tl.trans(k2_fp))) * sm_scale
                scores = tl.where(in_range[None, :], scores, -1e30)
                block_max = tl.max(scores, axis=1)
                new_max = tl.maximum(running_max, block_max)
                rescale = tl.exp(running_max - new_max)
                probs = tl.exp(scores - new_max[:, None]).to(q1.dtype)

                # Load INT4 packed V [BLOCK_QUANT, HALF_DIM]
                v_packed = tl.load(
                    vp_base + offs_l[:, None] * stride_vp_n + offs_half[None, :] * stride_vp_d,
                    mask=in_range[:, None],
                    other=0,
                )
                v_s = tl.load(vs_base + offs_l * stride_vs_n, mask=in_range, other=0.0)

                low_v = v_packed & 0x0F
                v1_s = tl.where(low_v >= 8, low_v - 16, low_v)
                v2_s = v_packed >> 4

                v1_fp = (v1_s.to(tl.float32) * v_s[:, None]).to(q1.dtype)
                v2_fp = (v2_s.to(tl.float32) * v_s[:, None]).to(q2.dtype)

                acc1 = acc1 * rescale[:, None] + tl.dot(probs, v1_fp)
                acc2 = acc2 * rescale[:, None] + tl.dot(probs, v2_fp)
                running_sum = running_sum * rescale + tl.sum(probs, axis=1)
                running_max = new_max

        # Store results for this split
        tl.store(
            part_max_ptr + head_ids * stride_pm_h + split_id * stride_pm_s,
            running_max,
            mask=row_valid,
        )
        tl.store(
            part_sum_ptr + head_ids * stride_ps_h + split_id * stride_ps_s,
            running_sum,
            mask=row_valid,
        )
        tl.store(
            part_acc_ptr
            + head_ids[:, None] * stride_pa_h
            + split_id * stride_pa_s
            + offs_half[None, :] * stride_pa_d,
            acc1,
            mask=row_valid[:, None],
        )
        tl.store(
            part_acc_ptr
            + head_ids[:, None] * stride_pa_h
            + split_id * stride_pa_s
            + (HALF_DIM + offs_half)[None, :] * stride_pa_d,
            acc2,
            mask=row_valid[:, None],
        )

    # -------------------------------------------------------------
    # Case B: Full Precision (BF16) Segment (split_id == S_SPLIT)
    # -------------------------------------------------------------
    else:
        # Load full Q: [BM, HEAD_DIM]
        q = tl.load(
            Q_ptr + head_ids[:, None] * stride_q_h + offs_d[None, :] * stride_q_d,
            mask=row_valid[:, None],
            other=0.0,
        )
        running_max = tl.full([BM], -1e30, tl.float32)
        running_sum = tl.zeros([BM], tl.float32)
        acc = tl.zeros([BM, HEAD_DIM], tl.float32)

        kb_base = K_bf16_ptr + kv_head * stride_kb_kv
        vb_base = V_bf16_ptr + kv_head * stride_vb_kv

        if N_bf16 > 0:
            for start_l in range(0, N_bf16, BLOCK_BF16):
                offs_l = start_l + tl.arange(0, BLOCK_BF16)
                in_range = offs_l < N_bf16

                # Load BF16 K: [BLOCK_BF16, HEAD_DIM]
                k = tl.load(
                    kb_base + offs_l[:, None] * stride_kb_n + offs_d[None, :] * stride_kb_d,
                    mask=in_range[:, None],
                    other=0.0,
                )
                scores = tl.dot(q, tl.trans(k)) * sm_scale
                scores = tl.where(in_range[None, :], scores, -1e30)
                block_max = tl.max(scores, axis=1)
                new_max = tl.maximum(running_max, block_max)
                rescale = tl.exp(running_max - new_max)
                probs = tl.exp(scores - new_max[:, None]).to(q.dtype)

                # Load BF16 V: [BLOCK_BF16, HEAD_DIM]
                v = tl.load(
                    vb_base + offs_l[:, None] * stride_vb_n + offs_d[None, :] * stride_vb_d,
                    mask=in_range[:, None],
                    other=0.0,
                )
                acc = acc * rescale[:, None] + tl.dot(probs, v)
                running_sum = running_sum * rescale + tl.sum(probs, axis=1)
                running_max = new_max

        tl.store(
            part_max_ptr + head_ids * stride_pm_h + split_id * stride_pm_s,
            running_max,
            mask=row_valid,
        )
        tl.store(
            part_sum_ptr + head_ids * stride_ps_h + split_id * stride_ps_s,
            running_sum,
            mask=row_valid,
        )
        tl.store(
            part_acc_ptr
            + head_ids[:, None] * stride_pa_h
            + split_id * stride_pa_s
            + offs_d[None, :] * stride_pa_d,
            acc,
            mask=row_valid[:, None],
        )


@triton.jit
def _hyquant_splitk_reduce_kernel(
    part_max_ptr,
    part_sum_ptr,
    part_acc_ptr,
    out_ptr,
    stride_pm_h,
    stride_pm_s,
    stride_ps_h,
    stride_ps_s,
    stride_pa_h,
    stride_pa_s,
    stride_pa_d,
    stride_out_h,
    stride_out_d,
    HEAD_DIM: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
):
    """Reduce partial online softmax accumulators across all splits.

    Grid: (heads,)
    """
    head_idx = tl.program_id(0)
    offs_d = tl.arange(0, HEAD_DIM)

    # 1. Find global maximum across splits
    global_max = -1e30
    for s in range(NUM_SPLITS):
        m = tl.load(part_max_ptr + head_idx * stride_pm_h + s * stride_pm_s)
        global_max = tl.maximum(global_max, m)

    # 2. Compute rescaled denominator and accumulated numerator
    global_denom = 0.0
    global_acc = tl.zeros([HEAD_DIM], tl.float32)

    for s in range(NUM_SPLITS):
        m = tl.load(part_max_ptr + head_idx * stride_pm_h + s * stride_pm_s)
        l = tl.load(part_sum_ptr + head_idx * stride_ps_h + s * stride_ps_s)
        alpha = tl.exp(m - global_max)
        global_denom += alpha * l

        acc = tl.load(
            part_acc_ptr
            + head_idx * stride_pa_h
            + s * stride_pa_s
            + offs_d * stride_pa_d
        )
        global_acc += alpha * acc

    out = global_acc / tl.maximum(global_denom, 1e-12)
    tl.store(
        out_ptr + head_idx * stride_out_h + offs_d * stride_out_d,
        out.to(out_ptr.dtype.element_ty),
    )


@triton.jit
def _hyquant_two_segment_reduce_kernel(
    pm_q_ptr,
    ps_q_ptr,
    pa_q_ptr,
    pm_a_ptr,
    ps_a_ptr,
    pa_a_ptr,
    out_ptr,
    stride_pmq_h,
    stride_pmq_s,
    stride_psq_h,
    stride_psq_s,
    stride_paq_h,
    stride_paq_s,
    stride_paq_d,
    stride_pma_h,
    stride_pma_s,
    stride_psa_h,
    stride_psa_s,
    stride_paa_h,
    stride_paa_s,
    stride_paa_d,
    stride_out_h,
    stride_out_d,
    HEAD_DIM: tl.constexpr,
    SPLITS_Q: tl.constexpr,
    SPLITS_A: tl.constexpr,
):
    """Zero-copy two-segment online softmax reduction across INT4 prefix and BF16 anchors."""
    head_idx = tl.program_id(0)
    offs_d = tl.arange(0, HEAD_DIM)

    # 1. Global maximum across both segments
    global_max = -1e30
    for s in range(SPLITS_Q):
        m = tl.load(pm_q_ptr + head_idx * stride_pmq_h + s * stride_pmq_s)
        global_max = tl.maximum(global_max, m)
    for s in range(SPLITS_A):
        m = tl.load(pm_a_ptr + head_idx * stride_pma_h + s * stride_pma_s)
        global_max = tl.maximum(global_max, m)

    # 2. Accumulated denominator and numerator
    global_denom = 0.0
    global_acc = tl.zeros([HEAD_DIM], tl.float32)

    # Quantized segment
    for s in range(SPLITS_Q):
        m = tl.load(pm_q_ptr + head_idx * stride_pmq_h + s * stride_pmq_s)
        l = tl.load(ps_q_ptr + head_idx * stride_psq_h + s * stride_psq_s)
        alpha = tl.exp(m - global_max)
        global_denom += alpha * l

        acc = tl.load(
            pa_q_ptr
            + head_idx * stride_paq_h
            + s * stride_paq_s
            + offs_d * stride_paq_d
        )
        global_acc += alpha * acc

    # Anchor segment
    for s in range(SPLITS_A):
        m = tl.load(pm_a_ptr + head_idx * stride_pma_h + s * stride_pma_s)
        l = tl.load(ps_a_ptr + head_idx * stride_psa_h + s * stride_psa_s)
        alpha = tl.exp(m - global_max)
        global_denom += alpha * l

        acc = tl.load(
            pa_a_ptr
            + head_idx * stride_paa_h
            + s * stride_paa_s
            + offs_d * stride_paa_d
        )
        global_acc += alpha * acc

    out = global_acc / tl.maximum(global_denom, 1e-12)
    tl.store(
        out_ptr + head_idx * stride_out_h + offs_d * stride_out_d,
        out.to(out_ptr.dtype.element_ty),
    )


def hyquant_decode_attention_triton(
    q: Tensor,
    k_quant_packed: Tensor,
    v_quant_packed: Tensor,
    k_scale: Tensor,
    v_scale: Tensor,
    k_bf16: Tensor,
    v_bf16: Tensor,
    *,
    splits_quant: Optional[int] = None,
    splits_anchor: Optional[int] = None,
    splits: int = 16,
    block_quant: int = 64,
    block_bf16: int = 64,
    num_warps: int = 4,
    sm_scale: Optional[float] = None,
    out: Optional[Tensor] = None,
    scratchpad: Optional[dict[str, Tensor]] = None,
) -> Tensor:
    """Run HyQuant split-K fused decode attention on Tensor Cores.

    Uses high-throughput two-segment parallel scan with zero-copy reduction:
    - INT4 prefix: Scanned across ``splits_quant`` concurrent Tensor Core tiles.
    - BF16 anchors: Scanned across ``splits_anchor`` concurrent Tensor Core tiles.
    - Online softmax reduction: Fused across all splits with exact parity.

    Args:
        q: [heads, head_dim] or [1, heads, 1, head_dim] query tensor.
        k_quant_packed: [kv_heads, N_quant, head_dim // 2] int8 packed keys.
        v_quant_packed: [kv_heads, N_quant, head_dim // 2] int8 packed values.
        k_scale: [kv_heads, N_quant] float32/float16 per-token scales.
        v_scale: [kv_heads, N_quant] float32/float16 per-token scales.
        k_bf16: [kv_heads, N_bf16, head_dim] full-precision keys.
        v_bf16: [kv_heads, N_bf16, head_dim] full-precision values.
        splits_quant: Optional split-K concurrency factor for quantized prefix.
        splits_anchor: Optional split-K concurrency factor for BF16 anchors.
        splits: Default fallback split concurrency factor.
        block_quant: Tile size for quantized scan (default 64).
        block_bf16: Tile size for BF16 scan (default 64).
        num_warps: Warps per threadblock (default 4).
        sm_scale: Softmax scaling factor (defaults to 1.0 / sqrt(head_dim)).
        out: Optional pre-allocated output tensor.
        scratchpad: Optional pre-allocated dict containing partial accumulators.

    Returns:
        Tensor matching q's input shape.
    """
    from xqt.kernels.ops._impl.triton.decode_kernels import (
        _decode_attn_partial_tc_int4_kernel,
        _decode_attn_partial_tc_kernel,
    )

    orig_shape = q.shape
    if q.dim() == 4:
        heads = int(q.shape[1])
        head_dim = int(q.shape[3])
        q_2d = q.reshape(heads, head_dim).contiguous()
    elif q.dim() == 2:
        heads = int(q.shape[0])
        head_dim = int(q.shape[1])
        q_2d = q.contiguous()
    else:
        raise XQTBackendError(f"hyquant_decode_attention expects 2D or 4D q, got {q.shape}")

    if k_quant_packed.ndim == 4:
        kv_heads = int(k_quant_packed.shape[1])
        N_quant = int(k_quant_packed.shape[2])
    elif k_quant_packed.ndim == 3:
        kv_heads = int(k_quant_packed.shape[0])
        N_quant = int(k_quant_packed.shape[1])
    else:
        kv_heads = int(k_bf16.shape[1]) if k_bf16.ndim == 4 else int(k_bf16.shape[0])
        N_quant = 0

    if k_bf16.ndim == 4:
        N_bf16 = int(k_bf16.shape[2])
    elif k_bf16.ndim == 3:
        N_bf16 = int(k_bf16.shape[1])
    else:
        N_bf16 = 0

    if heads % kv_heads != 0:
        raise XQTBackendError(f"heads ({heads}) must be divisible by kv_heads ({kv_heads})")
    kv_repeat = heads // kv_heads

    if head_dim % 2 != 0:
        raise XQTBackendError(f"head_dim must be even, got {head_dim}")
    half_dim = head_dim // 2


    if sm_scale is None:
        sm_scale = 1.0 / math.sqrt(head_dim)

    # Concurrency tuning
    if splits_quant is None:
        splits_quant = max(16, min(64, N_quant // 256)) if N_quant > 0 else 16
    if splits_anchor is None:
        splits_anchor = max(2, min(8, N_bf16 // 64)) if N_bf16 > 0 else 2

    device = q.device
    if out is None:
        out = torch.empty_like(q_2d)

    # Fast path A: Hybrid execution (both quant and anchor present)
    if N_quant > 0 and N_bf16 > 0:
        if scratchpad is not None and "pm_q" in scratchpad:
            pm_q = scratchpad["pm_q"]
            ps_q = scratchpad["ps_q"]
            pa_q = scratchpad["pa_q"]
            pm_a = scratchpad["pm_a"]
            ps_a = scratchpad["ps_a"]
            pa_a = scratchpad["pa_a"]
        else:
            pm_q = torch.empty((heads, splits_quant), dtype=torch.float32, device=device)
            ps_q = torch.empty((heads, splits_quant), dtype=torch.float32, device=device)
            pa_q = torch.empty((heads, splits_quant, head_dim), dtype=torch.float32, device=device)
            pm_a = torch.empty((heads, splits_anchor), dtype=torch.float32, device=device)
            ps_a = torch.empty((heads, splits_anchor), dtype=torch.float32, device=device)
            pa_a = torch.empty((heads, splits_anchor, head_dim), dtype=torch.float32, device=device)

        if scratchpad is not None and "valid_len_q" in scratchpad:
            valid_len_q = scratchpad["valid_len_q"]
            valid_len_a = scratchpad["valid_len_a"]
        else:
            valid_len_q = _cached_device_len(N_quant, device)
            valid_len_a = _cached_device_len(N_bf16, device)



        k_quant_view = k_quant_packed.reshape(kv_heads, N_quant, half_dim)
        v_quant_view = v_quant_packed.reshape(kv_heads, N_quant, half_dim)
        k_scale_view = k_scale.reshape(kv_heads, N_quant)
        v_scale_view = v_scale.reshape(kv_heads, N_quant)

        k_anchor_view = k_bf16.reshape(kv_heads, N_bf16, head_dim)
        v_anchor_view = v_bf16.reshape(kv_heads, N_bf16, head_dim)

        # 1. INT4 Partial Kernel on Tensor Cores
        _decode_attn_partial_tc_int4_kernel[(kv_heads, splits_quant)](
            q_2d,
            k_quant_view,
            v_quant_view,
            k_scale_view,
            v_scale_view,
            pm_q,
            ps_q,
            pa_q,
            valid_len_q,
            GROUP=kv_repeat,
            HEAD_DIM=head_dim,
            HALF_DIM=half_dim,
            SPLITS=splits_quant,
            K_PACKED_STRIDE=N_quant * half_dim,
            SCALE_STRIDE=N_quant,
            BLOCK_L=block_quant,
            BM=max(16, triton.next_power_of_2(kv_repeat)),
            SCALE=sm_scale,
            num_warps=num_warps,
        )

        # 2. BF16 Anchor Partial Kernel on Tensor Cores
        _decode_attn_partial_tc_kernel[(kv_heads, splits_anchor)](
            q_2d,
            k_anchor_view,
            v_anchor_view,
            pm_a,
            ps_a,
            pa_a,
            valid_len_a,
            GROUP=kv_repeat,
            HEAD_DIM=head_dim,
            SPLITS=splits_anchor,
            KSTRIDE=N_bf16 * head_dim,
            BLOCK_L=block_bf16,
            BM=max(16, triton.next_power_of_2(kv_repeat)),
            SCALE=sm_scale,
            num_warps=num_warps,
        )

        # 3. Fused Two-Segment Reduce Kernel
        _hyquant_two_segment_reduce_kernel[(heads,)](
            pm_q,
            ps_q,
            pa_q,
            pm_a,
            ps_a,
            pa_a,
            out,
            pm_q.stride(0),
            pm_q.stride(1),
            ps_q.stride(0),
            ps_q.stride(1),
            pa_q.stride(0),
            pa_q.stride(1),
            pa_q.stride(2),
            pm_a.stride(0),
            pm_a.stride(1),
            ps_a.stride(0),
            ps_a.stride(1),
            pa_a.stride(0),
            pa_a.stride(1),
            pa_a.stride(2),
            out.stride(0),
            out.stride(1),
            HEAD_DIM=head_dim,
            SPLITS_Q=splits_quant,
            SPLITS_A=splits_anchor,
        )

    # Fast path B: Pure BF16
    elif N_quant == 0 and N_bf16 > 0:
        pm_a = torch.empty((heads, splits_anchor), dtype=torch.float32, device=device)
        ps_a = torch.empty((heads, splits_anchor), dtype=torch.float32, device=device)
        pa_a = torch.empty((heads, splits_anchor, head_dim), dtype=torch.float32, device=device)
        valid_len_a = torch.tensor([N_bf16], device=device, dtype=torch.int32)
        k_anchor_view = k_bf16.reshape(kv_heads, N_bf16, head_dim)
        v_anchor_view = v_bf16.reshape(kv_heads, N_bf16, head_dim)

        _decode_attn_partial_tc_kernel[(kv_heads, splits_anchor)](
            q_2d,
            k_anchor_view,
            v_anchor_view,
            pm_a,
            ps_a,
            pa_a,
            valid_len_a,
            GROUP=kv_repeat,
            HEAD_DIM=head_dim,
            SPLITS=splits_anchor,
            KSTRIDE=N_bf16 * head_dim,
            BLOCK_L=block_bf16,
            BM=max(16, triton.next_power_of_2(kv_repeat)),
            SCALE=sm_scale,
            num_warps=num_warps,
        )
        _hyquant_splitk_reduce_kernel[(heads,)](
            pm_a,
            ps_a,
            pa_a,
            out,
            pm_a.stride(0),
            pm_a.stride(1),
            ps_a.stride(0),
            ps_a.stride(1),
            pa_a.stride(0),
            pa_a.stride(1),
            pa_a.stride(2),
            out.stride(0),
            out.stride(1),
            HEAD_DIM=head_dim,
            NUM_SPLITS=splits_anchor,
        )

    # Fast path C: Pure Quantized
    elif N_quant > 0 and N_bf16 == 0:
        pm_q = torch.empty((heads, splits_quant), dtype=torch.float32, device=device)
        ps_q = torch.empty((heads, splits_quant), dtype=torch.float32, device=device)
        pa_q = torch.empty((heads, splits_quant, head_dim), dtype=torch.float32, device=device)
        valid_len_q = torch.tensor([N_quant], device=device, dtype=torch.int32)
        k_quant_view = k_quant_packed.reshape(kv_heads, N_quant, half_dim)
        v_quant_view = v_quant_packed.reshape(kv_heads, N_quant, half_dim)
        k_scale_view = k_scale.reshape(kv_heads, N_quant)
        v_scale_view = v_scale.reshape(kv_heads, N_quant)

        _decode_attn_partial_tc_int4_kernel[(kv_heads, splits_quant)](
            q_2d,
            k_quant_view,
            v_quant_view,
            k_scale_view,
            v_scale_view,
            pm_q,
            ps_q,
            pa_q,
            valid_len_q,
            GROUP=kv_repeat,
            HEAD_DIM=head_dim,
            HALF_DIM=half_dim,
            SPLITS=splits_quant,
            K_PACKED_STRIDE=N_quant * half_dim,
            SCALE_STRIDE=N_quant,
            BLOCK_L=block_quant,
            BM=max(16, triton.next_power_of_2(kv_repeat)),
            SCALE=sm_scale,
            num_warps=num_warps,
        )
        _hyquant_splitk_reduce_kernel[(heads,)](
            pm_q,
            ps_q,
            pa_q,
            out,
            pm_q.stride(0),
            pm_q.stride(1),
            ps_q.stride(0),
            ps_q.stride(1),
            pa_q.stride(0),
            pa_q.stride(1),
            pa_q.stride(2),
            out.stride(0),
            out.stride(1),
            HEAD_DIM=head_dim,
            NUM_SPLITS=splits_quant,
        )

    if q.dim() == 4:
        return out.reshape(orig_shape)
    return out
