"""Unit and numerical integration tests for OScaR and HyQuant KV cache implementations."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from xqt.kernels.ops.quantization.oscar import (
    hadamard_matrix,
    oscar_dequantize_int8,
    oscar_quantize_int4_packed,
    oscar_quantize_int8,
    oscar_rotate,
    oscar_unpack_int4,
    oscar_unrotate,
)
from xqt.kernels.ops.quantization.hyquant import (
    HyQuantKVCacheState,
    identify_vertical_line_tokens,
    partition_kv_hyquant,
)
from xqt.kernels.ops._impl.triton.hyquant_kernels import hyquant_decode_attention_triton
from xqt.runtime.modules.oscar import OscarKVCache
from xqt.runtime.modules.hyquant import HyQuantKVCache

requires_cuda = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="OScaR and HyQuant kernels require CUDA"
)


# ---------------------------------------------------------------------------
# OScaR Math & Rotation Tests
# ---------------------------------------------------------------------------


def test_hadamard_orthogonality():
    """Hadamard matrix H must be orthogonal: H @ H.T == I."""
    for dim in [16, 64, 128]:
        H = hadamard_matrix(dim, device="cpu", dtype=torch.float32)
        assert H.shape == (dim, dim)
        prod = torch.matmul(H, H.T)
        eye = torch.eye(dim, dtype=torch.float32)
        torch.testing.assert_close(prod, eye, atol=1e-5, rtol=1e-5)


def test_oscar_rotation_preserves_inner_product():
    """OScaR rotation preserves L2 norm and pairwise inner products: <u, v> == <Hu, Hv>."""
    torch.manual_seed(42)
    dim = 128
    u = torch.randn(10, dim, dtype=torch.float32)
    v = torch.randn(10, dim, dtype=torch.float32)
    H = hadamard_matrix(dim, device="cpu", dtype=torch.float32)

    u_rot = oscar_rotate(u, H)
    v_rot = oscar_rotate(v, H)

    # L2 norm preservation
    torch.testing.assert_close(torch.norm(u, dim=-1), torch.norm(u_rot, dim=-1), atol=1e-5, rtol=1e-5)

    # Inner product preservation
    inner_orig = (u * v).sum(dim=-1)
    inner_rot = (u_rot * v_rot).sum(dim=-1)
    torch.testing.assert_close(inner_orig, inner_rot, atol=1e-5, rtol=1e-5)

    # Roundtrip inversion
    u_rec = oscar_unrotate(u_rot, H)
    torch.testing.assert_close(u, u_rec, atol=1e-5, rtol=1e-5)


def test_oscar_int4_pack_unpack_roundtrip():
    """Test OScaR INT4 symmetric quantization and nibble unpacking."""
    torch.manual_seed(123)
    shape = (2, 4, 32, 128)
    x = torch.randn(shape, dtype=torch.float32)

    q_packed, scale = oscar_quantize_int4_packed(x)
    assert q_packed.shape == (2, 4, 32, 64)
    assert scale.shape == (2, 4, 32)
    assert q_packed.dtype == torch.int8

    # Unpack back to float32
    x_rec = oscar_unpack_int4(q_packed, scale, head_dim=128, dtype=torch.float32)
    assert x_rec.shape == shape

    # Correlation between original and INT4 reconstructed should be very high (>0.98)
    cos_sim = F.cosine_similarity(x.flatten(), x_rec.flatten(), dim=0)
    assert cos_sim.item() > 0.98


def test_oscar_int8_quant_dequant():
    """Test OScaR INT8 symmetric quantization roundtrip."""
    torch.manual_seed(456)
    x = torch.randn(2, 4, 32, 128, dtype=torch.float32)
    q8, scale = oscar_quantize_int8(x)
    rec = oscar_dequantize_int8(q8, scale, dtype=torch.float32)
    torch.testing.assert_close(rec, x, atol=0.05, rtol=0.05)


# ---------------------------------------------------------------------------
# HyQuant Token Partitioning & Staging Tests
# ---------------------------------------------------------------------------


def test_hyquant_vertical_token_identification():
    """Identify vertical line tokens accurately based on tail-query attention column sums."""
    torch.manual_seed(789)
    q_heads = 8
    kv_heads = 2
    prefix_len = 80
    head_dim = 64
    window_size = 20
    top_ratio = 0.1  # top 8 tokens out of 80 prefix tokens

    q_tail = torch.randn(1, q_heads, 16, head_dim)
    k_prefix = torch.randn(1, kv_heads, prefix_len, head_dim)

    # Inject an obvious heavy hitter at index 7
    k_prefix[:, :, 7, :] += 10.0

    topk_indices, scores = identify_vertical_line_tokens(
        q_tail, k_prefix, window_size=window_size, top_ratio=top_ratio, kv_repeat=4
    )
    # Token 7 must be in topk_indices for each KV head
    assert 7 in topk_indices[0, 0].tolist()
    assert 7 in topk_indices[0, 1].tolist()
    # All indices must be strictly within [0, prefix_len)
    assert (topk_indices < prefix_len).all()
    assert (topk_indices >= 0).all()


def test_hyquant_partition_kv_integrity():
    """partition_kv_hyquant preserves all tokens without omission or double counting."""
    torch.manual_seed(999)
    kv_heads = 2
    seq_len = 256
    head_dim = 64
    window_size = 32
    top_ratio = 0.05

    k = torch.randn(1, kv_heads, seq_len, head_dim)
    v = torch.randn(1, kv_heads, seq_len, head_dim)
    q = torch.randn(1, 8, 16, head_dim)

    prefix_len = seq_len - window_size
    topk_idx, _ = identify_vertical_line_tokens(
        q, k[:, :, :prefix_len, :], window_size=window_size, top_ratio=top_ratio, kv_repeat=4
    )
    k_topk, v_topk, k_win, v_win, k_comp, v_comp = partition_kv_hyquant(k, v, topk_idx, window_size)

    n_topk = k_topk.shape[2]
    n_win = k_win.shape[2]
    n_comp = k_comp.shape[2]

    assert n_win == window_size
    assert n_topk == topk_idx.shape[-1]
    assert n_topk + n_win + n_comp == seq_len


def test_hyquant_kv_cache_state_staging_flush():
    """HyQuantKVCacheState correctly appends decode tokens and flushes staging buffer."""
    k_pref = torch.randn(1, 2, 64, 64)
    v_pref = torch.randn(1, 2, 64, 64)
    q_tail = torch.randn(1, 4, 8, 64)

    state = HyQuantKVCacheState.create_from_prefill(
        keys=k_pref,
        values=v_pref,
        query_tail=q_tail,
        window_size=16,
        top_ratio=0.05,
        kv_repeat=2,
        flush_group_size=8,
    )
    assert state.staging_ptr == 0
    init_quant_len = state.k_quant_packed.shape[1]

    # Append 8 decode tokens -> triggers auto-flush
    for i in range(8):
        k_tok = torch.randn(2, 1, 64)
        v_tok = torch.randn(2, 1, 64)
        state.append_staging(k_tok, v_tok)

    # After 8 tokens, staging was flushed into k_quant_packed
    assert state.staging_ptr == 0
    assert state.k_quant_packed.shape[1] == init_quant_len + 8


# ---------------------------------------------------------------------------
# Triton Fused Split-K Decode Attention Numerical Accuracy Test
# ---------------------------------------------------------------------------


@requires_cuda
@pytest.mark.parametrize("use_oscar", [False, True])
def test_hyquant_decode_attention_triton_accuracy(use_oscar: bool):
    """HyQuant Triton Split-K kernel matches PyTorch SDPA reference with high fidelity."""
    torch.manual_seed(2026)
    q_heads = 14
    kv_heads = 2
    head_dim = 128
    device = "cuda"
    dtype = torch.bfloat16

    quant_len = 512
    topk_len = 32
    win_len = 64
    staging_len = 16

    # 1. Uncompressed full KV for ground truth reference
    k_quant_orig = torch.randn(kv_heads, quant_len, head_dim, device=device, dtype=dtype)
    v_quant_orig = torch.randn(kv_heads, quant_len, head_dim, device=device, dtype=dtype)
    H = hadamard_matrix(head_dim, device=device, dtype=dtype) if use_oscar else None

    # Apply OScaR rotation if requested
    if use_oscar:
        k_rot = oscar_rotate(k_quant_orig, H)
        v_rot = oscar_rotate(v_quant_orig, H)
    else:
        k_rot = k_quant_orig
        v_rot = v_quant_orig

    # Quantize prefix to INT4
    k_packed, k_scale = oscar_quantize_int4_packed(k_rot)
    v_packed, v_scale = oscar_quantize_int4_packed(v_rot)

    # Dense uncompressed segments
    k_topk_orig = torch.randn(kv_heads, topk_len, head_dim, device=device, dtype=dtype)
    v_topk_orig = torch.randn(kv_heads, topk_len, head_dim, device=device, dtype=dtype)
    k_win_orig = torch.randn(kv_heads, win_len, head_dim, device=device, dtype=dtype)
    v_win_orig = torch.randn(kv_heads, win_len, head_dim, device=device, dtype=dtype)
    k_stg_orig = torch.randn(kv_heads, staging_len, head_dim, device=device, dtype=dtype)
    v_stg_orig = torch.randn(kv_heads, staging_len, head_dim, device=device, dtype=dtype)

    if use_oscar:
        k_topk = oscar_rotate(k_topk_orig, H)
        v_topk = oscar_rotate(v_topk_orig, H)
        k_win = oscar_rotate(k_win_orig, H)
        v_win = oscar_rotate(v_win_orig, H)
        k_stg = oscar_rotate(k_stg_orig, H)
        v_stg = oscar_rotate(v_stg_orig, H)
    else:
        k_topk = k_topk_orig
        v_topk = v_topk_orig
        k_win = k_win_orig
        v_win = v_win_orig
        k_stg = k_stg_orig
        v_stg = v_stg_orig

    k_bf16 = torch.cat([k_topk, k_stg, k_win], dim=1).contiguous()
    v_bf16 = torch.cat([v_topk, v_stg, v_win], dim=1).contiguous()

    # Query for decode step (1 token)
    q = torch.randn(q_heads, head_dim, device=device, dtype=dtype)
    q_kernel = oscar_rotate(q, H) if use_oscar else q

    # Triton Fused Split-K Execution
    out_triton = hyquant_decode_attention_triton(
        q_kernel,
        k_packed,
        v_packed,
        k_scale,
        v_scale,
        k_bf16,
        v_bf16,
        splits=16,
    )
    if use_oscar:
        out_triton = oscar_unrotate(out_triton, H)

    # Reference PyTorch Execution
    # Dequantize prefix to compute actual attention reference
    k_quant_deq = oscar_unpack_int4(k_packed, k_scale, head_dim=head_dim, dtype=dtype)
    v_quant_deq = oscar_unpack_int4(v_packed, v_scale, head_dim=head_dim, dtype=dtype)
    if use_oscar:
        k_quant_deq = oscar_unrotate(k_quant_deq, H)
        v_quant_deq = oscar_unrotate(v_quant_deq, H)
        k_bf16_ref = oscar_unrotate(k_bf16, H)
        v_bf16_ref = oscar_unrotate(v_bf16, H)
    else:
        k_bf16_ref = k_bf16
        v_bf16_ref = v_bf16

    k_full = torch.cat([k_quant_deq, k_bf16_ref], dim=1).unsqueeze(0)  # [1, kv_heads, total_len, head_dim]
    v_full = torch.cat([v_quant_deq, v_bf16_ref], dim=1).unsqueeze(0)
    q_ref = q.unsqueeze(0).unsqueeze(2)  # [1, q_heads, 1, head_dim]

    out_ref = F.scaled_dot_product_attention(
        q_ref, k_full, v_full, enable_gqa=True
    ).squeeze(0).squeeze(1)  # [q_heads, head_dim]

    cos_sim = F.cosine_similarity(
        out_triton.float().flatten(), out_ref.float().flatten(), dim=0
    ).item()
    max_diff = (out_triton.float() - out_ref.float()).abs().max().item()

    assert cos_sim > 0.999, f"Cosine similarity {cos_sim:.6f} below threshold 0.999"
    assert max_diff < 0.05, f"Max difference {max_diff:.5f} too high"


# ---------------------------------------------------------------------------
# High-Level Runtime Modules Test
# ---------------------------------------------------------------------------


@requires_cuda
def test_oscar_and_hyquant_runtime_modules():
    """Verify OscarKVCache and HyQuantKVCache module life-cycle and decode steps."""
    device = "cuda"
    dtype = torch.bfloat16

    # 1. OscarKVCache test
    oscar_cache = OscarKVCache(
        kv_heads=2,
        max_len=256,
        head_dim=128,
        bits=4,
        device=device,
        dtype=dtype,
    )
    k_tok = torch.randn(1, 2, 1, 128, device=device, dtype=dtype)
    v_tok = torch.randn(1, 2, 1, 128, device=device, dtype=dtype)
    pos = torch.tensor([0], device=device, dtype=torch.long)
    oscar_cache.write_token(k_tok, v_tok, pos)
    assert oscar_cache.k_cache.shape == (1, 2, 256, 64)

    q = torch.randn(1, 8, 1, 128, device=device, dtype=dtype)
    valid_len = torch.tensor([1], device=device, dtype=torch.int32)
    out_oscar = oscar_cache.decode_attention(q, valid_len, splits=8)
    assert out_oscar.shape == (1, 8, 1, 128)

    # 2. HyQuantKVCache test
    hy_cache = HyQuantKVCache(
        kv_heads=2,
        head_dim=128,
        window_size=32,
        top_ratio=0.05,
        use_oscar=True,
        device=device,
        dtype=dtype,
    )

    k_pref = torch.randn(1, 2, 128, 128, device=device, dtype=dtype)
    v_pref = torch.randn(1, 2, 128, 128, device=device, dtype=dtype)
    q_tail = torch.randn(1, 8, 16, 128, device=device, dtype=dtype)

    hy_cache.initialize_from_prefill(k_pref, v_pref, q_tail, kv_repeat=4)

    # Perform decode attention
    q_decode = torch.randn(8, 128, device=device, dtype=dtype)
    out = hy_cache.decode_attention(q_decode, splits=8)
    assert out.shape == (8, 128)

    # Write a new decode token
    hy_cache.write_decode_token(k_tok, v_tok)
    out_step2 = hy_cache.decode_attention(q_decode, splits=8)
    assert out_step2.shape == (8, 128)
