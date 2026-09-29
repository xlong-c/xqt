"""Unit tests for Native SM89 CUDA HyQuant Fused Split-K Decode Attention."""

import pytest
import torch
import torch.nn.functional as F

from xqt.kernels.ops._impl.cuda.hyquant_decode_sm89 import (
    hyquant_decode_attention_cuda,
    native_hyquant_available,
)
from xqt.core.errors import XQTBackendError
from xqt.kernels.ops.quantization.oscar import oscar_unpack_int4


@pytest.fixture(scope="module")
def cuda_available():
    if not torch.cuda.is_available() or not native_hyquant_available():
        pytest.skip("Native SM89 HyQuant CUDA kernel not supported on this device")
    return True


@pytest.mark.parametrize(
    "H_Q,H_KV,N_quant,N_bf16",
    [
        (32, 4, 1792, 256),  # MiniCPM-2B standard
        (32, 8, 1024, 128),  # LLaMA-3 standard
        (8, 8, 512, 64),     # MHA standard
        (16, 2, 896, 128),   # High GQA ratio
        (32, 4, 100, 50),    # Non-power-of-2 small length
    ],
)
def test_native_cuda_hyquant_parity(cuda_available, H_Q, H_KV, N_quant, N_bf16):
    device = "cuda:0"
    D = 128
    torch.manual_seed(1337 + H_Q + H_KV)

    q = torch.randn(H_Q, D, device=device, dtype=torch.bfloat16)

    # INT4 segment
    k_quant_packed = torch.randint(0, 256, (H_KV, N_quant, 64), device=device, dtype=torch.uint8)
    v_quant_packed = torch.randint(0, 256, (H_KV, N_quant, 64), device=device, dtype=torch.uint8)
    k_scale = torch.rand(H_KV, N_quant, device=device, dtype=torch.float32) * 0.05 + 0.01
    v_scale = torch.rand(H_KV, N_quant, device=device, dtype=torch.float32) * 0.05 + 0.01

    # BF16 segment
    k_bf16 = torch.randn(H_KV, N_bf16, D, device=device, dtype=torch.bfloat16)
    v_bf16 = torch.randn(H_KV, N_bf16, D, device=device, dtype=torch.bfloat16)

    sm_scale = 1.0 / (D ** 0.5)

    out_cuda = hyquant_decode_attention_cuda(
        q, k_quant_packed, v_quant_packed, k_scale, v_scale, k_bf16, v_bf16,
        splits_int4=16, splits_bf16=4, sm_scale=sm_scale
    )

    # Reference SDPA
    k_deq = oscar_unpack_int4(k_quant_packed, k_scale, D, dtype=torch.bfloat16)
    v_deq = oscar_unpack_int4(v_quant_packed, v_scale, D, dtype=torch.bfloat16)

    k_full = torch.cat([k_deq, k_bf16], dim=1)
    v_full = torch.cat([v_deq, v_bf16], dim=1)

    kv_group = H_Q // H_KV
    k_exp = k_full.repeat_interleave(kv_group, dim=0)
    v_exp = v_full.repeat_interleave(kv_group, dim=0)

    ref_out = F.scaled_dot_product_attention(
        q.unsqueeze(1).unsqueeze(0),
        k_exp.unsqueeze(0),
        v_exp.unsqueeze(0),
        scale=sm_scale,
    ).squeeze(0).squeeze(1)

    sim = F.cosine_similarity(out_cuda.float().flatten(), ref_out.float().flatten(), dim=0).item()
    diff = (out_cuda.float() - ref_out.float()).abs().max().item()

    assert sim > 0.9999, f"Cosine similarity {sim} failed parity!"
    assert diff < 0.02, f"Max diff {diff} exceeded threshold!"


def test_native_cuda_hyquant_preallocated_scratchpad(cuda_available):
    device = "cuda:0"
    H_Q, H_KV, D = 32, 4, 128
    N_quant, N_bf16 = 1792, 256
    splits_int4, splits_bf16 = 16, 4
    total_splits = splits_int4 + splits_bf16

    q = torch.randn(H_Q, D, device=device, dtype=torch.bfloat16)
    k_quant_packed = torch.randint(0, 256, (H_KV, N_quant, 64), device=device, dtype=torch.uint8)
    v_quant_packed = torch.randint(0, 256, (H_KV, N_quant, 64), device=device, dtype=torch.uint8)
    k_scale = torch.rand(H_KV, N_quant, device=device, dtype=torch.float32) * 0.05 + 0.01
    v_scale = torch.rand(H_KV, N_quant, device=device, dtype=torch.float32) * 0.05 + 0.01
    k_bf16 = torch.randn(H_KV, N_bf16, D, device=device, dtype=torch.bfloat16)
    v_bf16 = torch.randn(H_KV, N_bf16, D, device=device, dtype=torch.bfloat16)

    scratchpad = {
        "part_max": torch.empty(H_Q, total_splits, dtype=torch.float32, device=device),
        "part_sum": torch.empty(H_Q, total_splits, dtype=torch.float32, device=device),
        "part_acc": torch.empty(H_Q, total_splits, D, dtype=torch.float32, device=device),
    }
    out_buf = torch.empty(H_Q, D, dtype=torch.bfloat16, device=device)

    out = hyquant_decode_attention_cuda(
        q, k_quant_packed, v_quant_packed, k_scale, v_scale, k_bf16, v_bf16,
        splits_int4=splits_int4, splits_bf16=splits_bf16,
        out=out_buf, scratchpad=scratchpad
    )

    assert out is out_buf, "Output tensor should be the preallocated buffer"
    assert not torch.isnan(out).any()
    assert not torch.isinf(out).any()


def test_native_hyquant_rejects_non_divisible_gqa() -> None:
    """The SIMT fallback cannot map a non-divisible GQA group safely."""
    q = torch.empty(3, 128, dtype=torch.bfloat16)
    k_packed = torch.empty(2, 1, 64, dtype=torch.uint8)
    v_packed = torch.empty_like(k_packed)
    k_scale = torch.ones(2, 1, dtype=torch.float32)
    v_scale = torch.ones_like(k_scale)
    k_bf16 = torch.empty(2, 1, 128, dtype=torch.bfloat16)
    v_bf16 = torch.empty_like(k_bf16)

    with pytest.raises(XQTBackendError, match="dividing num_q_heads"):
        hyquant_decode_attention_cuda(
            q,
            k_packed,
            v_packed,
            k_scale,
            v_scale,
            k_bf16,
            v_bf16,
            splits_int4=1,
            splits_bf16=1,
        )
