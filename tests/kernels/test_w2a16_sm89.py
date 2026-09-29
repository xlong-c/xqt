"""Unit tests for SM89 W2A16 decode GEMV kernels and TVM FFI bindings."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from xqt.kernels.ops._impl.cuda.w2a16_gemv_sm89 import (
    bind_w2a16_decode,
    native_w2a16_available,
    pack_w2a16_interleaved,
    w2a16_decode,
    w2a16_decode_bias,
)


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (8, 9),
    reason="requires SM89 CUDA hardware",
)
def test_w2a16_pack_and_decode_fp16() -> None:
    device = torch.device("cuda:0")
    M = 1
    N = 256
    K = 2048
    group_size = 64
    num_groups = K // group_size

    # Generate 2-bit raw codes
    raw = torch.randint(0, 4, (N, K), dtype=torch.uint8, device=device)
    c = raw.reshape(N, K // 4, 4)
    canonical = (
        c[:, :, 0]
        | (c[:, :, 1] << 2)
        | (c[:, :, 2] << 4)
        | (c[:, :, 3] << 6)
    ).contiguous()

    packed = pack_w2a16_interleaved(canonical)
    assert packed.shape == (N // 4, K // 4)
    assert packed.dtype == torch.int32

    scales = (torch.rand((num_groups, N), dtype=torch.float16, device=device) * 0.1 + 0.05).contiguous()
    zeros = (torch.rand((num_groups, N), dtype=torch.float16, device=device) * 1.0 + 1.5).contiguous()
    x = torch.randn(M, K, dtype=torch.float16, device=device)

    # Reference
    codes_g = raw.reshape(N, num_groups, group_size).to(torch.float16)
    s_exp = scales.transpose(0, 1).unsqueeze(-1)
    z_exp = zeros.transpose(0, 1).unsqueeze(-1)
    ref_w = ((codes_g - z_exp) * s_exp).reshape(N, K)
    ref_out = F.linear(x, ref_w)

    kernel_out = w2a16_decode(x, packed, scales, zeros)
    max_diff = (ref_out - kernel_out).abs().max().item()
    assert max_diff < 0.02, f"FP16 explicit zeros max_diff={max_diff}"

    # Symmetric test
    ref_w_sym = ((codes_g - 2.0) * s_exp).reshape(N, K)
    ref_out_sym = F.linear(x, ref_w_sym)
    kernel_out_sym = w2a16_decode(x, packed, scales, None)
    max_diff_sym = (ref_out_sym - kernel_out_sym).abs().max().item()
    assert max_diff_sym < 0.02, f"FP16 symmetric max_diff={max_diff_sym}"


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (8, 9),
    reason="requires SM89 CUDA hardware",
)
def test_w2a16_decode_bias_and_bind_bf16() -> None:
    device = torch.device("cuda:0")
    M = 2
    N = 512
    K = 2048
    group_size = 64
    num_groups = K // group_size

    raw = torch.randint(0, 4, (N, K), dtype=torch.uint8, device=device)
    c = raw.reshape(N, K // 4, 4)
    canonical = (
        c[:, :, 0]
        | (c[:, :, 1] << 2)
        | (c[:, :, 2] << 4)
        | (c[:, :, 3] << 6)
    ).contiguous()

    packed = pack_w2a16_interleaved(canonical)
    scales = (torch.rand((num_groups, N), dtype=torch.bfloat16, device=device) * 0.1 + 0.05).contiguous()
    zeros = (torch.rand((num_groups, N), dtype=torch.bfloat16, device=device) * 1.0 + 1.5).contiguous()
    bias = torch.randn(N, dtype=torch.bfloat16, device=device)
    x = torch.randn(M, K, dtype=torch.bfloat16, device=device)

    # Reference
    codes_g = raw.reshape(N, num_groups, group_size).to(torch.bfloat16)
    s_exp = scales.transpose(0, 1).unsqueeze(-1)
    z_exp = zeros.transpose(0, 1).unsqueeze(-1)
    ref_w = ((codes_g - z_exp) * s_exp).reshape(N, K)
    ref_out_bias = F.linear(x, ref_w, bias)

    kernel_out_bias = w2a16_decode_bias(x, packed, scales, bias, zeros)
    max_diff = (ref_out_bias - kernel_out_bias).abs().max().item()
    assert max_diff < 0.15, f"BF16 bias max_diff={max_diff}"

    # Test bind_w2a16_decode
    bound_fn = bind_w2a16_decode(
        packed,
        scales,
        zeros,
        rows=M,
        input_features=K,
        output_features=N,
        dtype=torch.bfloat16,
        device=device,
        bias=bias,
    )
    bound_out = bound_fn(x)
    assert torch.equal(bound_out, kernel_out_bias)


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (8, 9),
    reason="requires SM89 CUDA hardware",
)
def test_gsq_weight_only_linear_integration() -> None:
    from xqt.compression.quant.quantizers.gsq import GSQWeightOnlyLinear

    device = torch.device("cuda:0")
    N, K = 256, 2048
    weight = torch.randn(N, K, dtype=torch.bfloat16, device=device)
    bias = torch.randn(N, dtype=torch.bfloat16, device=device)

    gsq_layer = GSQWeightOnlyLinear.from_float(weight, bits=2, group_size=64, bias=bias)
    x = torch.randn(1, K, dtype=torch.bfloat16, device=device)
    out = gsq_layer(x)

    assert out.shape == (1, N)
    assert out.dtype == torch.bfloat16
    assert hasattr(gsq_layer, "_packed_w2_exec")
