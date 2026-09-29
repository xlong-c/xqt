"""Test inference runtime execution views and kernels for low-bit GEMM, ParoQuant, and FreeAct."""

from __future__ import annotations

import pytest
import torch
from torch import nn

from xqt.compression.quant.quantizers.gsq import GSQWeightOnlyLinear
from xqt.compression.quant.transforms.paroquant import build_pairwise_givens_matrix
from xqt.kernels.ops._impl.triton.gemm import (
    gemm_int2_dequant_triton,
    gemm_int3_dequant_triton,
)
from xqt.runtime.modules.freeact import FreeActExecutionView
from xqt.runtime.modules.paroquant import ParoQuantOnlineExecutionView


def test_gsq_weight_only_linear_cpu_and_cuda() -> None:
    """GSQ outputs standard scalar low-bit weight-only modules (INT2, INT3, INT4)."""
    in_f, out_f = 128, 64
    weight = torch.randn(out_f, in_f)
    x = torch.randn(2, in_f)

    for bits in (2, 3, 4):
        layer = GSQWeightOnlyLinear.from_float(weight, bits=bits, group_size=64, num_steps=0)

        # CPU forward (reference unpack)
        y_cpu = layer(x)
        assert y_cpu.shape == (2, out_f)
        assert not torch.isnan(y_cpu).any()

        # CUDA forward (fast Triton kernel path)
        if torch.cuda.is_available():
            layer_cuda = GSQWeightOnlyLinear.from_float(
                weight, bits=bits, group_size=64, num_steps=0
            ).cuda()
            y_cuda = layer_cuda(x.cuda().half())
            assert y_cuda.shape == (2, out_f)
            assert not torch.isnan(y_cuda).any()
            # Verify CUDA Triton output matches CPU unpack
            assert torch.allclose(y_cpu.half(), y_cuda.cpu(), atol=1e-2, rtol=1e-2)


def test_generic_low_bit_triton_kernels() -> None:
    """Verify general INT2 and INT3 Triton GEMM kernels independently of any quantizer."""
    if not torch.cuda.is_available():
        return

    in_f, out_f = 128, 64
    weight = torch.randn(out_f, in_f)
    x = torch.randn(2, in_f).cuda().half()

    # Test INT2 kernel directly
    layer2 = GSQWeightOnlyLinear.from_float(weight, bits=2, group_size=64, num_steps=0).cuda()
    out2 = gemm_int2_dequant_triton(
        x, layer2.qweight, layer2.scales, layer2.zero_points, layer2.bias, group_size=64
    )
    assert out2.shape == (2, out_f)
    assert not torch.isnan(out2).any()

    # Test INT3 kernel directly
    layer3 = GSQWeightOnlyLinear.from_float(weight, bits=3, group_size=64, num_steps=0).cuda()
    out3 = gemm_int3_dequant_triton(
        x, layer3.qweight, layer3.scales, layer3.zero_points, layer3.bias, group_size=64
    )
    assert out3.shape == (2, out_f)
    assert not torch.isnan(out3).any()


def test_paroquant_online_execution_view() -> None:
    dim = 64
    num_pairs = dim // 2
    pairs = torch.arange(dim).reshape(num_pairs, 2)
    angles = torch.ones(num_pairs) * 0.2

    linear = nn.Linear(dim, 32, bias=False)
    view = ParoQuantOnlineExecutionView(linear, pairs, angles)

    x = torch.randn(4, dim)
    y_cpu = view(x)
    assert y_cpu.shape == (4, 32)
    assert not torch.isnan(y_cpu).any()
    expected = linear(x @ build_pairwise_givens_matrix(dim, pairs.tolist(), angles))
    assert torch.allclose(y_cpu, expected, atol=1e-5, rtol=1e-5)

    if torch.cuda.is_available():
        view_cuda = ParoQuantOnlineExecutionView(
            linear.cuda(),
            pairs.cuda(),
            angles.cuda(),
        ).cuda()
        y_cuda = view_cuda(x.cuda())
        assert y_cuda.shape == (4, 32)
        assert torch.allclose(y_cpu, y_cuda.cpu(), atol=1e-4, rtol=1e-4)


def test_freeact_execution_view() -> None:
    in_f, out_f = 64, 32
    base_linear = nn.Linear(in_f, out_f, bias=False)

    # Low rank subspace of rank 4
    u = torch.randn(in_f, 4)
    v = torch.randn(4, in_f)
    proj = u @ v  # [in_f, in_f]
    hp_w = torch.randn(out_f, in_f)

    view = FreeActExecutionView(base_linear, proj, hp_w)
    x = torch.randn(3, in_f)
    y = view(x)
    assert y.shape == (3, out_f)
    assert not torch.isnan(y).any()

    meta = view.execution_metadata()
    assert meta["module_type"] == "FreeActExecutionView"
    assert meta["dim"] == in_f
