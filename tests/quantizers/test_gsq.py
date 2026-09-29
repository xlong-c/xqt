"""Tests for GSQ Gumbel-Softmax Scalar Quantization."""

from __future__ import annotations

import pytest
import torch
from torch import nn

from xqt.compression.quant.quantizers.gsq import (
    GSQQuantizer,
    GSQWeightOnlyLinear,
    quantize_weight_gsq,
    quantize_with_gsq,
)


def test_quantize_weight_gsq_2bit() -> None:
    torch.manual_seed(42)
    out_features = 16
    in_features = 64
    w = torch.randn(out_features, in_features)

    packed_qweight, scales, zero_points = quantize_weight_gsq(
        w, bits=2, group_size=32, num_steps=20
    )

    linear = GSQWeightOnlyLinear(
        in_features=in_features,
        out_features=out_features,
        bits=2,
        group_size=32,
        qweight=packed_qweight,
        scales=scales,
    )
    dequant = linear.unpack_weights()

    assert dequant.shape == (out_features, in_features)
    # Cosine similarity between original and 2-bit reconstruction should be high (> 0.85)
    cos_sim = torch.cosine_similarity(w.flatten(), dequant.flatten(), dim=0)
    assert cos_sim.item() > 0.85


def test_quantize_weight_gsq_3bit() -> None:
    torch.manual_seed(42)
    out_features = 16
    in_features = 64
    w = torch.randn(out_features, in_features)

    packed_qweight, scales, zero_points = quantize_weight_gsq(
        w, bits=3, group_size=32, num_steps=20
    )

    linear = GSQWeightOnlyLinear(
        in_features=in_features,
        out_features=out_features,
        bits=3,
        group_size=32,
        qweight=packed_qweight,
        scales=scales,
    )
    dequant = linear.unpack_weights()

    assert dequant.shape == (out_features, in_features)
    # 3-bit cosine similarity should be even higher (> 0.93)
    cos_sim = torch.cosine_similarity(w.flatten(), dequant.flatten(), dim=0)
    assert cos_sim.item() > 0.93


def test_quantize_weight_gsq_4bit() -> None:
    torch.manual_seed(42)
    out_features = 16
    in_features = 64
    w = torch.randn(out_features, in_features)

    packed_qweight, scales, zero_points = quantize_weight_gsq(
        w, bits=4, group_size=32, num_steps=20
    )

    linear = GSQWeightOnlyLinear(
        in_features=in_features,
        out_features=out_features,
        bits=4,
        group_size=32,
        qweight=packed_qweight,
        scales=scales,
    )
    dequant = linear.unpack_weights()

    assert dequant.shape == (out_features, in_features)
    cos_sim = torch.cosine_similarity(w.flatten(), dequant.flatten(), dim=0)
    assert cos_sim.item() > 0.97


def test_gsq_weight_only_linear_forward() -> None:
    torch.manual_seed(42)
    out_features = 8
    in_features = 32
    w = torch.randn(out_features, in_features)
    bias = torch.randn(out_features)

    packed_qweight, scales, _ = quantize_weight_gsq(w, bits=3, group_size=16, num_steps=15)

    mod = GSQWeightOnlyLinear(
        in_features=in_features,
        out_features=out_features,
        bits=3,
        group_size=16,
        qweight=packed_qweight,
        scales=scales,
        bias=bias,
    )

    x = torch.randn(4, in_features)
    out = mod(x)
    assert out.shape == (4, out_features)
    assert torch.isfinite(out).all()


def test_quantize_with_gsq_end_to_end() -> None:
    class ToyMLP(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.fc1 = nn.Linear(32, 64)
            self.fc2 = nn.Linear(64, 16)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.fc2(torch.relu(self.fc1(x)))

    torch.manual_seed(42)
    model = ToyMLP()
    x = torch.randn(2, 32)
    with torch.no_grad():
        orig_out = model(x)

    res = quantize_with_gsq(model, bits=3, group_size=32, num_steps=15)
    assert len(res.quantized_modules) == 2
    assert isinstance(model.fc1, GSQWeightOnlyLinear)
    assert isinstance(model.fc2, GSQWeightOnlyLinear)

    with torch.no_grad():
        quant_out = model(x)

    assert quant_out.shape == orig_out.shape
    assert torch.isfinite(quant_out).all()
    # PPL/MSE error should be bounded
    assert torch.nn.functional.mse_loss(quant_out, orig_out).item() < 1.0
