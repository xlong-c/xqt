"""Screen affine ExpCast encoders on sampled INT8-QK/FP8-V attention."""

from __future__ import annotations

import argparse
import json
import math

import torch
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from benchmark_sageattention_sm89 import parse_shape
from diagnose_vc_attention_sm89_accuracy import _LOG2E, simulated_quant


def grid():
    yield 1.0, 119.65
    for slope in (0.97, 0.985, 1.0, 1.015, 1.03):
        for bias in (117.0, 117.75, 118.5, 119.25, 120.0, 120.75, 121.5):
            yield slope, bias


@torch.inference_mode()
def sweep(heads, length, seed, *, piecewise=False):
    shape = (1, heads, length, 128)
    gen = torch.Generator(device="cuda").manual_seed(seed)
    q, k, v = [
        torch.randn(shape, dtype=torch.bfloat16, device="cuda", generator=gen)
        for _ in range(3)
    ]
    indices = torch.linspace(0, length - 1, min(128, length), device="cuda").long()
    with sdpa_kernel(SDPBackend.MATH):
        ref = F.scaled_dot_product_attention(
            q.index_select(2, indices).float(), k.float(), v.float()
        )[0]
    config = (
        [(1.0, 119.65, 0.0)]
        + [
            (1.0, bias, curvature)
            for bias in (119.85, 120.0, 120.15)
            for curvature in (1.5, 2.0, 2.5)
        ]
        if piecewise
        else [(slope, bias, 0.0) for slope, bias in grid()]
    )
    sums = torch.zeros(len(config) + 1, device="cuda")
    pad = -length % 32
    for h in range(heads):
        qt, kt, vt = (
            F.pad(t[0, h].float(), (0, 0, 0, pad)).view(-1, 32, 128) for t in (q, k, v)
        )
        qq = simulated_quant(qt, (-2, -1), int8=True).flatten(0, 1)
        kk = simulated_quant(kt, (-2, -1), int8=True).flatten(0, 1)
        vv = simulated_quant(vt, (-2, -1)).flatten(0, 1)[:length]
        for block, index in enumerate(indices.split(32)):
            scores = (qq[index] @ kk.T) * 128**-0.5
            scores[:, length:] = -torch.inf
            tiles = scores.view(len(index), -1, 32)
            peak = tiles.amax(-1).cummax(-1).values.unsqueeze(-1)
            delta = tiles - peak
            fix = ((peak - peak[:, -1:]) * _LOG2E).exp2()
            target = ref[h, block * 32 : block * 32 + len(index)]
            if piecewise:
                x = (delta * _LOG2E).clamp_min(-16.0)
                frac = x - x.floor()
                curvature_term = frac * (1.0 - frac)
            for j in range(len(config) + 1):
                if j == len(config):
                    codes = ((delta * _LOG2E).exp2() * 256).to(torch.float8_e4m3fn)
                else:
                    slope, bias, curvature = config[j]
                    if curvature:
                        a = (8.0 * x + bias) - curvature * curvature_term
                    else:
                        a = torch.full_like(delta, bias).addcmul(
                            delta, torch.full((), slope * 8 * _LOG2E, device="cuda")
                        )
                    codes = (
                        a.round()
                        .clamp(0, 126)
                        .to(torch.uint8)
                        .view(torch.float8_e4m3fn)
                    )
                weights = (codes.float() * fix).flatten(1)[:, :length]
                approx = (
                    ((weights @ vv) / weights.sum(-1, keepdim=True)).bfloat16().float()
                )
                sums[j] += (approx - target).square().sum()
    norm = ref.square().sum().item()
    results = [
        dict(
            slope=slope,
            bias=bias,
            curvature=curvature,
            relative_l2=math.sqrt(error / norm),
        )
        for (slope, bias, curvature), error in zip(
            config, sums[:-1].tolist(), strict=True
        )
    ]
    return dict(
        shape=shape,
        seed=seed,
        baseline=results[0],
        exact_exp_e4m3=math.sqrt(sums[-1].item() / norm),
        ranked=sorted(results, key=lambda row: row["relative_l2"]),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shape", type=parse_shape, default=(7, 73397))
    parser.add_argument("--seed", type=int, action="append")
    parser.add_argument("--piecewise", action="store_true")
    args = parser.parse_args()
    torch.set_float32_matmul_precision("highest")
    print(
        json.dumps(
            [
                sweep(*args.shape, seed, piecewise=args.piecewise)
                for seed in (args.seed or [1729, 2026])
            ],
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
