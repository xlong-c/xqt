"""Attribute sampled Ada VC attention error, without using emulation as a speed baseline."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from benchmark_sageattention_sm89 import _SEED, _VC_R094_SHA256, parse_shape, sha256
from xqt.kernels.ops.attention import vc_attention

_TILE = 32
_LOG2E = 1.4426950408889634


def simulated_quant(x, axis, *, int8=False):
    limit = 127 if int8 else 448
    scale = (x.abs().amax(dim=axis, keepdim=True) / limit).clamp_min(1e-30)
    y = x * scale.reciprocal()
    if int8:
        y = y.round().clamp(-limit, limit)
    else:
        y = y.clamp(-limit, limit).to(torch.float8_e4m3fn).float()
    return y * scale


def approximate_weights(
    scores, length, encoding, *, tile_size=_TILE, probability_shift=0
):
    """Express each tile's coded weights in the basis of the final row max."""
    rows = scores.view(scores.size(0), -1, tile_size)
    prefix = rows.amax(-1).cummax(-1).values.unsqueeze(-1)
    log2_weight = (rows - prefix) * _LOG2E
    if encoding == "expcast":
        # addcmul uses an FMA, as does the CUDA encoder. All codes are nonnegative.
        scaled = torch.full_like(log2_weight, 119.65).addcmul(
            rows - prefix, torch.full((), 8 * _LOG2E, device=scores.device)
        )
        codes = scaled.round().clamp(0, 120).to(torch.uint8)
        local = codes.view(torch.float8_e4m3fn).float()
    elif encoding in ("expcast_piecewise", "expcast_small_bias", "expcast_small_tail"):
        x = log2_weight.clamp_min(-16.0)
        frac = x - x.floor()
        bias = 120.0 if encoding == "expcast_piecewise" else 72.0
        codes = 8.0 * x + bias - 2.5 * frac * (1.0 - frac)
        if encoding == "expcast_small_tail":
            # Linear approximation of subnormal codes through (-10, 2) and (-8, 8).
            codes = torch.where(x < -8.0, 3.0 * (x + 8.0) + 8.0, codes)
        local = (
            codes.round()
            .clamp(0, int(bias))
            .to(torch.uint8)
            .view(torch.float8_e4m3fn)
            .float()
        )
    elif encoding == "exp_e4m3":
        local = (log2_weight.exp2() * 256).to(torch.float8_e4m3fn).float()
    else:
        raise ValueError(encoding)
    if probability_shift:
        local = (local * 2.0**-probability_shift).to(torch.float8_e4m3fn).float()
    fix = ((prefix - prefix[:, -1:]) * _LOG2E).exp2()
    weights = (local * fix).flatten(1)[:, :length]
    return weights / weights.sum(-1, keepdim=True)


def measure(candidate, reference):
    residual = candidate - reference
    return {
        "relative_l2": (residual.norm() / reference.norm()).item(),
        "max_abs": residual.abs().max().item(),
        "cosine": F.cosine_similarity(
            candidate.flatten(), reference.flatten(), dim=0
        ).item(),
    }


@torch.inference_mode()
def diagnose(heads, length, library):
    shape = (1, heads, length, 128)
    generator = torch.Generator(device="cuda").manual_seed(_SEED)
    q, k, v = [
        torch.randn(shape, device="cuda", dtype=torch.bfloat16, generator=generator)
        for _ in range(3)
    ]
    indices = torch.linspace(0, length - 1, min(length, 128), device="cuda").long()
    native = vc_attention(q, k, v, library=library)
    if not torch.isfinite(native).all().item():
        raise RuntimeError("Nonfinite native output")
    native = native[0].index_select(1, indices).float()
    with sdpa_kernel(SDPBackend.MATH):
        reference = F.scaled_dot_product_attention(
            q.index_select(2, indices).float(), k.float(), v.float()
        )[0]
    modes = (
        ("fp32_materialized", "fp32", "fp32", "softmax"),
        ("qk_only", "e4m3", "fp32", "softmax"),
        ("v_only", "fp32", "tile", "softmax"),
        ("expcast_only", "fp32", "fp32", "expcast"),
        ("exp_e4m3_only", "fp32", "fp32", "exp_e4m3"),
        ("r094_emulated", "e4m3", "tile", "expcast"),
        ("r094_with_exact_exp_e4m3", "e4m3", "tile", "exp_e4m3"),
        ("r094_channel_v", "e4m3", "channel", "expcast"),
        ("r094_int8_qk", "int8", "tile", "expcast"),
        ("r094_int8_qk_channel_v", "int8", "channel", "expcast"),
        ("int8_qk_channel_v_exact_exp_e4m3", "int8", "channel", "exp_e4m3"),
    )
    out = {name: [] for name, *_ in modes}
    padding = -length % _TILE
    for head in range(heads):
        q_tiles, k_tiles, v_tiles = (
            F.pad(t[0, head].float(), (0, 0, 0, padding)).view(-1, _TILE, 128)
            for t in (q, k, v)
        )
        sources = {
            "fp32": (q_tiles, k_tiles),
            "e4m3": tuple(simulated_quant(t, (-2, -1)) for t in (q_tiles, k_tiles)),
            "int8": tuple(
                simulated_quant(t, (-2, -1), int8=True) for t in (q_tiles, k_tiles)
            ),
        }
        original_v = v_tiles.flatten(0, 1)[:length]
        values = {
            "fp32": original_v,
            "tile": simulated_quant(v_tiles, (-2, -1)).flatten(0, 1)[:length],
            "channel": simulated_quant(original_v, 0),
        }
        parts = {name: [] for name in out}
        for index in indices.split(32):
            weights = {}
            for name, qa, va, encoding in modes:
                if (qa, encoding) not in weights:
                    queries, keys = sources[qa]
                    scores = (queries.flatten(0, 1)[index] @ keys.flatten(0, 1).T) * (
                        128**-0.5
                    )
                    scores[:, length:] = -torch.inf
                    weights[qa, encoding] = (
                        scores[:, :length].softmax(-1)
                        if encoding == "softmax"
                        else approximate_weights(scores, length, encoding)
                    )
                parts[name].append(weights[qa, encoding] @ values[va])
        for name in out:
            out[name].append(torch.cat(parts[name]))
    stacked = {name: torch.stack(parts) for name, parts in out.items()}
    accuracy = {name: measure(t, reference) for name, t in stacked.items()}
    accuracy["r094_native"] = measure(native, reference)
    # Account for the final output rounding, but not for Tensor Core/online reduction order.
    rec = stacked["r094_emulated"].bfloat16().float()
    agreement = measure(rec, native)
    # The emulation is not bitwise: it applies dequantization before matmul,
    # not after the FP8 MMA and does not exactly reproduce round/scale ties.
    # Small deltas between modes are not decisive without a native test.
    error_delta = abs(
        accuracy["r094_emulated"]["relative_l2"]
        - accuracy["r094_native"]["relative_l2"]
    )
    if (
        accuracy["fp32_materialized"]["relative_l2"] > 5e-5
        or agreement["relative_l2"] > 0.015
        or error_delta > 0.0025
    ):
        raise RuntimeError(
            f"Sampled emulation mismatch: {accuracy['fp32_materialized']=}, {agreement=}"
        )
    return {
        "shape": shape,
        "input_dtype": "bfloat16",
        "device": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "compute_capability": torch.cuda.get_device_capability(),
        "seed": _SEED,
        "r094_sha256": _VC_R094_SHA256,
        "queries_per_head": indices.numel(),
        "error_vs_fp32_sdpa": accuracy,
        "emulated_bf16_vs_native": agreement,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("library", type=Path)
    parser.add_argument("--shape", type=parse_shape, default=(7, 73397))
    args = parser.parse_args()
    if sha256(args.library) != _VC_R094_SHA256:
        raise RuntimeError("Expected the frozen R-094 library")
    torch.set_float32_matmul_precision("highest")
    print(json.dumps(diagnose(*args.shape, args.library), indent=2))


if __name__ == "__main__":
    main()
