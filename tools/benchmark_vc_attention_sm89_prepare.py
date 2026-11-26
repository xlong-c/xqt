"""Compare short VC preparation using the local R-241 probe and frozen Sage baseline.

The CUDA probe and its reference packers are loaded from the R-241 build
artifacts recorded in the operator optimization records.
"""

from argparse import ArgumentParser
import json
from pathlib import Path
from statistics import median
import sys

import torch
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from xqt.kernels.ops._impl.triton import vc_attention_prepare_sm89 as fused_prepare

RUN = Path(__file__).resolve().parents[1] / "build/xqt-vc-attention/r242"
sys.path.insert(0, str(RUN.parent / "r241"))
from bench_combined import (  # noqa: E402
    ROOT,
    build,
    direct_value,
    elapsed_ms,
    errors,
    load_reference,
    prepare_layout,
    rotated,
    sha256,
    trace_routes,
)


def run_case(sage, probe, heads, length, seed, trace):
    shape = (1, heads, length, 128)
    generator = torch.Generator(device="cuda").manual_seed(seed)
    q, k, v = [
        torch.randn(shape, device="cuda", dtype=torch.bfloat16, generator=generator)
        for _ in range(3)
    ]
    query_tile = 64 if length in (2049, 3072, 4096) else 128
    mode = (19 if length in (3072, 4096) else 20) if query_tile == 64 else 15

    def prepare_inputs(route):
        if route == "baseline":
            mean = k.mean(2, keepdim=True)
            query_key = prepare_layout(q, k, mean, query_tile, 32)
            value = direct_value(v, 4)
            return (*query_key, *value, mean)
        return fused_prepare.prepare_short_vc_attention(
            q,
            k,
            v,
            query_tile=query_tile,
            fuse_mean=route.startswith("full"),
            qk_warps=8 if route.endswith("w8") else 4,
        )

    def call(route):
        torch.cuda.set_device(v.device)
        qi, qs, ki, ks, val, vs, residual, _ = prepare_inputs(route)
        output = torch.empty_like(q)
        probe.forward(qi, ki, val, output, qs, ks, vs, residual, mode)
        return output

    def flash():
        with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
            return F.scaled_dot_product_attention(q, k, v)

    candidates = ("baseline", "qk_fused", "full_fused", "full_fused_w8")
    baseline = prepare_inputs("baseline")
    packs = {}
    for name in candidates[1:]:
        prepared = prepare_inputs(name)
        packs[name] = {
            key: int((lhs.view(dtype) != rhs.view(dtype)).count_nonzero().item())
            for key, dtype, lhs, rhs in zip(
                ("qi", "qs", "ki", "ks", "vi", "vs", "residual", "mean"),
                (
                    torch.int8,
                    torch.int32,
                    torch.int8,
                    torch.int32,
                    torch.uint8,
                    torch.int32,
                    torch.int32,
                    torch.int16,
                ),
                baseline,
                prepared,
                strict=True,
            )
        }
        torch.testing.assert_close(baseline[6], prepared[6], atol=1e-7, rtol=0)
    del baseline, prepared
    routes = [("flash_bf16", flash), ("sage", lambda: sage.sageattn(q, k, v))]
    routes.extend((name, lambda name=name: call(name)) for name in candidates)
    indices = torch.linspace(0, length - 1, min(length, 128), device="cuda").long()
    with sdpa_kernel(SDPBackend.MATH):
        ref = F.scaled_dot_product_attention(
            q.index_select(2, indices).float(), k.float(), v.float()
        )
    outputs = {name: fn() for name, fn in routes}
    accuracy = {name: errors(value, ref, indices) for name, value in outputs.items()}
    bits = {
        name: int(
            (outputs[name].view(torch.int16) != outputs["baseline"].view(torch.int16))
            .count_nonzero()
            .item()
        )
        for name in candidates[1:]
    }
    for name in candidates[1:]:
        torch.testing.assert_close(
            outputs[name], outputs["baseline"], atol=0.001, rtol=0.01
        )
    del outputs, ref
    for i in range(12):
        for _, fn in rotated(routes, i):
            fn()
    torch.cuda.synchronize()
    times = {name: [] for name, _ in routes}
    prep_times = {name: [] for name in candidates}
    prep_routes = [
        (name, lambda name=name: prepare_inputs(name)) for name in candidates
    ]
    for i in range(9):
        for name, fn in rotated(routes, i):
            times[name].append(elapsed_ms(fn, 60))
        for name, fn in rotated(prep_routes, i):
            prep_times[name].append(elapsed_ms(fn, 60))
    result = {
        "shape": shape,
        "query_tile": query_tile,
        "mode": mode,
        "packs_bit_mismatches": packs,
        "output_bit_mismatches": bits,
        "error_vs_fp32_sdpa": accuracy,
        "rounds_ms": times,
        "median_ms": {n: median(t) for n, t in times.items()},
        "prep_rounds_ms": prep_times,
        "prep_median_ms": {n: median(t) for n, t in prep_times.items()},
    }
    if trace:
        result["trace"] = trace_routes(
            [
                (n, fn)
                for n, fn in routes
                if n
                in (
                    "flash_bf16",
                    "baseline",
                    "qk_fused",
                    "full_fused",
                    "full_fused_w8",
                )
            ],
            f"../r242/h{heads}-l{length}",
        )
        for entry in result["trace"].values():
            kernels = entry["kernels"]
            attention = entry["kernel_us"].get("attention", 0.0)
            entry["attention_us"] = attention
            entry["preparation_us"] = (
                sum(k["us_per_call"] for k in kernels.values()) - attention
            )
            entry["preparation_gpu_activities"] = round(
                sum(
                    info["launches_per_call"]
                    for kernel, info in kernels.items()
                    if (
                        "qk_int_sv_f8_attn_kernel" not in kernel
                        and "flash_fwd" not in kernel
                        and "flash_attention" not in kernel
                    )
                )
            )
    return result


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--trace", action="store_true")
    parser.add_argument("lengths", type=int, nargs="+")
    args = parser.parse_args()
    RUN.mkdir(parents=True, exist_ok=True)
    sage, upstream = load_reference(ROOT / "build/xqt-sageattention/upstream-v2.2.0")
    probe = build()
    with torch.inference_mode():
        cases = [
            run_case(sage, probe, 8, length, args.seed, args.trace)
            for length in args.lengths
        ]
    print(
        json.dumps(
            {
                "gpu": torch.cuda.get_device_name(),
                "torch": torch.__version__,
                "seed": args.seed,
                "upstream": upstream,
                "probe_sha256": sha256(Path(probe.__file__)),
                "prepare_sha256": sha256(Path(fused_prepare.__file__)),
                "cases": cases,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
