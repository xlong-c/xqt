"""Same-machine Ada baseline: official SageAttention 2.x, BF16 Flash SDPA and VC R-094."""

from __future__ import annotations

import argparse
import importlib
import json
import subprocess
import sys
import tempfile
from collections import defaultdict
from hashlib import file_digest
from pathlib import Path
from statistics import median

import torch
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from benchmark_vc_attention_sm89 import parse_shape

from xqt.kernels.ops.attention import vc_attention

_WARMUP = 10
_ROUNDS = 5
_SEED = 1729
_PINNED = "eb615cf6cf4d221338033340ee2de1c37fbdba4a"
_VC_R094_SHA256 = "5c55bce4838588d39c95dca4cfe44c42f7a4d2a344c3c8d070122434a9ecacde"


def sha256(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def rotated(items, index):
    offset = index % len(items)
    return items[offset:] + items[:offset]


def elapsed_ms(call, repetitions):
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    start.record()
    for _ in range(repetitions):
        call()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) / repetitions


def errors(output, reference, indices):
    if not torch.isfinite(output).all().item():
        raise RuntimeError("Nonfinite attention output on finite benchmark input")
    sample = output.index_select(2, indices).float()
    residual = sample - reference
    rel = (residual.norm() / reference.norm()).item()
    if not rel < 0.15:
        raise RuntimeError(
            f"Large relative L2 error on the FP32 SDPA sample: {rel:.4f}"
        )
    return {
        "relative_l2": rel,
        "max_abs": residual.abs().max().item(),
        "cosine": F.cosine_similarity(
            sample.flatten(), reference.flatten(), dim=0
        ).item(),
    }


def profile_routes(routes):
    """Use a paired trace; group default-stream GPU events by the ending main kernel."""
    names = {
        "flash_sdpa": "flash_fwd_kernel",
        "sage_default": "qk_int_sv_f8_attn_kernel",
        "sage_per_warp": "qk_int_sv_f8_attn_kernel",
        "vc_r094": "::attention<",
    }
    names.update({name: "::attention<" for name, _ in routes if name.startswith("vc_")})
    names.update({name: "::attention_warp_reuse(" for name, _ in routes if name.startswith("vc_warp_reuse_q")})
    names = {name: names[name] for name, _ in routes}
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CUDA]
    ) as prof:
        order = []
        for index in range(6):
            for name, call in rotated(routes, index):
                order.append(name)
                call()
        torch.cuda.synchronize()
    with tempfile.TemporaryDirectory() as tmp:
        trace = Path(tmp) / "cuda.json"
        prof.export_chrome_trace(str(trace))
        events = json.loads(trace.read_text())["traceEvents"]
    kernels = {name: defaultdict(list) for name in names}
    main_times = defaultdict(list)
    route_iter = iter(order)
    route = next(route_iter)
    events = sorted(
        (e for e in events if e.get("cat") == "kernel"), key=lambda e: e["ts"]
    )
    partial_attention_ms = 0.0
    for i, e in enumerate(events):
        name, duration = e["name"], e["dur"] / 1000
        if route is None:
            raise RuntimeError(
                f"Unexpected CUDA kernel after the last attention: {name}"
            )
        kernels[route][name].append(duration)
        if route == "flash_sdpa" and "flash_fwd_splitkv_kernel" in name:
            if (
                i + 1 < len(events)
                and "flash_fwd_splitkv_combine_kernel" in events[i + 1]["name"]
            ):
                partial_attention_ms = duration
                continue
            main_times[route].append(duration)
            route = next(route_iter, None)
        elif route == "flash_sdpa" and "flash_fwd_splitkv_combine_kernel" in name:
            main_times[route].append(partial_attention_ms + duration)
            partial_attention_ms = 0.0
            route = next(route_iter, None)
        elif route.startswith("vc_") and "merge_kv_splits<" in name:
            main_times[route].append(partial_attention_ms + duration)
            partial_attention_ms = 0.0
            route = next(route_iter, None)
        elif any(token in name for token in names.values()):
            if names[route] not in name:
                raise RuntimeError(f"Unexpected main CUDA kernel for {route}: {name}")
            if (
                route.startswith("vc_")
                and i + 1 < len(events)
                and "merge_kv_splits<" in events[i + 1]["name"]
            ):
                partial_attention_ms = duration
                continue
            main_times[route].append(duration)
            route = next(route_iter, None)
    if route is not None:
        raise RuntimeError(f"Missing main CUDA kernel for {route}")
    return {
        name: {
            "main_kernel_median_ms": median(main_times[name]),
            "other_kernels_ms_per_call": (
                sum(sum(times) for times in kernels[name].values())
                - sum(main_times[name])
            )
            / len(main_times[name]),
            "kernels": dict(kernels[name]),
        }
        for name in names
    }


def compare(heads, length, sage, vc_library, *, profile):
    shape = (1, heads, length, 128)
    generator = torch.Generator(device="cuda").manual_seed(_SEED)
    q, k, v = [
        torch.randn(shape, device="cuda", dtype=torch.bfloat16, generator=generator)
        for _ in range(3)
    ]
    routes = [
        ("flash_sdpa", lambda: F.scaled_dot_product_attention(q, k, v)),
        ("sage_default", lambda: sage.sageattn(q, k, v)),
        (
            "sage_per_warp",
            lambda: sage.sageattn_qk_int8_pv_fp8_cuda(
                q, k, v, qk_quant_gran="per_warp", pv_accum_dtype="fp32+fp16"
            ),
        ),
        ("vc_r094", lambda: vc_attention(q, k, v, library=vc_library)),
    ]
    indices = torch.linspace(0, length - 1, min(length, 128), device="cuda").long()
    with sdpa_kernel(SDPBackend.MATH):
        reference = F.scaled_dot_product_attention(
            q.index_select(2, indices).float(), k.float(), v.float()
        )
    timings = {name: [] for name, _ in routes}
    repetitions = 8 if length >= 16384 else 30
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        accuracy = {name: errors(call(), reference, indices) for name, call in routes}
        for index in range(_WARMUP):
            for _, call in rotated(routes, index):
                call()
        torch.cuda.synchronize()
        for index in range(_ROUNDS):
            for name, call in rotated(routes, index):
                timings[name].append(elapsed_ms(call, repetitions))
        profiles = profile_routes(routes) if profile else None
    medians = {name: median(times) for name, times in timings.items()}
    return {
        "shape": shape,
        "sample_queries": indices.numel(),
        "error_vs_fp32_sdpa": accuracy,
        "full_call_median_ms": medians,
        "flash_over_route_speedup": {
            name: medians["flash_sdpa"] / ms for name, ms in medians.items()
        },
        "vc_r094_over_sage_speedup": {
            name: medians["vc_r094"] / ms
            for name, ms in medians.items()
            if name.startswith("sage_")
        },
        "calls_per_round": repetitions,
        "full_call_rounds_ms": timings,
        "cuda_profile": profiles,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "upstream", type=Path, help="In-place build of the official SageAttention repo"
    )
    parser.add_argument("vc_library", type=Path)
    parser.add_argument(
        "--shape", type=parse_shape, action="append", metavar="HEADSxLENGTH"
    )
    parser.add_argument("--profile-shape", type=parse_shape, metavar="HEADSxLENGTH")
    args = parser.parse_args()
    root = args.upstream.resolve(strict=True)
    revision = subprocess.check_output(
        ["git", "-C", str(root), "rev-parse", "HEAD"], text=True
    ).strip()
    if revision != _PINNED:
        raise RuntimeError(
            f"Expected official v2.2.0 revision {_PINNED}, got {revision}"
        )
    subprocess.run(
        ["git", "-C", str(root), "diff", "--quiet", "HEAD", "--"], check=True
    )
    library = args.vc_library.resolve(strict=True)
    vc_digest = sha256(library)
    if vc_digest != _VC_R094_SHA256:
        parser.error(f"expected the frozen VC R-094 library, got SHA-256 {vc_digest}")
    if torch.cuda.get_device_capability() != (8, 9):
        raise RuntimeError("Benchmark requires an Ada SM89 CUDA device")
    if torch.cuda.current_stream() != torch.cuda.default_stream():
        raise RuntimeError("Official SM89 launches use the default stream")
    sys.path.insert(0, str(root))
    sage = importlib.import_module("sageattention")
    binaries = {}
    for suffix in ("_qattn_sm89", "_fused"):
        module = importlib.import_module(f"sageattention.{suffix}")
        binary = Path(module.__file__).resolve(strict=True)
        if not binary.is_relative_to(root):
            raise RuntimeError(f"Unexpected SageAttention binary: {binary}")
        binaries[suffix] = {"file": binary.name, "sha256": sha256(binary)}
    shapes = args.shape or [
        (8, 8192),
        (8, 8193),
        (8, 32768),
        (8, 32769),
        (7, 73397),
        (14, 73397),
    ]
    if args.profile_shape and args.profile_shape not in shapes:
        parser.error("--profile-shape must be among the timed shapes")
    with torch.inference_mode():
        report = {
            "device": torch.cuda.get_device_name(),
            "compute_capability": torch.cuda.get_device_capability(),
            "torch": torch.__version__,
            "torch_cuda": torch.version.cuda,
            "sageattention_revision": revision,
            "sageattention_binaries": binaries,
            "sageattention_default": "SM89 CUDA INT8 QK per_thread, FP8 PV fp32+fp16, smooth_k=True",
            "sageattention_per_warp": "Same as default except official per_warp Q/K quantization",
            "vc_library": {"file": library.name, "sha256": vc_digest},
            "dtype": "bfloat16",
            "input": f"synthetic Gaussian, seed {_SEED} reset per shape",
            "causal": False,
            "timing": "rotated eager CUDA event means on the default stream; all preparation included",
            "warmup": _WARMUP,
            "rounds": _ROUNDS,
            "cases": [
                compare(h, s, sage, library, profile=(h, s) == args.profile_shape)
                for h, s in shapes
            ],
        }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
