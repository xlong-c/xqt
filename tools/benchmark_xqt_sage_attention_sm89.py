"""Compare XQT native Ada Sage-style attention against official SageAttention 2.2.0."""

from __future__ import annotations

import argparse
import importlib
import json
import subprocess
import sys
from hashlib import file_digest
from pathlib import Path
from statistics import median

import torch
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from xqt.kernels.ops._impl.cuda.sage_attention_sm89 import _build, sage_attention_forward_cuda
from xqt.kernels.ops.attention import sage_attention_sm89

_PINNED = "eb615cf6cf4d221338033340ee2de1c37fbdba4a"


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def parse_shape(text: str) -> tuple[int, int]:
    try:
        heads, length = map(int, text.lower().split("x"))
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Expected HEADSxLENGTH") from exc
    if heads <= 0 or length <= 0:
        raise argparse.ArgumentTypeError("Heads and length must be positive")
    return heads, length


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
    relative_l2 = (residual.norm() / reference.norm()).item()
    if not relative_l2 < 0.15:
        raise RuntimeError(f"Large relative L2 error on the FP32 SDPA sample: {relative_l2:.4f}")
    return {
        "relative_l2": relative_l2,
        "max_abs": residual.abs().max().item(),
        "cosine": F.cosine_similarity(sample.flatten(), reference.flatten(), dim=0).item(),
    }


def load_reference(root):
    revision = subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()
    if revision != _PINNED:
        raise RuntimeError(f"Expected official SageAttention {_PINNED}, got {revision}")
    subprocess.run(["git", "-C", str(root), "diff", "--quiet", "HEAD", "--"], check=True)
    sys.path.insert(0, str(root))
    sage = importlib.import_module("sageattention")
    binaries = {}
    for suffix in ("_fused", "_qattn_sm89"):
        binary = Path(importlib.import_module(f"sageattention.{suffix}").__file__).resolve(strict=True)
        if not binary.is_relative_to(root):
            raise RuntimeError(f"Unexpected SageAttention binary: {binary}")
        binaries[suffix] = sha256(binary)
    return sage, {"revision": revision, "binaries_sha256": binaries}


@torch.inference_mode()
def compare(sage, heads, length, args):
    shape = (1, heads, length, 128)
    generator = torch.Generator(device="cuda").manual_seed(args.seed)
    q, k, v = [torch.randn(shape, device="cuda", dtype=torch.bfloat16, generator=generator) for _ in range(3)]
    routes = [("sage_2_2", lambda: sage.sageattn(q, k, v))]
    for schedule in args.schedule:
        if schedule:
            name = "xqt_" + "_".join(map(str, schedule))
            routes.append((name, lambda schedule=schedule: sage_attention_forward_cuda(q, k, v, _schedule=schedule)))
        else:
            routes.append(("xqt", lambda: sage_attention_sm89(q, k, v)))
    indices = torch.linspace(0, length - 1, min(length, 128), device="cuda").long()
    with sdpa_kernel(SDPBackend.MATH):
        reference = F.scaled_dot_product_attention(q.index_select(2, indices).float(), k.float(), v.float())
    accuracy = {name: errors(call(), reference, indices) for name, call in routes}
    del reference
    raw = {name: [] for name, _ in routes}
    reps = 8 if length >= 16384 else 30
    if args.quick:
        reps = min(reps, 4)
    for i in range(args.warmup):
        for _, call in rotated(routes, i):
            call()
    torch.cuda.synchronize()
    for i in range(args.rounds):
        for name, call in rotated(routes, i):
            raw[name].append(elapsed_ms(call, reps))
    ms = {name: median(times) for name, times in raw.items()}
    return {
        "shape": shape, "sample_queries": indices.numel(), "calls_per_round": reps,
        "relative_error_vs_fp32": accuracy, "full_call_rounds_ms": raw, "median_ms": ms,
        "latency_over_sage": {name: t / ms["sage_2_2"] for name, t in ms.items() if name != "sage_2_2"},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--shape", type=parse_shape, action="append")
    parser.add_argument("--seed", type=int, default=1729)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--schedule", type=int, nargs=6, action="append", metavar=("K_TILE", "K_GROUP", "CTAS", "Q_TILE", "HALF_PV", "PACK_SMEM"))
    args = parser.parse_args()
    if args.rounds <= 0 or args.warmup < 0:
        parser.error("rounds must be positive and warmup must be nonnegative")
    if torch.cuda.get_device_capability() != (8, 9) or torch.cuda.current_stream() != torch.cuda.default_stream():
        raise RuntimeError("Benchmark requires SM89 on the default CUDA stream")
    sage, upstream = load_reference(args.upstream.resolve(strict=True))
    args.schedule = [tuple(s) for s in args.schedule] if args.schedule else [()]
    libraries = {str(s): sha256(_build(*s)[1]) for s in args.schedule}
    shapes = args.shape or [(8, 2049), (8, 8192), (8, 8193), (8, 32768), (8, 32769), (7, 73397)]
    report = {
        "device": torch.cuda.get_device_name(), "torch": torch.__version__, "torch_cuda": torch.version.cuda,
        "upstream": upstream, "xqt_library_sha256": libraries, "seed": args.seed,
        "dtype": "bfloat16", "is_causal": False, "warmup": args.warmup, "rounds": args.rounds,
        "timing": "default-stream CUDA events, eager calls, rotating order, all preparation included",
        "cases": [compare(sage, heads, length, args) for heads, length in shapes],
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
