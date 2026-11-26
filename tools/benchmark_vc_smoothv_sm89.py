"""Measure the native smooth-V ablation against R-094 and pinned SageAttention."""

from __future__ import annotations

import argparse
import importlib
import json
import sys
from pathlib import Path
from statistics import median

import torch
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from benchmark_sageattention_sm89 import (
    _PINNED,
    _SEED,
    _VC_R094_SHA256,
    elapsed_ms,
    errors,
    parse_shape,
    rotated,
    sha256,
)
from xqt.kernels.ops.attention import vc_attention


def run(heads: int, length: int, root: Path, library: Path) -> dict[str, object]:
    shape = (1, heads, length, 128)
    gen = torch.Generator(device="cuda").manual_seed(_SEED)
    q, k, v = [
        torch.randn(shape, device="cuda", dtype=torch.bfloat16, generator=gen)
        for _ in range(3)
    ]
    sys.path.insert(0, str(root))
    sage = importlib.import_module("sageattention")
    calls = [
        ("sage_default", lambda: sage.sageattn(q, k, v)),
        ("vc_r094", lambda: vc_attention(q, k, v, library=library)),
        ("vc_smooth_v", lambda: vc_attention(q, k, v, smooth_v=True, library=library)),
    ]
    indices = torch.linspace(0, length - 1, min(length, 128), device="cuda").long()
    with sdpa_kernel(SDPBackend.MATH):
        reference = F.scaled_dot_product_attention(
            q.index_select(2, indices).float(), k.float(), v.float()
        )
    outputs = {name: call() for name, call in calls}
    accuracy = {
        name: errors(out, reference, indices)
        for (name, _), out in zip(calls, outputs.values())
    }
    for turn in range(10):
        for _, call in rotated(calls, turn):
            call()
    torch.cuda.synchronize()
    times = {name: [] for name, _ in calls}
    for turn in range(5):
        for name, call in rotated(calls, turn):
            times[name].append(elapsed_ms(call, 8))
    return {
        "shape": shape,
        "device": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "sage_revision": _PINNED,
        "r094_sha256": _VC_R094_SHA256,
        "dtype": "bf16",
        "seed": _SEED,
        "timing": "default-stream eager CUDA events, preparation included, 10 warmups and 5 rounds of 8 calls",
        "error_vs_fp32_sdpa": accuracy,
        "rounds_ms": times,
        "median_ms": {name: median(values) for name, values in times.items()},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("upstream", type=Path)
    parser.add_argument("library", type=Path)
    parser.add_argument("--shape", type=parse_shape, default=(7, 73397))
    args = parser.parse_args()
    root, library = (
        args.upstream.resolve(strict=True),
        args.library.resolve(strict=True),
    )
    revision = (
        __import__("subprocess")
        .check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True)
        .strip()
    )
    if revision != _PINNED or sha256(library) != _VC_R094_SHA256:
        raise RuntimeError("Expected pinned Sage v2.2.0 and frozen R-094 artifacts")
    if torch.cuda.get_device_capability() != (8, 9):
        raise RuntimeError("Requires SM89")
    torch.set_float32_matmul_precision("highest")
    with torch.inference_mode():
        print(json.dumps(run(*args.shape, root, library), indent=2))


if __name__ == "__main__":
    main()
