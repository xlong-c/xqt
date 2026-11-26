"""Paired CUDA Graph timings for the complete Ada VC and PyTorch Flash SDPA calls."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import median

import torch
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from xqt.kernels.ops.attention import vc_attention

_WARMUP = 10
_REPLAYS = 30
_ROUNDS = 5


def capture(call):
    for _ in range(_WARMUP):
        call()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output = call()
    return graph, output


def replay_ms(graph, repetitions):
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(repetitions):
        graph.replay()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) / repetitions


def compare(length, library, baseline_library=None, *, heads=8):
    shape = (1, heads, length, 128)
    q, k, v = [torch.randn(shape, device="cuda", dtype=torch.bfloat16) for _ in range(3)]
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        flash_graph, _ = capture(lambda: F.scaled_dot_product_attention(q, k, v))
    vc_graph, output = capture(lambda: vc_attention(q, k, v, library=library))
    vc_graph.replay()
    with sdpa_kernel(SDPBackend.MATH):
        reference = F.scaled_dot_product_attention(q[:, :, :128].float(), k.float(), v.float())
    sample = output[:, :, :128].float()
    diff = sample - reference
    relative_l2 = (diff.norm() / reference.norm()).item()
    if not relative_l2 < 0.10:
        raise RuntimeError(f"VC Attention validation failed for length {length}: {relative_l2:.4f}")
    graphs = [("flash_sdpa", flash_graph), ("vc_attention", vc_graph)]
    comparison = {}
    if baseline_library is not None:
        baseline_graph, baseline_output = capture(
            lambda: vc_attention(q, k, v, library=baseline_library)
        )
        baseline_graph.replay()
        torch.testing.assert_close(output, baseline_output, rtol=0, atol=0)
        comparison["matches_baseline_exactly"] = True
        graphs.append(("baseline_vc", baseline_graph))
    timings = {name: [] for name, _ in graphs}
    repetitions = 8 if length >= 16384 else _REPLAYS
    for i in range(_ROUNDS):
        # Rotate all backends through the first measurement slot.
        start = i % len(graphs)
        for name, graph in graphs[start:] + graphs[:start]:
            timings[name].append(replay_ms(graph, repetitions))
    flash_ms = median(timings["flash_sdpa"])
    vc_ms = median(timings["vc_attention"])
    if baseline_library is not None:
        baseline_ms = median(timings["baseline_vc"])
        comparison.update(baseline_vc_ms=baseline_ms, baseline_over_vc_speedup=baseline_ms / vc_ms)
    return {
        **comparison,
        "shape": shape,
        "relative_l2_first_128_queries": relative_l2,
        "max_abs_first_128_queries": diff.abs().max().item(),
        "flash_sdpa_ms": flash_ms,
        "vc_attention_ms": vc_ms,
        "flash_over_vc_speedup": flash_ms / vc_ms,
        "replays_per_round": repetitions,
        "rounds_ms": timings,
    }


def parse_shape(text: str) -> tuple[int, int]:
    try:
        heads, length = map(int, text.lower().split("x"))
        if min(heads, length) > 0:
            return heads, length
    except ValueError:
        pass
    raise argparse.ArgumentTypeError("expected positive HEADSxLENGTH, such as 7x73397")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("library", type=Path)
    parser.add_argument("baseline", type=Path, nargs="?")
    parser.add_argument("--shape", type=parse_shape, action="append", metavar="HEADSxLENGTH")
    args = parser.parse_args()
    library = args.library.resolve(strict=True)
    baseline = args.baseline.resolve(strict=True) if args.baseline else None
    shapes = args.shape or [(8, s) for s in (512, 1024, 2048, 4096, 8192, 16384, 32768)]
    torch.manual_seed(1729)
    with torch.inference_mode():
        report = {
            "device": torch.cuda.get_device_name(),
            "compute_capability": torch.cuda.get_device_capability(),
            "torch": torch.__version__,
            "torch_cuda": torch.version.cuda,
            "dtype": "bfloat16",
            "input": "synthetic Gaussian, seed 1729",
            "timing": "paired CUDA event medians of CUDA Graph replay means; FP8 prep included",
            "warmup": _WARMUP,
            "rounds": _ROUNDS,
            "cases": [compare(length, library, baseline, heads=heads) for heads, length in shapes],
        }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
