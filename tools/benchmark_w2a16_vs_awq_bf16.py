"""Direct speed comparison: Native CUDA SM89 W2A16 vs AWQ W4A16 vs Triton INT2 vs BF16 cuBLAS.

Measures all MiniCPM5-2B projection shapes on RTX 4070 Ti SUPER in both Eager and
Steady-State CUDA Graph decode modes.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from xqt.kernels.ops._impl.cuda.awq_w4a16_sm89 import (
    awq_w4a16_decode,
    bind_awq_w4a16_decode,
    native_awq_w4a16_available,
    pack_awq_w4a16_interleaved,
)
from xqt.kernels.ops._impl.cuda.w2a16_gemv_sm89 import (
    bind_w2a16_decode,
    native_w2a16_available,
    pack_w2a16_interleaved,
    w2a16_decode,
)
from xqt.kernels.ops._impl.triton.gemm import gemm_int2_dequant_triton

_WARMUP = 50
_REPEAT = 500

SHAPES = [
    ("k_proj/v_proj", 256, 2048),
    ("q_proj/o_proj", 2048, 2048),
    ("fused_qkv", 2560, 2048),
    ("gate_proj/up_proj", 5632, 2048),
    ("fused_gate_up", 11264, 2048),
    ("down_proj", 2048, 5632),
]


def sync() -> None:
    torch.cuda.synchronize()


def bench_fn(fn, warmup=_WARMUP, repeat=_REPEAT) -> float:
    for _ in range(warmup):
        fn()
    sync()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(repeat):
        fn()
    end.record()
    sync()
    return float(start.elapsed_time(end) * 1000.0 / repeat)


def run_benchmark():
    device = torch.device("cuda:0")
    print(f"Device: {torch.cuda.get_device_name(0)}")
    print(f"Native AWQ available: {native_awq_w4a16_available()}")
    print(f"Native W2A16 available: {native_w2a16_available()}")

    results = []

    print("\n" + "=" * 120)
    print("--- 1. STEADY-STATE CUDA GRAPH DECODE (Real Pipeline Match: CudaGraphDecodeSession) ---")
    print(
        f"{'Shape Name':<20} | {'M,N,K':<18} | {'BF16 Graph':<12} | {'AWQ Graph':<12} | "
        f"{'W2 Graph':<12} | {'vs BF16':<9} | {'vs AWQ':<9}"
    )
    print("=" * 120)

    for name, N, K in SHAPES:
        M = 1
        group_size = 64
        num_groups = K // group_size

        # Activations
        x_bf16 = torch.randn(M, K, dtype=torch.bfloat16, device=device)
        w_bf16 = torch.randn(N, K, dtype=torch.bfloat16, device=device)

        # 1. BF16 cuBLAS graph
        out_bf16 = torch.empty(M, N, dtype=torch.bfloat16, device=device)
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(3):
                F.linear(x_bf16, w_bf16, out=out_bf16)
        torch.cuda.current_stream().wait_stream(s)
        g_bf16 = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_bf16, stream=s):
            F.linear(x_bf16, w_bf16, out=out_bf16)
        lat_bf16_graph = bench_fn(g_bf16.replay)

        # 2. AWQ W4A16 graph
        awq_raw = torch.randint(0, 16, (N, K), dtype=torch.uint8, device=device)
        awq_can = (awq_raw[:, 0::2] | (awq_raw[:, 1::2] << 4)).contiguous()
        awq_packed = pack_awq_w4a16_interleaved(awq_can)
        awq_scales = torch.randn(num_groups, N, dtype=torch.bfloat16, device=device)
        awq_zeros = torch.randn(num_groups, N, dtype=torch.bfloat16, device=device)
        awq_out = torch.empty(M, N, dtype=torch.bfloat16, device=device)
        with torch.cuda.stream(s):
            for _ in range(3):
                awq_w4a16_decode(
                    x_bf16, awq_packed, awq_scales, awq_zeros, output=awq_out
                )
        torch.cuda.current_stream().wait_stream(s)
        g_awq = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_awq, stream=s):
            awq_w4a16_decode(
                x_bf16, awq_packed, awq_scales, awq_zeros, output=awq_out
            )
        lat_awq_graph = bench_fn(g_awq.replay)

        # 3. Native W2A16 graph
        w2_raw = torch.randint(0, 4, (N, K), dtype=torch.uint8, device=device)
        c = w2_raw.reshape(N, K // 4, 4)
        w2_can = (
            c[:, :, 0]
            | (c[:, :, 1] << 2)
            | (c[:, :, 2] << 4)
            | (c[:, :, 3] << 6)
        ).contiguous()
        w2_packed = pack_w2a16_interleaved(w2_can)
        w2_scales = torch.randn(num_groups, N, dtype=torch.bfloat16, device=device)
        w2_out = torch.empty(M, N, dtype=torch.bfloat16, device=device)
        with torch.cuda.stream(s):
            for _ in range(3):
                w2a16_decode(x_bf16, w2_packed, w2_scales, None, output=w2_out)
        torch.cuda.current_stream().wait_stream(s)
        g_w2 = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_w2, stream=s):
            w2a16_decode(x_bf16, w2_packed, w2_scales, None, output=w2_out)
        lat_w2_graph = bench_fn(g_w2.replay)

        # 4. Eager measurements
        lat_bf16_eager = bench_fn(lambda: F.linear(x_bf16, w_bf16, out=out_bf16))
        lat_awq_eager = bench_fn(
            lambda: awq_w4a16_decode(
                x_bf16, awq_packed, awq_scales, awq_zeros, output=awq_out
            )
        )
        lat_w2_eager = bench_fn(
            lambda: w2a16_decode(x_bf16, w2_packed, w2_scales, None, output=w2_out)
        )

        # Triton INT2 baseline
        w2_scales_triton = w2_scales.transpose(0, 1).contiguous()
        lat_triton_w2 = bench_fn(
            lambda: gemm_int2_dequant_triton(
                x_bf16, w2_can, w2_scales_triton, None, None, group_size=group_size
            )
        )

        speedup_vs_bf16 = lat_bf16_graph / lat_w2_graph
        speedup_vs_awq = lat_awq_graph / lat_w2_graph

        print(
            f"{name:<20} | {f'{M}x{N}x{K}':<18} | {lat_bf16_graph:8.2f} us  | {lat_awq_graph:8.2f} us  | "
            f"{lat_w2_graph:8.2f} us  | {speedup_vs_bf16:7.2f}x | {speedup_vs_awq:7.2f}x"
        )

        results.append(
            {
                "name": name,
                "shape": [M, N, K],
                "cuda_graph": {
                    "lat_bf16_us": lat_bf16_graph,
                    "lat_awq_w4a16_us": lat_awq_graph,
                    "lat_native_w2a16_us": lat_w2_graph,
                    "speedup_vs_bf16": speedup_vs_bf16,
                    "speedup_vs_awq": speedup_vs_awq,
                },
                "eager": {
                    "lat_bf16_us": lat_bf16_eager,
                    "lat_awq_w4a16_us": lat_awq_eager,
                    "lat_triton_w2_us": lat_triton_w2,
                    "lat_native_w2a16_us": lat_w2_eager,
                    "speedup_vs_bf16": lat_bf16_eager / lat_w2_eager,
                    "speedup_vs_awq": lat_awq_eager / lat_w2_eager,
                },
            }
        )

    print("=" * 120)

    out_path = Path(
        "artifacts/xqt/inference/minicpm5-2b/w2a16_cuda_vs_awq_bf16_benchmark.json"
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(
            {
                "device": torch.cuda.get_device_name(0),
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                "results": results,
            },
            f,
            indent=2,
        )
    print(f"\nResults saved to {out_path}")


if __name__ == "__main__":
    run_benchmark()
