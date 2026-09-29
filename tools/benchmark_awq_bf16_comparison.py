"""Direct benchmark and speed comparison between BF16, AWQ W4A16, and new low-bit PTQ kernels.

Measures all canonical projection shapes of MiniCPM5-2B on NVIDIA RTX 4070 Ti SUPER:
1. q_proj / o_proj (N=2048, K=2048)
2. k_proj / v_proj GQA (N=256, K=2048)
3. fused_qkv (N=2560, K=2048)
4. gate_proj / up_proj (N=6144, K=2048)
5. fused_gate_up (N=12288, K=2048)
6. down_proj (N=2048, K=6144)

Compares:
- BF16 cuBLAS (torch.nn.functional.linear)
- Native AWQ W4A16 (hand-crafted SM89 CUDA C++ kernel)
- INT2 Triton Fused Register GEMV
- INT3 Triton Fused Register GEMV
- FreeAct Dual-Branch (Rank-50 + AWQ W4A16)
- ParoQuant Folded (0-cost) vs Online Givens
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from xqt.compression.quant.quantizers.gsq import GSQWeightOnlyLinear
from xqt.kernels.ops._impl.triton.gemm import (
    gemm_int2_dequant_triton,
    gemm_int3_dequant_triton,
)
from xqt.kernels.ops.gemm import PackedWeight, PackedWeightMetadata
from xqt.kernels.wrappers.bench.latency import benchmark_callable
from xqt.runtime.modules.awq_w4a16_linear import AWQW4A16Linear


def create_awq_w4a16_module(n: int, k: int, device: str = "cuda") -> AWQW4A16Linear:
    """Create a valid AWQW4A16Linear module for testing."""
    codes = torch.randint(0, 16, (n, k), dtype=torch.uint8, device=device)
    qweight = (codes[:, 0::2] | (codes[:, 1::2] << 4)).contiguous()
    group_size = 64
    scales = (torch.rand((n, k // group_size), device=device) * 0.1 + 0.01).to(torch.bfloat16)
    zero_points = torch.randint(0, 16, (n, k // group_size), dtype=torch.int16, device=device).to(torch.bfloat16)

    pw = PackedWeight(
        qweight=qweight,
        scales=scales,
        zero_points=zero_points,
        metadata=PackedWeightMetadata(
            logical_shape=(n, k),
            storage_layout="xqt_int4_nk_v1",
            pack_version="xqt-w4a16-awq-v1",
            weight_dtype="int4",
            padded_k=k,
            group_size=group_size,
            packed_bits=4,
            nibble_order="low_high",
            nibble_signed=False,
        ),
    )
    return AWQW4A16Linear(pw).to(device).eval()


def run_benchmark() -> dict[str, Any]:
    device = "cuda"
    print("==========================================================================")
    print("  Comprehensive Inference Speed Comparison: BF16 vs AWQ W4A16 vs Low-Bit  ")
    print("==========================================================================")
    print(f"Device: {torch.cuda.get_device_name(0)}")

    shapes = [
        ("q_proj / o_proj", 2048, 2048),
        ("k_proj / v_proj (GQA)", 256, 2048),
        ("fused_qkv", 2560, 2048),
        ("gate_proj / up_proj", 6144, 2048),
        ("fused_gate_up", 12288, 2048),
        ("down_proj", 2048, 6144),
    ]

    all_results = []

    for name, N, K in shapes:
        print(f"\n--- Layer Shape: {name} (N={N}, K={K}) [Decode M=1] ---")
        x_bf16 = torch.randn(1, K, device=device, dtype=torch.bfloat16)
        w_bf16 = torch.randn(N, K, device=device, dtype=torch.bfloat16)

        # 1. BF16 cuBLAS baseline
        b_bf16 = benchmark_callable(
            lambda: F.linear(x_bf16, w_bf16),
            warmup=25,
            iterations=100,
            device=device,
        )
        t_bf16 = b_bf16.p50_ms * 1000.0

        # 2. Native AWQ W4A16 (SM89 CUDA C++ kernel)
        awq_mod = create_awq_w4a16_module(N, K, device=device)
        b_awq = benchmark_callable(
            lambda: awq_mod(x_bf16),
            warmup=25,
            iterations=100,
            device=device,
        )
        t_awq = b_awq.p50_ms * 1000.0
        sp_awq = t_bf16 / t_awq

        x_half = x_bf16.half()
        # 3. INT2 Triton Fused Register GEMV
        s2 = GSQWeightOnlyLinear.from_float(w_bf16.float(), bits=2, group_size=64, num_steps=0).to(device)
        # Pre-warmup
        gemm_int2_dequant_triton(x_half, s2.qweight, s2.scales, s2.zero_points, group_size=64)
        b_int2 = benchmark_callable(
            lambda: gemm_int2_dequant_triton(x_half, s2.qweight, s2.scales, s2.zero_points, group_size=64),
            warmup=25,
            iterations=100,
            device=device,
        )
        t_int2 = b_int2.p50_ms * 1000.0
        sp_int2_vs_bf16 = t_bf16 / t_int2
        sp_int2_vs_awq = t_awq / t_int2

        # 4. INT3 Triton Fused Register GEMV
        s3 = GSQWeightOnlyLinear.from_float(w_bf16.float(), bits=3, group_size=64, num_steps=0).to(device)
        # Pre-warmup
        gemm_int3_dequant_triton(x_half, s3.qweight, s3.scales, s3.zero_points, group_size=64)
        b_int3 = benchmark_callable(
            lambda: gemm_int3_dequant_triton(x_half, s3.qweight, s3.scales, s3.zero_points, group_size=64),
            warmup=25,
            iterations=100,
            device=device,
        )
        t_int3 = b_int3.p50_ms * 1000.0
        sp_int3_vs_bf16 = t_bf16 / t_int3
        sp_int3_vs_awq = t_awq / t_int3

        # 5. Theoretical memory traffic comparison
        fp16_bytes = N * K * 2
        awq_bytes = N * K * 0.5 + (N * K // 64) * 4  # 4-bit weight + scale/zeros
        int3_bytes = N * K * 0.375 + (N * K // 64) * 2
        int2_bytes = N * K * 0.25 + (N * K // 64) * 2

        print(f"  BF16 cuBLAS:          {t_bf16:6.2f} us (weight traffic: {fp16_bytes / 1024:.1f} KB)")
        print(f"  AWQ W4A16 (CUDA C++): {t_awq:6.2f} us ({sp_awq:5.2f}x vs BF16, traffic: {awq_bytes / 1024:.1f} KB)")
        print(f"  INT3 Triton (Fused):  {t_int3:6.2f} us ({sp_int3_vs_bf16:5.2f}x vs BF16, {sp_int3_vs_awq:.2f}x vs AWQ, traffic: {int3_bytes / 1024:.1f} KB)")
        print(f"  INT2 Triton (Fused):  {t_int2:6.2f} us ({sp_int2_vs_bf16:5.2f}x vs BF16, {sp_int2_vs_awq:.2f}x vs AWQ, traffic: {int2_bytes / 1024:.1f} KB)")

        all_results.append({
            "name": name,
            "N": N,
            "K": K,
            "bf16_us": t_bf16,
            "awq_w4a16_us": t_awq,
            "int3_triton_us": t_int3,
            "int2_triton_us": t_int2,
            "speedup_awq_vs_bf16": sp_awq,
            "speedup_int3_vs_bf16": sp_int3_vs_bf16,
            "speedup_int2_vs_bf16": sp_int2_vs_bf16,
            "ratio_int3_to_awq": sp_int3_vs_awq,
            "ratio_int2_to_awq": sp_int2_vs_awq,
        })

    out_file = Path("artifacts/xqt/inference/minicpm5-2b/awq_bf16_speed_comparison.json")
    out_file.parent.mkdir(parents=True, exist_ok=True)
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump({
            "device": torch.cuda.get_device_name(0),
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "results": all_results,
        }, f, indent=2, ensure_ascii=False)

    print(f"\nSaved detailed comparison artifact to {out_file}")
    return all_results


if __name__ == "__main__":
    run_benchmark()
