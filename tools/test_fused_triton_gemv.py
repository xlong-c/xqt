"""Test on-the-fly register-fused Triton INT2 GEMV for decode (M=1).

Eliminates the two-stage DRAM round-trip by unpacking directly in registers
and accumulating into the output vector in a single kernel launch.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from xqt.compression.quant.quantizers.gsq import GSQWeightOnlyLinear
from xqt.kernels.wrappers.bench.latency import benchmark_callable


@triton.jit
def _gemv_int2_fused_kernel(
    x_ptr,
    w_packed_ptr,
    scales_ptr,
    out_ptr,
    N: tl.constexpr,
    K: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Fused on-the-fly INT2 GEMV for M=1 decode."""
    pid_n = tl.program_id(0)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offs_n < N

    acc = tl.zeros([BLOCK_N], dtype=tl.float32)

    PACK_FACTOR: tl.constexpr = 4
    BLOCK_K_PACKED: tl.constexpr = BLOCK_K // PACK_FACTOR
    K_PACKED: tl.constexpr = K // PACK_FACTOR
    NUM_GROUPS: tl.constexpr = K // GROUP_SIZE

    for k_start in range(0, K, BLOCK_K):
        k_packed_start = k_start // PACK_FACTOR
        offs_kp = k_packed_start + tl.arange(0, BLOCK_K_PACKED)

        # Load x in 4 interleaved streams
        offs_k_base = k_start + tl.arange(0, BLOCK_K_PACKED) * 4
        x0 = tl.load(x_ptr + offs_k_base + 0).to(tl.float32)
        x1 = tl.load(x_ptr + offs_k_base + 1).to(tl.float32)
        x2 = tl.load(x_ptr + offs_k_base + 2).to(tl.float32)
        x3 = tl.load(x_ptr + offs_k_base + 3).to(tl.float32)

        # Load packed weights [BLOCK_N, BLOCK_K_PACKED]
        w_ptrs = w_packed_ptr + offs_n[:, None] * K_PACKED + offs_kp[None, :]
        packed_bytes = tl.load(w_ptrs, mask=mask_n[:, None], other=0)

        # Unpack in registers: signed int2 in [-2, 1]
        c0 = (packed_bytes & 0x03).to(tl.int32) - 2
        c1 = ((packed_bytes >> 2) & 0x03).to(tl.int32) - 2
        c2 = ((packed_bytes >> 4) & 0x03).to(tl.int32) - 2
        c3 = ((packed_bytes >> 6) & 0x03).to(tl.int32) - 2

        # Dot product with corresponding x slices
        dot = (
            tl.sum(c0.to(tl.float32) * x0[None, :], axis=1)
            + tl.sum(c1.to(tl.float32) * x1[None, :], axis=1)
            + tl.sum(c2.to(tl.float32) * x2[None, :], axis=1)
            + tl.sum(c3.to(tl.float32) * x3[None, :], axis=1)
        )

        # Load group scale (assuming BLOCK_K <= GROUP_SIZE, or single scale per group)
        group_id = k_start // GROUP_SIZE
        scale = tl.load(scales_ptr + offs_n * NUM_GROUPS + group_id, mask=mask_n, other=1.0).to(tl.float32)

        acc += dot * scale

    tl.store(out_ptr + offs_n, acc.to(tl.float16), mask=mask_n)


def run_gemv_int2_fused(
    x: torch.Tensor,
    w_packed: torch.Tensor,
    scales: torch.Tensor,
    group_size: int = 64,
) -> torch.Tensor:
    N, K_packed = w_packed.shape
    K = K_packed * 4
    x_flat = x.reshape(-1).contiguous()
    out = torch.empty(N, device=x.device, dtype=torch.float16)

    BLOCK_N = 32
    BLOCK_K = 64
    grid = (triton.cdiv(N, BLOCK_N),)

    _gemv_int2_fused_kernel[grid](
        x_flat,
        w_packed,
        scales.squeeze(-1) if scales.ndim == 3 else scales,
        out,
        N=N,
        K=K,
        GROUP_SIZE=group_size,
        BLOCK_N=BLOCK_N,
        BLOCK_K=BLOCK_K,
        num_warps=2,
    )
    return out.reshape(1, N)


@triton.jit
def _gemv_int3_fused_kernel(
    x_ptr,
    w_packed_ptr,
    scales_ptr,
    out_ptr,
    N: tl.constexpr,
    K: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Fused on-the-fly INT3 GEMV for M=1 decode."""
    pid_n = tl.program_id(0)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offs_n < N

    acc = tl.zeros([BLOCK_N], dtype=tl.float32)

    # 8 items per 3 bytes
    NUM_GROUPS: tl.constexpr = K // GROUP_SIZE

    # BLOCK_K should be multiple of 8
    BLOCK_K_GROUPS: tl.constexpr = BLOCK_K // 8
    ROW_BYTES: tl.constexpr = (K // 8) * 3

    for k_start in range(0, K, BLOCK_K):
        # Load 8 interleaved elements of x
        offs_k_base = k_start + tl.arange(0, BLOCK_K_GROUPS) * 8
        x0 = tl.load(x_ptr + offs_k_base + 0).to(tl.float32)
        x1 = tl.load(x_ptr + offs_k_base + 1).to(tl.float32)
        x2 = tl.load(x_ptr + offs_k_base + 2).to(tl.float32)
        x3 = tl.load(x_ptr + offs_k_base + 3).to(tl.float32)
        x4 = tl.load(x_ptr + offs_k_base + 4).to(tl.float32)
        x5 = tl.load(x_ptr + offs_k_base + 5).to(tl.float32)
        x6 = tl.load(x_ptr + offs_k_base + 6).to(tl.float32)
        x7 = tl.load(x_ptr + offs_k_base + 7).to(tl.float32)

        # Load 3 packed bytes per 8 items
        byte_base = (k_start // 8) * 3 + tl.arange(0, BLOCK_K_GROUPS) * 3
        b0_ptrs = w_packed_ptr + offs_n[:, None] * ROW_BYTES + byte_base[None, :] + 0
        b1_ptrs = w_packed_ptr + offs_n[:, None] * ROW_BYTES + byte_base[None, :] + 1
        b2_ptrs = w_packed_ptr + offs_n[:, None] * ROW_BYTES + byte_base[None, :] + 2

        b0 = tl.load(b0_ptrs, mask=mask_n[:, None], other=0).to(tl.int32)
        b1 = tl.load(b1_ptrs, mask=mask_n[:, None], other=0).to(tl.int32)
        b2 = tl.load(b2_ptrs, mask=mask_n[:, None], other=0).to(tl.int32)

        # Unpack 8 int3 codes: signed in [-4, 3]
        c0 = (b0 & 0x07) - 4
        c1 = ((b0 >> 3) & 0x07) - 4
        c2 = (((b0 >> 6) & 0x03) | ((b1 & 0x01) << 2)) - 4
        c3 = ((b1 >> 1) & 0x07) - 4
        c4 = ((b1 >> 4) & 0x07) - 4
        c5 = (((b1 >> 7) & 0x01) | ((b2 & 0x03) << 1)) - 4
        c6 = ((b2 >> 2) & 0x07) - 4
        c7 = ((b2 >> 5) & 0x07) - 4

        dot = (
            tl.sum(c0.to(tl.float32) * x0[None, :], axis=1)
            + tl.sum(c1.to(tl.float32) * x1[None, :], axis=1)
            + tl.sum(c2.to(tl.float32) * x2[None, :], axis=1)
            + tl.sum(c3.to(tl.float32) * x3[None, :], axis=1)
            + tl.sum(c4.to(tl.float32) * x4[None, :], axis=1)
            + tl.sum(c5.to(tl.float32) * x5[None, :], axis=1)
            + tl.sum(c6.to(tl.float32) * x6[None, :], axis=1)
            + tl.sum(c7.to(tl.float32) * x7[None, :], axis=1)
        )

        group_id = k_start // GROUP_SIZE
        scale = tl.load(scales_ptr + offs_n * NUM_GROUPS + group_id, mask=mask_n, other=1.0).to(tl.float32)
        acc += dot * scale

    tl.store(out_ptr + offs_n, acc.to(tl.float16), mask=mask_n)


def run_gemv_int3_fused(
    x: torch.Tensor,
    w_packed: torch.Tensor,
    scales: torch.Tensor,
    group_size: int = 64,
) -> torch.Tensor:
    N = w_packed.shape[0]
    K = (w_packed.shape[1] // 3) * 8
    x_flat = x.reshape(-1).contiguous()
    out = torch.empty(N, device=x.device, dtype=torch.float16)

    BLOCK_N = 32
    BLOCK_K = 64
    grid = (triton.cdiv(N, BLOCK_N),)

    _gemv_int3_fused_kernel[grid](
        x_flat,
        w_packed,
        scales.squeeze(-1) if scales.ndim == 3 else scales,
        out,
        N=N,
        K=K,
        GROUP_SIZE=group_size,
        BLOCK_N=BLOCK_N,
        BLOCK_K=BLOCK_K,
        num_warps=2,
    )
    return out.reshape(1, N)


def test_and_bench() -> None:
    device = "cuda"
    for N, K, name in [(2048, 2048, "Attention (2048, 2048)"), (6144, 2048, "Gate/Up (6144, 2048)")]:
        print(f"\n=== Shape: {name} ===")
        x = torch.randn(1, K, device=device, dtype=torch.float16)
        w = torch.randn(N, K, device=device, dtype=torch.float16)

        # Baseline FP16 cuBLAS
        b_fp16 = benchmark_callable(lambda: torch.nn.functional.linear(x, w), warmup=20, iterations=100, device=device)
        print(f"  FP16 cuBLAS:          {b_fp16.p50_ms * 1e3:6.1f} us")

        # INT2
        s2 = GSQWeightOnlyLinear.from_float(w, bits=2, group_size=64, num_steps=0).to(device)
        from xqt.kernels.ops._impl.triton.gemm import gemm_int2_dequant_triton, gemm_int3_dequant_triton
        b_unfused2 = benchmark_callable(lambda: gemm_int2_dequant_triton(x, s2.qweight, s2.scales, s2.zero_points, group_size=64), warmup=20, iterations=100, device=device)
        b_fused2 = benchmark_callable(lambda: run_gemv_int2_fused(x, s2.qweight, s2.scales, group_size=64), warmup=20, iterations=100, device=device)
        print(f"  INT2 Two-stage (old): {b_unfused2.p50_ms * 1e3:6.1f} us (SLOWER: {b_fp16.p50_ms / b_unfused2.p50_ms:.2f}x)")
        print(f"  INT2 Fused GEMV (new):{b_fused2.p50_ms * 1e3:6.1f} us (SPEEDUP: {b_fp16.p50_ms / b_fused2.p50_ms:.2f}x vs FP16, {b_unfused2.p50_ms / b_fused2.p50_ms:.2f}x vs old)")

        # INT3
        s3 = GSQWeightOnlyLinear.from_float(w, bits=3, group_size=64, num_steps=0).to(device)
        b_unfused3 = benchmark_callable(lambda: gemm_int3_dequant_triton(x, s3.qweight, s3.scales, s3.zero_points, group_size=64), warmup=20, iterations=100, device=device)
        b_fused3 = benchmark_callable(lambda: run_gemv_int3_fused(x, s3.qweight, s3.scales, group_size=64), warmup=20, iterations=100, device=device)
        print(f"  INT3 Two-stage (old): {b_unfused3.p50_ms * 1e3:6.1f} us (SLOWER: {b_fp16.p50_ms / b_unfused3.p50_ms:.2f}x)")
        print(f"  INT3 Fused GEMV (new):{b_fused3.p50_ms * 1e3:6.1f} us (SPEEDUP: {b_fp16.p50_ms / b_fused3.p50_ms:.2f}x vs FP16, {b_unfused3.p50_ms / b_fused3.p50_ms:.2f}x vs old)")


if __name__ == "__main__":
    test_and_bench()
