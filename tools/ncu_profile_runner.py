"""Isolated kernel runner for NCU profiling of BF16, AWQ W4A16, and Native W2A16."""

from __future__ import annotations

import argparse
import torch
import torch.nn.functional as F

from xqt.kernels.ops._impl.cuda.awq_w4a16_sm89 import (
    awq_w4a16_decode,
    pack_awq_w4a16_interleaved,
)
from xqt.kernels.ops._impl.cuda.w2a16_gemv_sm89 import (
    pack_w2a16_interleaved,
    w2a16_decode,
)

SHAPES = {
    "q_proj": (2048, 2048),
    "fused_qkv": (2560, 2048),
    "down_proj": (2048, 5632),
    "fused_gate_up": (11264, 2048),
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--impl", choices=["bf16", "awq", "w2a16"], required=True
    )
    parser.add_argument(
        "--shape", choices=list(SHAPES.keys()), default="q_proj"
    )
    args = parser.parse_args()

    device = torch.device("cuda:0")
    N, K = SHAPES[args.shape]
    M = 1
    group_size = 64
    num_groups = K // group_size

    # Prepare inputs
    x = torch.randn(M, K, dtype=torch.bfloat16, device=device)
    out = torch.empty(M, N, dtype=torch.bfloat16, device=device)

    if args.impl == "bf16":
        w = torch.randn(N, K, dtype=torch.bfloat16, device=device)
        # Warmup
        for _ in range(20):
            F.linear(x, w, out=out)
        torch.cuda.synchronize()

        # Profiling target (run 1 iteration for NCU)
        torch.cuda.cudart().cudaProfilerStart()
        F.linear(x, w, out=out)
        torch.cuda.synchronize()
        torch.cuda.cudart().cudaProfilerStop()

    elif args.impl == "awq":
        raw = torch.randint(0, 16, (N, K), dtype=torch.uint8, device=device)
        can = (raw[:, 0::2] | (raw[:, 1::2] << 4)).contiguous()
        packed = pack_awq_w4a16_interleaved(can)
        scales = torch.randn(
            num_groups, N, dtype=torch.bfloat16, device=device
        )
        zeros = torch.randn(num_groups, N, dtype=torch.bfloat16, device=device)

        for _ in range(20):
            awq_w4a16_decode(x, packed, scales, zeros, output=out)
        torch.cuda.synchronize()

        torch.cuda.cudart().cudaProfilerStart()
        awq_w4a16_decode(x, packed, scales, zeros, output=out)
        torch.cuda.synchronize()
        torch.cuda.cudart().cudaProfilerStop()

    elif args.impl == "w2a16":
        raw = torch.randint(0, 4, (N, K), dtype=torch.uint8, device=device)
        c = raw.reshape(N, K // 4, 4)
        can = (
            c[:, :, 0]
            | (c[:, :, 1] << 2)
            | (c[:, :, 2] << 4)
            | (c[:, :, 3] << 6)
        ).contiguous()
        packed = pack_w2a16_interleaved(can)
        scales = torch.randn(
            num_groups, N, dtype=torch.bfloat16, device=device
        )

        for _ in range(20):
            w2a16_decode(x, packed, scales, None, output=out)
        torch.cuda.synchronize()

        torch.cuda.cudart().cudaProfilerStart()
        w2a16_decode(x, packed, scales, None, output=out)
        torch.cuda.synchronize()
        torch.cuda.cudart().cudaProfilerStop()


if __name__ == "__main__":
    main()
