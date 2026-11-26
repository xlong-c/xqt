# SM89 VC Attention Profiling and Optimization Plan

**Goal:** Find the hottest instruction and synchronization sites on RTX 4070 Ti SUPER and verify faster candidates under the same precision contract.

**Architecture:** Keep the operator ABI and 32-token quantization unchanged. On the full noncausal path, separately test a register-only probability transpose, independent QK MMA chains, and warp-cooperative K fragment loads. Use R-090 for bitwise comparison and measure the changes in a single paired CUDA Graph run. Profile the winner again to check the proposed mechanism.

**Tech stack:** CUDA 13.1, SM89 FP8 `mma.sync`, TVM FFI, Nsight Compute, PyTorch.

1. Profile the R-090 library at `[1,8,8192,128]` using PC sampling and Tensor Core counters. Measure native FP8 MMA throughput and dependent instruction cadence in a separate CUDA microbenchmark.
2. Build each candidate from the same source snapshot. Sweep lengths with `tools/benchmark_vc_attention_sm89.py`; require exact R-090 output on the sweep and the existing numerical suite to pass.
3. Keep only repeatable improvements. Re-profile the final path, run Compute Sanitizer, record measured outcomes and limitations in the operator optimization records, and publish the SM89 library and A/B report.
