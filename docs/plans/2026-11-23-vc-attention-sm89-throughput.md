# SM89 Open-VC Throughput Follow-up Implementation Plan

**Goal:** Test whether SM89 can reach 2× over its own BF16 Flash SDPA while preserving an explicit numerical contract.

**Architecture:** Keep R-091 as the shipped baseline. Evaluate exact per-tile denominator via FP8 MMA against all-ones V, vectorized V pair loads, and separately a coarser V scale that permits PV to accumulate directly. Do not silently replace the quantization contract. Test wider physical KV buffers only if the promising candidates justify their resource costs.

**Tech Stack:** CUDA 13.1, CUDA Graphs, TVM FFI, SM89, Nsight Compute, PyTorch.

---

1. Confirm the upstream shape, dtype, hardware, and kernel/call distinction from Open-VC performance documentation. Preserve R-091 artifacts untouched.
2. Prototype one change per candidate against `xqt/kernels/jit/csrc/attention/vc_attention_sm89_kernel.cu`; build under `build/xqt-vc-attention/`. Exact candidates must match R-091; coarser V candidates must separately report error and satisfy the FP32 reference bound, including outliers.
3. Compare complete CUDA Graph calls on the same BF16 inputs and sweep sequence lengths and head counts. Require repeated long-shape gains before integrating. Use the existing specialized tests and Compute Sanitizer for production paths.
4. Update the operator optimization records with counters, measured gains or regressions, dispatch, accuracy caveats, and reproducible artifact paths.
