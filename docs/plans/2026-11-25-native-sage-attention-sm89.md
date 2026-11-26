# Native SM89 SageAttention Implementation Plan

**Goal:** Bring XQT-owned SM89 Sage-style attention within 110% of upstream full-call latency on the primary D128 shapes.

**Architecture:** Native INT8 Q/K and channelwise E4M3 V preparation feed a CuTe SM89 MMA kernel with FP32 online softmax state through XQT TVM FFI. Expose the implementation as an opt-in operator.

1. Add `tests/kernels/test_sage_attention_sm89.py`. Exercise FP16/BF16, D64/D128, GQA, causal masks, odd lengths, K smoothing, and current stream execution against FP32 SDPA.
2. Implement independent CUDA and lazy Python entry points under `xqt/kernels/jit/csrc/attention/` and `xqt/kernels/ops/_impl/cuda/`. Reuse XQT TVM FFI and CUTLASS discovery.
3. Time pinned Sage v2.2.0 and XQT on identical data in rotating order. Compare 128 sampled query rows per head against FP32 SDPA with all K/V. Cover H8×2049, 8192/8193, 32768/32769 and H7×73397. Record results in `docs/md/explanation/operator-optimization-records.md`.
