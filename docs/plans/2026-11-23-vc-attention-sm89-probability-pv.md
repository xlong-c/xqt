# SM89 VC Attention probability-to-PV Implementation Plan

**Goal:** Reduce the probability-to-PV critical path without growing the two 32-token KV stages or changing the quantization, running-max logic, or TVM FFI ABI.

**Architecture:** Compare R-092 with a register-only E4M3 handoff and with identical-layout instruction scheduling. On the register-only path, write V in the inverse of the QK accumulator's pair order during existing V quantization; keep the denominator reduction in its original order. Validate the PV reduction order explicitly: MMA accumulation precision/order is hardware-defined, so mathematical equivalence alone is not sufficient.

**Tech Stack:** CUDA 13.1, RTX 4070 Ti SUPER (SM89), XQT TVM FFI, PyTorch, Nsight Compute and Compute Sanitizer.

---

1. Build separate candidate sources under `build/xqt-vc-attention/` with the same compiler flags and ABI as R-092. Compare (a) deferring denominator work until PV is ready, (b) direct register packing + V permutation, and (c) preserving V order with a bank-distributed shared bridge. Do not overwrite production during tuning.
2. Compare complete BF16 operator calls using rotating CUDA Graph rounds at 8K, 32K and 73,397 token; require output agreement with R-092 and unmodified resource/dispatch scope. If PV permutation changes rounding on adversarial scaled inputs, report the difference and do not ship it under the exactness contract.
3. Confirm the candidate mechanism with SASS and sampled NCU, not NCU elapsed times. Add tests covering BF16/FP16, a partial query CTA, a partial KV tile, GQA, and distinct token-dependent V values. Run same-round benchmark, pytest, memcheck and racecheck on the released library. Document rejected variants and ship only a measured winner.
