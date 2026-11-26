# SM89 two-slot attention scheduling implementation plan

> Use the `executing-plans` workflow for implementation checkpoints.

**Goal** Improve the long SM89 VC Attention path with both 32-token KV stages and the existing floating-point accumulation order.

**Architecture** In the masked-tail specialization, pull the next-stage wait and CTA barrier forward to the point where all current-stage V operands have been loaded. Keep the last PV results live, seed one or more independent QK chains for the next tile, then finish the delayed output updates. Compare this schedule with steady-state prefetch and fixed-stage two-iteration unrolling.

**Tech stack** CUDA SM89, cp.async, FP8 MMA, TVM FFI, PyTorch CUDA Graph and Compute Sanitizer.

### Prototype and screen

- Generate isolated CUDA sources in `build/xqt-vc-attention/` from `xqt/kernels/jit/csrc/attention/vc_attention_sm89_kernel.cu`.
- Confirm that all CTA threads reach the stage handoff even when query warps are inactive. The next tile is staged before the handoff. Stage reuse happens only after all current-stage PV reads have completed.
- Compare schedules with one, two and four seeded fragments, and a handoff-only control. Use shared `tools/benchmark_vc_attention_sm89.py` graph helpers and include shape pairs H8×8193 and H7/H14×73397. Check exact output before interpreting timing.
- Inspect SASS to check placement of the tile barrier, seed QK and pending PV epilogue. Record register count, shared memory and spills. Select by reproducible full-call latency.

### Integrate and verify

- Integrate the selected schedule in `xqt/kernels/jit/csrc/attention/vc_attention_sm89_kernel.cu`, limited to verified shapes. Build through `build_vc_attention_library` and confirm native SM89 ELF.
- Cover BF16 and FP16, partial Q, a masked KV tail, varied tile magnitudes, and CUDA Graph replay with `tests/kernels/test_vc_attention_sm89.py` and exact A/B. Run memcheck, racecheck and the existing attention regression suite.
- Re-run complete-call A/B against R-093 and BF16 Flash SDPA. Record correctness, dispatch, rejected variants and profiling evidence in `docs/md/explanation/operator-optimization-records.md`.
