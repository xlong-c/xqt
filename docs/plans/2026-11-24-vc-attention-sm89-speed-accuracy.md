# VC Attention SM89 Speed and Accuracy Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Keep the ExpCast route distinct from Sage and pursue both lower complete-call latency and lower FP32 SDPA error than pinned official Sage on H7×73397.

**Architecture:** Estimate independent error sources with sampled FP32 arithmetic that emulates the current quantization and online ExpCast, then measure only justified variants as separate SM89 TVM FFI artifacts. Extend the same default-stream paired benchmark for a candidate; do not change default dispatch before a verified win.

**Tech Stack:** PyTorch, native CUDA SM89, TVM FFI, CUDA profiler, frozen R-094 and official Sage 2.2.0.

---

### Task 1: Attribute quantization error before editing CUDA

- Add `tools/diagnose_vc_attention_sm89_accuracy.py`: generate the same BF16 Q/K/V with seed 1729; dequantize full 32-token tiles before selecting the same 128 queries. Use FP32 dot products and FP32 reductions. Reshape per-query scores into KV tiles, use a cumulative max to compute ExpCast codes, then rescale coded probabilities to the final row max. Compare full emulation with the native R-094 sample. Report isolated QK, V, and P errors, exact exponent plus E4M3 as a control, INT8 QK + ExpCast as a diagnostic, and per-channel V + ExpCast both separately and in combination. This is an accuracy diagnostic, not a kernel timing.
- Smoke: `PYTHONPATH="$PWD" /root/miniconda/envs/xdl/bin/python tools/diagnose_vc_attention_sm89_accuracy.py build/xqt-vc-attention/xqt_vc_attention_sm89_r094.so --shape 2x257`. Demand close sampled implementation/emulation agreement and nonempty metrics. Repeat at `--shape 7x73397` and record raw results. Confirm the BF16 random input matches R-095 by checking R-094 error.

### Task 2: Build and benchmark a candidate

- If accuracy does not regress, explore a channelwise V scale carried outside the KV loop (compare with the same channelwise quantization with in-loop scale). This permits direct accumulation or grouping PV across multiple K tiles without a different V scale each time. Prioritize removing per-tile output epilogue and reducing K-loop boundaries before revisiting minor scheduling choices rejected in R-094. Keep ExpCast as the candidate probability encoding; exact-exp controls are not the proposed VC route.
- Build into `build/xqt-vc-attention/` with separate names, preserving the production file and ABI unless the candidate is verified. Add explicit named candidate(s) to `tools/benchmark_sageattention_sm89.py`, with absolute path and hash for each library, first testing aligned and masked-tail smoke. Compare same process with pinned Sage and R-094, first H7×73397, then H14×73397 and shorter aligned/nonaligned shapes. Repeat in a fresh process. Inspect ptxas register count, spills, and tensor issue/utilization to select further tile/schedule work; use profiler results for attribution only.

### Task 3: Regression and records

- Run `PYTHONPATH="$PWD" /root/miniconda/envs/xdl/bin/python -m pytest tests/kernels/test_vc_attention_sm89.py -q`, Ruff on changed tools, and `git diff --check`. Append evidence and rejected variants to `docs/md/explanation/operator-optimization-records.md`. Report the two measured ratios versus official Sage, no model-quality claim from synthetic tests. Do not declare the joint performance/accuracy target achieved if only one constraint passes.
