# Official SageAttention SM89 Baseline Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Set a reproducible standard SDPA performance baseline with the official high-performance Ada SageAttention 2.x implementation, not a local approximation.

**Architecture:** Build upstream v2.2.0 for SM89 against the local PyTorch and CUDA without installing into the environment. A thin XQT benchmark calls the official dense attention entry directly, compares against forced PyTorch Flash SDPA and the separate R-094 VC artifact, and profiles preparation and attention separately. No XQT dispatch changes. Use the default stream for all routes because the upstream native launch targets it.

**Tech Stack:** CUDA SM89, official SageAttention v2.2.0, PyTorch CUDA events and CUDA profiler.

---

### Task 1: Build the official native Ada extension

- Fetch upstream tag `v2.2.0` into the ignored `build/xqt-sageattention/` directory, verify the pinned revision, and record the exact build command and environment. Run `TORCH_CUDA_ARCH_LIST=8.9 MAX_JOBS=2 EXT_PARALLEL=1 CXX_APPEND_FLAGS=-std=c++20 NVCC_APPEND_FLAGS='-std=c++20 --threads=2' python setup.py build_ext --inplace` at the source root. PyTorch 2.14 requires C++20. Do not edit kernel sources or mutate the environment's installed packages.
- Inspect the official public API and determine the default SM89 route and explicitly available high-performance precision modes. Verify native `sm_89` cubin and runtime trace. Report that public INT8 path separately from the paper INT4 path.

### Task 2: Smoke-test and implement the same-machine benchmark

- Create `tools/benchmark_sageattention_sm89.py`, reusing shape parsing from `tools/benchmark_vc_attention_sm89.py`. Verify actual CUDA launch and finite sampled output on aligned and nonaligned BF16 inputs versus FP32 SDPA. Do not impose bitwise equality between low-precision algorithms.
- Compare official default/fast precision modes only when confirmed supported, forced Flash SDPA, and XQT R-094 on matched inputs. Keep medians and raw rounds, hash binaries, and record shape/dtype/seed and timing method. Add a CUDA trace on H7×73397 that separates main kernels and preparation overhead; confirm the official call does not fall back.

### Task 3: Finish and record

- Run with `[1,H,S,128]` BF16 inputs at H8×8192, H8×8193, H8×32768, H7×73397 and H14×73397; repeat independently. Check Ruff, `git diff --check`, and the relevant attention tests. Record upstream revision, precision, reproducible commands, timing and accuracy limits in `docs/md/explanation/operator-optimization-records.md`. Publish benchmark reports and upstream build instructions, not an incompatible TVM FFI claim.
