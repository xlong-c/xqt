# VC Attention on Ada Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Run FP8 VC-style attention from XQT with a reproducible SM89 shared library on the local RTX 4070 Ti SUPER.

**Architecture:** An opt-in XQT attention entry dispatches to a TVM FFI module. Native SM89 FP8 MMA performs QK and PV, with online ExpCast and optional block-mean value smoothing. The backend keeps O(sequence length) scratch storage.

**Tech Stack:** CUDA C++ and PTX, TVM FFI, PyTorch, pytest.

---

## Decision

[Open-VC](https://github.com/MachGen/open-vc-attention/tree/2e03d3eae851c08f1d4877f4304c27529f7d73a8) uses Blackwell-specific FlashAttention-4 scheduling. An Ada build needs an SM89 MMA schedule and can use the same published E4M3 encoding. A PyTorch emulation would provide a numerical reference, but would materialize the attention matrix or require a series of tile launches. The native backend streams key blocks through each CTA. It uses contiguous tiles for optional value demeaning and mean restoration. The paper's online k-means and the upstream packed Blackwell schedule remain outside this backend.

## Tasks

1. Add the opt-in `attention.vc_attention` registry entry in `xqt/kernels/ops/attention/__init__.py` and lazy builder in `xqt/kernels/ops/_impl/cuda/vc_attention_sm89.py`. Validate BHSD layout, dtype, device and head grouping. Use TVM FFI for both source builds and prebuilt library loads.
2. Implement block quantization, tiled FP8 QK/PV, ExpCast and online normalization in `xqt/kernels/jit/csrc/attention/vc_attention_sm89_kernel.cu`. Support dense noncausal and upper-left causal forward. Use the independent `vc_attention_sm89_tvm_binding.cpp` to validate the native ABI before launching on PyTorch's current stream.
3. Add tests in `tests/kernels/test_vc_attention_sm89.py` for tail tiles, masking, FP16/BF16, GQA, shifted V, approximate reference agreement and prebuilt CUDA Graph replay. Run `python -m pytest tests/kernels/test_vc_attention_sm89.py`.
4. Add `tools/benchmark_vc_attention_sm89.py` for paired CUDA-event measurement with FP32 SDPA correctness and fused SDPA timing. Build the shared library under `build/xqt-vc-attention/`, verify SM89 SASS and record measured applicability in `docs/md/explanation/operator-optimization-records.md`.
