# SM89 VC Attention at H8×512

This probe reproduces R-262 on contiguous BF16 tensors of shape `[1, 8, 512, 128]` with noncausal self-attention. The benchmark compares full CUDA Graph replays with PyTorch BF16 Flash SDPA and reports relative L2 against FP32 math SDPA for each candidate and the official SageAttention default route. The Graph starts from BF16 inputs and captures both VC kernels. Replay timing excludes graph capture and copies into the fixed input buffers.

Use an SM89 GPU, PyTorch with CUDA, Triton with support for `float8e4nv`, and the CUDA compiler. Build the SageAttention CUDA extensions in a checkout at `eb615cf6cf4d221338033340ee2de1c37fbdba4a`. The benchmark copies the checkout's `csrc` to a local build directory and applies the ExpCast probe patch there. The reference imports from the original checkout.

Run from the XQT root with XQT installed in the active environment.

```bash
export TORCH_CUDA_ARCH_LIST=8.9
python tools/vc_attention_sm89_512/benchmark.py --sage-root /path/to/SageAttention --seed 1729 --amplitude 0
python tools/vc_attention_sm89_512/benchmark.py --sage-root /path/to/SageAttention --seed 1729 --amplitude 2
```

R-262 used seeds `811 2026 2718 65537 1234 93 314 8675309 99991 1729`. The JSON output contains the timings, errors, and binary hashes. The checked-in `r262.csv` contains the per-seed median replay times and relative L2 from the original comparison. The probe is separate from XQT attention dispatch.
