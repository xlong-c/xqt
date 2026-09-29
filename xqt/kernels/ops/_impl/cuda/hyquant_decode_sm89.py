"""Native SM89 HyQuant Fused Split-K Decode Attention (TVM FFI backend)."""

from __future__ import annotations

import math
import os
from functools import lru_cache
from pathlib import Path
from typing import Optional

import torch
from torch import Tensor

from xqt.core.errors import XQTBackendError
from xqt.kernels.jit.utils.compile import CompileSpec, csrc_path, load_extension

_BINDING_SOURCE = csrc_path("quantization", "hyquant_decode_sm89_binding.cpp")
_CUDA_SOURCE = csrc_path("quantization", "hyquant_decode_sm89_kernel.cu")


@lru_cache(maxsize=1)
def _load_extension():
    if not torch.cuda.is_available():
        raise XQTBackendError("Native HyQuant SM89 backend requires CUDA")
    major, minor = torch.cuda.get_device_capability()
    if (major, minor) != (8, 9):
        raise XQTBackendError(
            f"Native HyQuant decode kernel targets sm_89, got sm_{major}{minor}"
        )
    if not _BINDING_SOURCE.is_file() or not _CUDA_SOURCE.is_file():
        raise XQTBackendError("Native HyQuant kernel sources not found")

    try:
        import tvm_ffi

        tvm_ffi.use_torch_stream()
    except Exception:
        pass

    cutlass_inc = str(
        Path(__file__).resolve().parents[5] / "third_party" / "cutlass" / "include"
    )

    return load_extension(
        CompileSpec(
            name="xqt_hyquant_decode_sm89_tvm",
            sources=(_BINDING_SOURCE, _CUDA_SOURCE),
            cxx_flags=("-O3", "-std=c++20", f"-I{cutlass_inc}"),
            cuda_flags=(
                "-O3",
                "-std=c++20",
                f"-I{cutlass_inc}",
                "-DENABLE_BF16=1",
                "-U__CUDA_NO_HALF_OPERATORS__",
                "-U__CUDA_NO_HALF_CONVERSIONS__",
                "-U__CUDA_NO_BFLOAT16_OPERATORS__",
                "-U__CUDA_NO_BFLOAT16_CONVERSIONS__",
                "--generate-line-info",
                "--use_fast_math",
            ),
            target_arch="sm_89",
            backend="tvm_ffi",
        ),
        verbose=False,
    )


def native_hyquant_available() -> bool:
    """Check if native SM89 HyQuant CUDA kernel is available and can be loaded."""
    if not torch.cuda.is_available():
        return False
    if torch.cuda.get_device_capability() != (8, 9):
        return False
    return _BINDING_SOURCE.is_file() and _CUDA_SOURCE.is_file()


def hyquant_decode_attention_cuda(
    q: Tensor,
    k_quant_packed: Tensor,
    v_quant_packed: Tensor,
    k_scale: Tensor,
    v_scale: Tensor,
    k_bf16: Tensor,
    v_bf16: Tensor,
    *,
    splits_int4: Optional[int] = None,
    splits_bf16: Optional[int] = None,
    sm_scale: Optional[float] = None,
    out: Optional[Tensor] = None,
    scratchpad: Optional[dict[str, Tensor]] = None,
) -> Tensor:
    """Run native SM89 HyQuant decode attention.

    Args:
        q: [num_q_heads, head_dim] or [1, num_q_heads, 1, head_dim] in bfloat16 (head_dim=128)
        k_quant_packed: [num_kv_heads, N_quant, 64] in uint8/int8
        v_quant_packed: [num_kv_heads, N_quant, 64] in uint8/int8
        k_scale: [num_kv_heads, N_quant] in float32
        v_scale: [num_kv_heads, N_quant] in float32
        k_bf16: [num_kv_heads, N_bf16, 128] in bfloat16
        v_bf16: [num_kv_heads, N_bf16, 128] in bfloat16
        splits_int4: optional number of splits for INT4 prefix (auto-tuned if None)
        splits_bf16: optional number of splits for BF16 segment (auto-tuned if None)
        sm_scale: softmax scale factor (defaults to 1.0 / sqrt(head_dim))
        out: optional pre-allocated output tensor [num_q_heads, head_dim]
        scratchpad: optional pre-allocated dict containing 'part_max', 'part_sum', 'part_acc'

    Returns:
        out: [num_q_heads, head_dim] or [1, num_q_heads, 1, head_dim] in bfloat16
    """
    orig_dim = q.ndim
    if orig_dim == 4:
        q_2d = q.squeeze(2).squeeze(0)
    elif orig_dim == 2:
        q_2d = q
    else:
        raise XQTBackendError(f"Unexpected query shape {q.shape}")

    num_q_heads, head_dim = q_2d.shape
    if head_dim != 128:
        raise XQTBackendError(
            f"Native HyQuant kernel currently requires head_dim=128, got {head_dim}"
        )

    if k_quant_packed.ndim != 3 or v_quant_packed.ndim != 3:
        raise XQTBackendError("packed KV tensors must have shape [num_kv_heads, N_quant, 64]")
    if k_scale.ndim != 2 or v_scale.ndim != 2:
        raise XQTBackendError("scale tensors must have shape [num_kv_heads, N_quant]")
    if k_bf16.ndim != 3 or v_bf16.ndim != 3:
        raise XQTBackendError("BF16 KV tensors must have shape [num_kv_heads, N_bf16, 128]")

    num_kv_heads = int(k_quant_packed.shape[0])
    if num_kv_heads <= 0 or num_q_heads <= 0 or num_q_heads % num_kv_heads != 0:
        raise XQTBackendError(
            f"GQA requires positive num_kv_heads dividing num_q_heads; "
            f"got num_q_heads={num_q_heads}, num_kv_heads={num_kv_heads}"
        )
    if tuple(v_quant_packed.shape) != tuple(k_quant_packed.shape):
        raise XQTBackendError("v_quant_packed shape must match k_quant_packed")
    if tuple(v_scale.shape) != tuple(k_scale.shape):
        raise XQTBackendError("v_scale shape must match k_scale")
    if k_quant_packed.shape[-1] != 64 or v_quant_packed.shape[-1] != 64:
        raise XQTBackendError("native HyQuant packed KV tensors require last dimension 64")
    if k_scale.shape[0] != num_kv_heads or v_scale.shape[0] != num_kv_heads:
        raise XQTBackendError("scale tensors must have one row per KV head")
    if k_scale.shape[1] != k_quant_packed.shape[1]:
        raise XQTBackendError("k_scale length must match packed KV length")
    if k_bf16.shape[0] != num_kv_heads or v_bf16.shape[0] != num_kv_heads:
        raise XQTBackendError("BF16 tensors must have one row per KV head")
    if tuple(v_bf16.shape) != tuple(k_bf16.shape):
        raise XQTBackendError("v_bf16 shape must match k_bf16")
    if k_bf16.shape[-1] != head_dim or v_bf16.shape[-1] != head_dim:
        raise XQTBackendError("native HyQuant BF16 KV tensors must have head_dim=128")

    if sm_scale is None:
        sm_scale = 1.0 / math.sqrt(head_dim)

    N_quant = int(k_scale.shape[1]) if k_scale.ndim >= 2 else int(k_scale.numel())
    N_bf16 = int(k_bf16.shape[1]) if k_bf16.ndim >= 2 else (int(k_bf16.shape[0]) if k_bf16.ndim == 1 else 0)

    # Adaptive split-K concurrency tuning for SM89 (66 SMs)
    if splits_int4 is None:
        if scratchpad is not None and "part_max" in scratchpad:
            s_bf16 = splits_bf16 if splits_bf16 is not None else 4
            splits_int4 = max(1, int(scratchpad["part_max"].shape[1]) - s_bf16)
        else:
            if N_quant <= 2048:
                splits_int4 = 16
            elif N_quant <= 8192:
                splits_int4 = 48
            elif N_quant <= 16384:
                splits_int4 = 32
            else:
                splits_int4 = 48

    if splits_bf16 is None:
        if scratchpad is not None and "part_max" in scratchpad:
            splits_bf16 = max(1, int(scratchpad["part_max"].shape[1]) - splits_int4)
        else:
            if N_quant >= 65536 or N_bf16 > 256:
                splits_bf16 = 8
            elif N_quant <= 2048:
                splits_bf16 = 2
            else:
                splits_bf16 = 4

    if splits_int4 <= 0 or splits_bf16 <= 0:
        raise XQTBackendError("splits_int4 and splits_bf16 must be positive")

    total_splits = splits_int4 + splits_bf16
    device = q.device
    if not q.is_cuda:
        raise XQTBackendError("Native HyQuant decode requires CUDA query and KV tensors")

    # The native ABI requires non-empty contiguous views for both cache
    # segments, while short decode prefixes legitimately have N_quant == 0
    # or N_bf16 == 0.  Reuse the tested Triton implementation for those
    # shapes; it has explicit pure-segment paths and does not read unwritten
    # split slots.
    if N_quant == 0 or N_bf16 == 0:
        if N_quant == 0 and N_bf16 == 0:
            if out is None:
                out_empty = torch.zeros(
                    num_q_heads, head_dim, dtype=torch.bfloat16, device=device
                )
            else:
                out_empty = out.reshape(num_q_heads, head_dim)
                out_empty.zero_()
            return (
                out_empty.reshape(1, num_q_heads, 1, head_dim)
                if orig_dim == 4
                else out_empty
            )

        from xqt.kernels.ops._impl.triton.hyquant_kernels import (
            hyquant_decode_attention_triton,
        )

        fallback_out = None if out is None else out.reshape(num_q_heads, head_dim)
        return hyquant_decode_attention_triton(
            q,
            k_quant_packed,
            v_quant_packed,
            k_scale,
            v_scale,
            k_bf16,
            v_bf16,
            splits_quant=splits_int4,
            splits_anchor=splits_bf16,
            sm_scale=sm_scale,
            out=fallback_out,
        )

    ext = _load_extension()

    if scratchpad is not None:
        part_max = scratchpad["part_max"]
        part_sum = scratchpad["part_sum"]
        part_acc = scratchpad["part_acc"]
    else:
        part_max = torch.empty(num_q_heads, total_splits, dtype=torch.float32, device=device)
        part_sum = torch.empty(num_q_heads, total_splits, dtype=torch.float32, device=device)
        part_acc = torch.empty(num_q_heads, total_splits, head_dim, dtype=torch.float32, device=device)

    if out is None:
        out = torch.empty(num_q_heads, head_dim, dtype=torch.bfloat16, device=device)

    ext.hyquant_decode_forward(
        q_2d.contiguous(),
        k_quant_packed.contiguous(),
        v_quant_packed.contiguous(),
        k_scale.contiguous(),
        v_scale.contiguous(),
        k_bf16.contiguous(),
        v_bf16.contiguous(),
        part_max,
        part_sum,
        part_acc,
        out,
        float(sm_scale),
        int(splits_int4),
        int(splits_bf16),
    )

    if orig_dim == 4:
        return out.reshape(1, num_q_heads, 1, head_dim)
    return out
