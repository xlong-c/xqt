"""Lazy XQT native Sage-style INT8/FP8 attention for Ada."""

from __future__ import annotations

import math
from functools import lru_cache
from pathlib import Path
from typing import Any

import torch
from torch import Tensor

from xqt.core.errors import XQTBackendError
from xqt.kernels.jit.utils.compile import CompileSpec, build_directory, csrc_path, load_extension
from xqt.kernels.ops.gemm.preflight import _find_cutlass_include

_NAME = "xqt_sage_attention_sm89"


@lru_cache(maxsize=None)
def _build(
    tile: int = 64,
    group: int = 32,
    min_ctas: int = 3,
    query_tile: int = 64,
    half_pv: int = 1,
    pack_smem: int = 5,
) -> tuple[Any, Path]:
    include = _find_cutlass_include(Path(__file__).resolve().parents[5])
    if include is None or not (include / "cute/arch/mma_sm89.hpp").is_file():
        raise XQTBackendError("SM89 Sage attention needs CUTLASS CuTe headers (XQT_CUTLASS_INCLUDE)")
    spec = CompileSpec(
        name=_NAME,
        sources=(csrc_path("attention", "sage_attention_sm89_kernel.cu"),),
        include_dirs=(include,),
        cuda_flags=(
            "-O3",
            "-std=c++20",
            "--generate-line-info",
            "-Xptxas=-v",
            f"-DXQT_SAGE_K_TILE={tile}",
            f"-DXQT_SAGE_K_GROUP={group}",
            f"-DXQT_SAGE_MIN_CTAS={min_ctas}",
            f"-DXQT_SAGE_Q_TILE={query_tile}",
            f"-DXQT_SAGE_PV_HALF={half_pv}",
            f"-DXQT_SAGE_PACK_SMEM={pack_smem}",
        ),
        target_arch="sm_89",
    )
    return load_extension(spec, backend="tvm_ffi"), build_directory(spec) / f"{_NAME}.so"


def sage_attention_forward_cuda(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    *,
    is_causal: bool = False,
    scale: float | None = None,
    smooth_k: bool = True,
    _schedule: tuple[int, ...] = (),
) -> Tensor:
    """Run forward-only Sage-style attention on contiguous SM89 [B,H,S,D] inputs."""
    if any(t.ndim != 4 or not t.numel() or not t.is_contiguous() for t in (q, k, v)):
        raise ValueError("SM89 Sage attention needs nonempty, contiguous [B,H,S,D] tensors")
    b, h, m, d = q.shape
    _, kh, n, _ = k.shape
    if k.shape != v.shape or b != k.size(0) or h % kh or d != k.size(-1) or d not in (64, 128):
        raise ValueError("SM89 Sage attention needs matching K/V, divisible heads and D64 or D128")
    if b * h > 65535 or max(m, n) > (1 << 24):
        raise ValueError("SM89 Sage attention shape exceeds CUDA grid limits")
    if q.dtype not in (torch.float16, torch.bfloat16) or q.dtype != k.dtype or q.dtype != v.dtype:
        raise ValueError("SM89 Sage attention needs matching float16 or bfloat16 dtypes")
    if torch.is_grad_enabled() and any(t.requires_grad for t in (q, k, v)):
        raise ValueError("SM89 Sage attention supports inference only")
    if q.device.type != "cuda" or q.device != k.device or q.device != v.device:
        raise XQTBackendError("SM89 Sage attention needs all tensors on one CUDA device")
    if torch.cuda.get_device_capability(q.device) != (8, 9):
        raise XQTBackendError("Native Sage attention targets SM89")
    scale = d**-0.5 if scale is None else float(scale)
    if not math.isfinite(scale) or abs(scale) > torch.finfo(torch.float32).max:
        raise ValueError("SM89 Sage attention needs a finite FP32 scale")

    import tvm_ffi

    module, _ = _build(*_schedule)
    q_pad, k_pad = ((size + 127) // 128 * 128 for size in (m, n))
    partials = (n + 1023) // 1024
    size = (b * h * q_pad + b * kh * k_pad) * (d + 4) + b * kh * d * (k_pad + 8 * partials + 8)
    workspace = torch.empty(size, device=q.device, dtype=torch.uint8)
    out = torch.empty_like(q)
    stream = torch.cuda.current_stream(q.device)
    with tvm_ffi.use_raw_stream(tvm_ffi.device(str(q.device)), stream.cuda_stream):
        module["forward_out"](q, k, v, out, workspace, is_causal, scale, smooth_k)
    return out
