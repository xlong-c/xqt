"""Lazy TVM FFI build and execution of the SM89 VC-style attention kernel."""

from __future__ import annotations

import os
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from shutil import copyfile
from tempfile import NamedTemporaryFile
from types import ModuleType
from typing import Any

import torch
from torch import Tensor

from xqt.core.errors import XQTBackendError
from xqt.kernels.jit.utils.compile import (
    CompileSpec,
    build_directory,
    csrc_path,
    load_extension,
)

_NAME = "xqt_vc_attention_sm89"
_ABI_VERSION = 1


def _tvm_ffi() -> ModuleType:
    try:
        import tvm_ffi
    except ImportError as exc:
        raise XQTBackendError("VC Attention requires apache-tvm-ffi") from exc
    return tvm_ffi


def _check_module(module: Any) -> Any:
    if module["abi_version"]() != _ABI_VERSION:
        raise XQTBackendError("Incompatible VC Attention library ABI")
    return module


@lru_cache(maxsize=1)
def _build() -> tuple[Any, Path]:
    _tvm_ffi()
    try:
        spec = CompileSpec(
            name=_NAME,
            sources=(
                csrc_path("attention", "vc_attention_sm89_tvm_binding.cpp"),
                csrc_path("attention", "vc_attention_sm89_kernel.cu"),
            ),
            cuda_flags=("-O3", "-std=c++20", "--generate-line-info"),
            target_arch="sm_89",
        )
        launch_header = csrc_path("attention", "vc_attention_sm89_launch.cuh")
        extra = {"launch_header_sha256": sha256(launch_header.read_bytes()).hexdigest()}
        module = load_extension(spec, backend="tvm_ffi", extra=extra)
    except (OSError, RuntimeError, ValueError) as exc:
        raise XQTBackendError(
            "Cannot build VC Attention. Check the CUDA toolkit, C++ compiler and Ninja."
        ) from exc
    library = build_directory(spec, extra=extra) / f"{_NAME}.so"
    return _check_module(module), library.resolve()


def build_vc_attention_library(output: str | Path | None = None) -> Path:
    """Build an SM89 TVM FFI shared library and return its absolute path."""
    _, source = _build()
    if output is None:
        return source
    dest = Path(output).expanduser().resolve()
    if dest != source:
        dest.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=dest.parent, delete=False) as temp:
            temp_path = Path(temp.name)
        try:
            copyfile(source, temp_path)
            temp_path.chmod(0o644)
            os.replace(temp_path, dest)
        finally:
            temp_path.unlink(missing_ok=True)
    return dest


@lru_cache(maxsize=8)
def _load_library(path: Path) -> Any:
    if not path.is_file():
        raise FileNotFoundError(path)
    try:
        return _check_module(_tvm_ffi().load_module(str(path)))
    except (KeyError, OSError, RuntimeError, ValueError) as exc:
        raise XQTBackendError(f"Cannot load VC Attention library: {path}") from exc


def _validate(q: Tensor, k: Tensor, v: Tensor) -> None:
    if any(t.ndim != 4 or t.shape[-1] != 128 or t.numel() == 0 for t in (q, k, v)):
        raise ValueError("VC Attention requires nonempty [B,H,S,128] tensors")
    if k.shape != v.shape or q.shape[0] != k.shape[0] or q.shape[1] % k.shape[1]:
        raise ValueError("VC Attention requires matching K/V and Hq divisible by Hkv")
    if q.dtype not in (torch.float16, torch.bfloat16) or q.dtype != k.dtype or q.dtype != v.dtype:
        raise ValueError("VC Attention requires matching float16 or bfloat16 dtypes")
    if torch.is_grad_enabled() and any(t.requires_grad for t in (q, k, v)):
        raise ValueError("VC Attention supports inference only (use torch.no_grad())")
    if q.device.type != "cuda" or q.device != k.device or q.device != v.device:
        raise XQTBackendError("VC Attention requires all tensors on one SM89 CUDA device")
    if torch.cuda.get_device_capability(q.device) != (8, 9):
        raise XQTBackendError("The XQT VC Attention library targets sm_89")


def vc_attention_forward_cuda(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    *,
    is_causal: bool = False,
    smooth_v: bool = False,
    library: str | Path | None = None,
) -> Tensor:
    """Run FP8 QK/PV with ExpCast, optionally demeaning contiguous V blocks."""
    _validate(q, k, v)
    module = _build()[0] if library is None else _load_library(Path(library).expanduser().resolve())
    q, k, v = q.contiguous(), k.contiguous(), v.contiguous()
    output = torch.empty_like(q)
    scratch_size = module["workspace_size"](q, k, smooth_v)
    scratch = torch.empty(scratch_size, device=q.device, dtype=torch.uint8)
    ffi = _tvm_ffi()
    stream = torch.cuda.current_stream(q.device)
    with ffi.use_raw_stream(ffi.device(str(q.device)), stream.cuda_stream):
        module["forward_out"](q, k, v, output, scratch, is_causal, smooth_v)
    return output
