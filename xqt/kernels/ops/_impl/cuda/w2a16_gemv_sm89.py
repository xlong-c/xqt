"""Native SM89 W2A16 GEMV decode kernels with TVM FFI binding.

Features 128-bit vector memory loads (uint4 / 16 bytes per load, fetching 64
2-bit weights), on-the-fly register unpacking via magic float exponent bit
manipulation, warp shuffle reduction, and template metaprogramming specialization.
"""

from __future__ import annotations

import os
from collections.abc import Callable
from functools import lru_cache
from pathlib import Path
from typing import Any

import torch

from xqt.core.errors import XQTBackendError
from xqt.kernels.jit.utils.compile import CompileSpec, csrc_path, load_extension

_HERE = Path(__file__).resolve().parent
_TVM_BINDING_SOURCE = csrc_path("quantization", "w2a16_gemv_sm89_tvm_binding.cpp")
_CUDA_SOURCE = csrc_path("quantization", "w2a16_gemv_sm89_kernel.cu")
_SUPPORTED_DTYPES = {torch.float16, torch.bfloat16}


@lru_cache(maxsize=2)
def _load_extension(backend: str | None = None) -> Any:
    selected_backend = backend or os.environ.get("XQT_JIT_BACKEND", "tvm_ffi")
    if os.environ.get("XQT_DISABLE_W2A16_SM89", "0") == "1":
        raise XQTBackendError("native SM89 W2A16 backend is disabled")
    if not torch.cuda.is_available():
        raise XQTBackendError("native SM89 W2A16 backend requires CUDA")
    major, minor = torch.cuda.get_device_capability()
    if (major, minor) != (8, 9):
        raise XQTBackendError(
            f"native W2A16 backend targets sm_89, got sm_{major}{minor}"
        )

    if not _TVM_BINDING_SOURCE.is_file() or not _CUDA_SOURCE.is_file():
        raise XQTBackendError("native SM89 W2A16 kernel sources not found")

    try:
        import tvm_ffi

        tvm_ffi.use_torch_stream()
    except Exception:
        pass

    return load_extension(
        CompileSpec(
            name="xqt_w2a16_sm89_tvm_v5",
            sources=(_TVM_BINDING_SOURCE, _CUDA_SOURCE),
            cxx_flags=("-O3", "-std=c++20"),
            cuda_flags=(
                "-O3",
                "-std=c++20",
                "-DENABLE_BF16=1",
                "-U__CUDA_NO_HALF_OPERATORS__",
                "-U__CUDA_NO_HALF_CONVERSIONS__",
                "-U__CUDA_NO_BFLOAT16_OPERATORS__",
                "-U__CUDA_NO_BFLOAT16_CONVERSIONS__",
                "--generate-line-info",
            ),
            target_arch="sm_89",
            backend="tvm_ffi",
        ),
        verbose=False,
    )


def native_w2a16_available(*, build: bool = False) -> bool:
    """Return whether the SM89 W2A16 decode backend can run on this device."""
    if not torch.cuda.is_available():
        return False
    if torch.cuda.get_device_capability() != (8, 9):
        return False
    if os.environ.get("XQT_DISABLE_W2A16_SM89", "0") == "1":
        return False
    sources_exist = all(path.is_file() for path in (_TVM_BINDING_SOURCE, _CUDA_SOURCE))
    if not sources_exist:
        return False
    if not build:
        return True
    try:
        _load_extension()
    except Exception:
        return False
    return True


def pack_w2a16_interleaved(canonical_qweight: torch.Tensor) -> torch.Tensor:
    """Pack canonical uint8 [N, K/4] 2-bit weights into interleaved int32 [N/4, K/4] layout."""
    if canonical_qweight.ndim != 2 or canonical_qweight.dtype != torch.uint8:
        raise XQTBackendError(
            "W2A16 prepack expects canonical uint8 qweight [N, K/4]"
        )
    if not canonical_qweight.is_cuda:
        raise XQTBackendError("W2A16 prepack requires a CUDA qweight")
    n = int(canonical_qweight.shape[0])
    k = int(canonical_qweight.shape[1]) * 4
    if n % 8 != 0 or k % 64 != 0:
        raise XQTBackendError("W2A16 prepack requires N % 8 == 0 and K % 64 == 0")
    output = torch.empty(
        (n // 4, k // 4), dtype=torch.int32, device=canonical_qweight.device
    )
    _load_extension().pack(canonical_qweight.contiguous(), output)
    return output


def w2a16_decode(
    inputs: torch.Tensor,
    qweight: torch.Tensor,
    scales: torch.Tensor,
    zeros: torch.Tensor | None = None,
    *,
    output: torch.Tensor | None = None,
) -> torch.Tensor:
    """Run one native M in [1, 8] W2A16 decode projection."""
    if inputs.ndim != 2 or inputs.dtype not in _SUPPORTED_DTYPES:
        raise XQTBackendError("W2A16 inputs must be FP16/BF16 rank-2")
    if not inputs.is_cuda:
        raise XQTBackendError("W2A16 inputs must be CUDA")
    if output is None:
        output = torch.empty(
            (inputs.shape[0], qweight.shape[0] * 4),
            dtype=inputs.dtype,
            device=inputs.device,
        )
    ext = _load_extension()
    zeros_exec = zeros.contiguous() if zeros is not None else None
    ext.decode_out(
        inputs.contiguous(),
        qweight.contiguous(),
        scales.contiguous(),
        zeros_exec,
        output,
    )
    return output


def w2a16_decode_bias(
    inputs: torch.Tensor,
    qweight: torch.Tensor,
    scales: torch.Tensor,
    bias: torch.Tensor,
    zeros: torch.Tensor | None = None,
    *,
    output: torch.Tensor | None = None,
) -> torch.Tensor:
    """Run native W2A16 decode with a fused output bias / residual."""
    if inputs.ndim != 2 or inputs.dtype not in _SUPPORTED_DTYPES:
        raise XQTBackendError("W2A16 inputs must be FP16/BF16 rank-2")
    if not inputs.is_cuda:
        raise XQTBackendError("W2A16 inputs must be CUDA")
    bias_exec = (
        bias.to(device=inputs.device, dtype=inputs.dtype).reshape(-1).contiguous()
    )
    if output is None:
        output = torch.empty(
            (inputs.shape[0], qweight.shape[0] * 4),
            dtype=inputs.dtype,
            device=inputs.device,
        )
    ext = _load_extension()
    zeros_exec = zeros.contiguous() if zeros is not None else None
    ext.decode_bias_out(
        inputs.contiguous(),
        qweight.contiguous(),
        scales.contiguous(),
        zeros_exec,
        bias_exec,
        output,
    )
    return output


def bind_w2a16_decode(
    qweight: torch.Tensor,
    scales: torch.Tensor,
    zeros: torch.Tensor | None = None,
    *,
    rows: int,
    input_features: int,
    output_features: int,
    dtype: torch.dtype,
    device: torch.device,
    bias: torch.Tensor | None = None,
) -> Callable[[torch.Tensor], torch.Tensor]:
    """Bind immutable W2A16 execution tensors to the compiled CUDA entry."""
    rows = int(rows)
    input_features = int(input_features)
    output_features = int(output_features)
    device = torch.device(device)
    if not 1 <= rows <= 8:
        raise XQTBackendError("bound W2A16 decode requires 1 <= rows <= 8")
    if dtype not in _SUPPORTED_DTYPES:
        raise XQTBackendError("bound W2A16 decode requires FP16 or BF16")
    if device.type != "cuda":
        raise XQTBackendError("bound W2A16 decode requires a CUDA device")
    if input_features % 64 != 0 or output_features % 8 != 0:
        raise XQTBackendError(
            "bound W2A16 decode requires K % 64 == 0 and N % 8 == 0"
        )
    expected_group_output = (input_features // 64, output_features)
    if qweight.shape != (output_features // 4, input_features // 4):
        raise XQTBackendError("qweight shape mismatch for bound W2A16")
    if scales.shape != expected_group_output:
        raise XQTBackendError("scales shape mismatch for bound W2A16")

    ext = _load_extension()
    zeros_exec = zeros.contiguous() if zeros is not None else None

    if bias is None:
        decode_out = ext.decode_out

        def bound(inputs: torch.Tensor) -> torch.Tensor:
            output = torch.empty(
                (inputs.shape[0], output_features), dtype=dtype, device=device
            )
            decode_out(inputs, qweight, scales, zeros_exec, output)
            return output

        return bound

    bias_exec = bias.to(device=device, dtype=dtype).reshape(-1).contiguous()
    decode_bias_out = ext.decode_bias_out

    def bound_bias(inputs: torch.Tensor) -> torch.Tensor:
        output = torch.empty(
            (inputs.shape[0], output_features), dtype=dtype, device=device
        )
        decode_bias_out(inputs, qweight, scales, zeros_exec, bias_exec, output)
        return output

    return bound_bias


__all__ = [
    "_load_extension",
    "bind_w2a16_decode",
    "native_w2a16_available",
    "pack_w2a16_interleaved",
    "w2a16_decode",
    "w2a16_decode_bias",
]
