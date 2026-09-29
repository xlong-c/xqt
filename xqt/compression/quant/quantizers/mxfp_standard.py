"""Standard MXFP4/MXFP8 weight-only quantization."""

from __future__ import annotations

import copy
from dataclasses import dataclass
from numbers import Integral
from typing import Any, Mapping, Optional

import torch
import torch.nn.functional as F
from torch import nn

from xqt.contracts import QuantizedModel
from xqt.contracts.mxfp import (
    MXFP_BLOCK_SIZE,
    MXFPQuantizedTensor,
    quantize_mxfp4_reference,
    quantize_mxfp8_reference,
)
from xqt.contracts.precision_format import PrecisionFormatSpec, resolve_precision_format
from xqt.core.compilation import can_mutate_runtime_cache as _can_mutate_runtime_cache
from xqt.core.types import XQTContext

from ..execution.component import (
    replace_component_model,
    resolve_component_model,
)
from ..execution.reporting import build_component_quantization_report
from ..execution.selection import build_effective_selection_policy
from ..policy import QuantizationPolicy, should_quantize_module
from ..strategy import normalize_quant_strategy
from ..types import QuantizationComponentPlan, QuantizationNature, QuantizationReport
from .base import (
    policy_from_mapping as _policy_from_mapping,
    replace_submodule as _replace_submodule,
)

_STRATEGY_FORMATS = {
    "w4a16_mxfp4": "mxfp4",
    "w8a16_mxfp8": "mxfp8",
}


def _normalize_precision(value: Any, *, source: str) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise ValueError(f"{source} must be integer precision 4 or 8")
    normalized = int(value)
    if normalized not in {4, 8}:
        raise ValueError(
            f"{source} must be 4 (E2M1) or 8 (E4M3); MXFP6 packing is not defined"
        )
    return normalized


def _resolve_format(
    *,
    format_name: str | None,
    strategy: str | None,
    precision: int | None,
    policy: Mapping[str, Any],
) -> tuple[str, str]:
    strategy_policy = dict(policy)
    if precision is not None and strategy_policy.get("precision") is None:
        strategy_policy["precision"] = precision
    strategy_precision = normalize_quant_strategy(strategy, strategy_policy)
    strategy_format = _STRATEGY_FORMATS.get(str(strategy_precision))
    if strategy_precision is not None and strategy_format is None:
        raise ValueError(f"unsupported standard MXFP strategy {strategy_precision!r}")
    requested_format = (
        None if format_name is None else resolve_precision_format(format_name).name
    )
    if (
        requested_format is not None
        and requested_format not in _STRATEGY_FORMATS.values()
    ):
        raise ValueError("standard MXFP quantization supports only mxfp4 and mxfp8")
    if strategy_format is not None and requested_format not in {None, strategy_format}:
        raise ValueError(
            f"strategy {strategy_precision!r} requires {strategy_format}, got {requested_format}"
        )

    declared_precisions: list[tuple[str, int]] = []
    if precision is not None:
        declared_precisions.append(
            ("precision", _normalize_precision(precision, source="precision"))
        )
    if policy.get("precision") is not None:
        declared_precisions.append(
            (
                "policy.precision",
                _normalize_precision(policy["precision"], source="policy.precision"),
            )
        )
    if len({value for _, value in declared_precisions}) > 1:
        rendered = ", ".join(
            f"{source}={value}" for source, value in declared_precisions
        )
        raise ValueError(f"conflicting standard MXFP precision selectors: {rendered}")
    selected_format = strategy_format or requested_format
    if selected_format is not None:
        format_precision = int(resolve_precision_format(selected_format).bits or 0)
        for source, declared_precision in declared_precisions:
            if declared_precision != format_precision:
                raise ValueError(
                    f"{source}={declared_precision} conflicts with {selected_format} precision "
                    f"{format_precision}"
                )

    if strategy_format is not None:
        resolved_format = strategy_format
    elif requested_format is not None:
        resolved_format = requested_format
    else:
        normalized_precision = declared_precisions[0][1] if declared_precisions else 4
        resolved_format = f"mxfp{normalized_precision}"
    default_strategy = "w4a16_mxfp4" if resolved_format == "mxfp4" else "w8a16_mxfp8"
    resolved_strategy = str(strategy_precision or default_strategy)
    scale_spec = resolve_precision_format(resolved_format).scale
    if scale_spec is None or scale_spec.block_size is None:
        raise RuntimeError(
            f"{resolved_format} registry entry is missing its fixed block size"
        )
    for key in ("block_size", "group_size"):
        block_size = policy.get(key)
        if block_size is None:
            continue
        if isinstance(block_size, bool) or not isinstance(block_size, Integral):
            raise ValueError(
                f"{resolved_format} {key} must be integer {scale_spec.block_size}"
            )
        if int(block_size) != int(scale_spec.block_size):
            raise ValueError(
                f"{resolved_format} standard storage requires {key}={scale_spec.block_size}, "
                f"got {block_size}"
            )
    return resolved_format, resolved_strategy


class MXFPStandardWeightOnlyLinear(nn.Module):
    """Linear with canonical MXFP code bytes and E8M0 scale bytes."""

    _xqt_storage_only = True

    def __init__(
        self,
        artifact: MXFPQuantizedTensor,
        *,
        bias: torch.Tensor | None,
    ) -> None:
        super().__init__()
        self.format_name = artifact.format_name
        self.input_features = artifact.logical_shape[1]
        self.output_features = artifact.logical_shape[0]
        self.group_size = MXFP_BLOCK_SIZE
        self.block_size = MXFP_BLOCK_SIZE
        self.padded_input_features = artifact.padded_k
        self.format_contract = "standard"
        self.standard_mxfp_compliant = True
        self._dense_weight_cache: dict[tuple[str, str], torch.Tensor] = {}
        self.register_buffer("packed_weight", artifact.storage.contiguous())
        self.register_buffer("weight_scale", artifact.scale.contiguous())
        self.register_buffer(
            "bias",
            None if bias is None else bias.detach().to(torch.float32).contiguous(),
        )

    @classmethod
    def from_linear(
        cls,
        module: nn.Linear,
        *,
        format_name: str,
    ) -> "MXFPStandardWeightOnlyLinear":
        quantize_fn = {
            "mxfp4": quantize_mxfp4_reference,
            "mxfp8": quantize_mxfp8_reference,
        }.get(str(format_name))
        if quantize_fn is None:
            raise ValueError(f"unsupported standard MXFP format {format_name!r}")
        artifact = quantize_fn(module.weight.detach())
        bias = None if module.bias is None else module.bias.detach()
        return cls(artifact, bias=bias)

    @property
    def mx_precision(self) -> int:
        return int(self.precision_format.bits or 0)

    @property
    def precision_format(self) -> PrecisionFormatSpec:
        return resolve_precision_format(self.format_name)

    def _artifact(self) -> MXFPQuantizedTensor:
        return MXFPQuantizedTensor(
            format_name=self.format_name,
            storage=self.packed_weight,
            scale=self.weight_scale,
            logical_shape=(self.output_features, self.input_features),
            padded_k=self.padded_input_features,
        )

    def dequantize_weight(self) -> torch.Tensor:
        return self._artifact().dequantize()

    def dense_weight(
        self,
        *,
        dtype: torch.dtype,
        device: torch.device,
    ) -> torch.Tensor:
        if not _can_mutate_runtime_cache():
            return self.dequantize_weight().to(device=device, dtype=dtype).detach()
        key = (str(device), str(dtype))
        cached = self._dense_weight_cache.get(key)
        if cached is not None and cached.device == device and cached.dtype == dtype:
            return cached
        dense = self.dequantize_weight().to(device=device, dtype=dtype).detach()
        self._dense_weight_cache[key] = dense
        return dense

    def dense_bias(
        self,
        *,
        dtype: torch.dtype,
        device: torch.device,
    ) -> torch.Tensor | None:
        return (
            None
            if self.bias is None
            else self.bias.to(device=device, dtype=dtype).detach()
        )

    def tilelang_dense_linear_args(
        self,
        *,
        dtype: torch.dtype,
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor | None, None]:
        """Expose a correct dense reference view to generic Linear engines."""

        return (
            self.dense_weight(dtype=dtype, device=device),
            self.dense_bias(dtype=dtype, device=device),
            None,
        )

    def triton_mxfp_gemm_args(
        self,
        *,
        dtype: torch.dtype,
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, int, int]:
        """Expose packed bytes; the integer Triton kernel falls back to canonical decode."""

        return (
            self.packed_weight.to(device=device),
            self.weight_scale.to(device=device),
            self.dense_bias(dtype=dtype, device=device),
            self.block_size,
            self.mx_precision,
        )

    def tilelang_packed_mxfp_dequant_gemm_args(
        self,
        *,
        dtype: torch.dtype,
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, None, int, int]:
        """Expose canonical packed storage to the TileLang wrapper."""

        # The bridge fields are ``input_features`` and ``group_size``. Keep
        # canonical E8M0 bytes intact so TileLang can select the standard MXFP
        # reference path instead of treating them as legacy FP4 scales.
        return (
            self.packed_weight.to(device=device),
            self.weight_scale.to(device=device),
            self.dense_bias(dtype=dtype, device=device),
            None,
            self.input_features,
            self.block_size,
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return F.linear(
            inputs,
            self.dense_weight(dtype=inputs.dtype, device=inputs.device),
            self.dense_bias(dtype=inputs.dtype, device=inputs.device),
        )

    def _apply(self, fn: Any) -> "MXFPStandardWeightOnlyLinear":
        nn.Module._apply(self, fn)
        self._dense_weight_cache.clear()
        if self.bias is not None:
            self.bias = self.bias.to(dtype=torch.float32)
        return self


@dataclass
class MXFPStandardQuantizationResult(QuantizedModel):
    backend: str = "pytorch"
    strategy: str = "w4a16_mxfp4"


def quantize_with_mxfp_standard(
    model: nn.Module,
    *,
    format_name: str | None = None,
    precision: int | None = None,
    policy: Optional[Mapping[str, Any] | QuantizationPolicy] = None,
    strategy: Optional[str] = None,
    inplace: bool = True,
) -> MXFPStandardQuantizationResult:
    """Quantize Linear weights to canonical MXFP4 or MXFP8 storage."""

    policy_mapping = dict(policy) if isinstance(policy, Mapping) else {}
    quant_policy = (
        policy
        if isinstance(policy, QuantizationPolicy)
        else _policy_from_mapping(policy or {})
    )
    resolved_format, selected_strategy = _resolve_format(
        format_name=format_name,
        strategy=strategy,
        precision=precision,
        policy=policy_mapping,
    )
    target_model = model if inplace else copy.deepcopy(model)
    quantized_modules: list[str] = []
    for name, module in list(target_model.named_modules()):
        if not name or not isinstance(module, nn.Linear):
            continue
        if not should_quantize_module(name, module, quant_policy):
            continue
        _replace_submodule(
            target_model,
            name,
            MXFPStandardWeightOnlyLinear.from_linear(
                module, format_name=resolved_format
            ),
        )
        quantized_modules.append(name)

    spec = resolve_precision_format(resolved_format)
    return MXFPStandardQuantizationResult(
        model=target_model,
        strategy=selected_strategy,
        quantized_modules=quantized_modules,
        metadata={
            "implementation": "mxfp_standard_weight_only_linear",
            "requested_precision_format": resolved_format,
            "format_contract": "standard",
            "standard_mxfp_compliant": True,
            "weight_encoding": f"{spec.encoding}_plus_e8m0",
            "value_storage_dtype": "uint8",
            "scale_encoding": "e8m0",
            "scale_storage_dtype": "uint8",
            "scale_granularity": "blockwise",
            "block_size": MXFP_BLOCK_SIZE,
            "mx_precision": int(spec.bits or 0),
            "padded_dimension": "input_features_to_multiple_of_32",
            "packing": "low_nibble_first"
            if resolved_format == "mxfp4"
            else "byte_aligned",
            "execution": "reference_dequantize_then_linear",
            "packed_mxfp_gemm_supported": False,
            "policy": {
                "dtype": quant_policy.dtype,
                "scheme": quant_policy.scheme,
                "include_module_types": list(quant_policy.include_module_types),
                "exclude_module_types": list(quant_policy.exclude_module_types),
                "include_name_patterns": list(quant_policy.include_name_patterns),
                "exclude_name_patterns": list(quant_policy.exclude_name_patterns),
                "include_module_names": list(quant_policy.include_module_names),
                "exclude_module_names": list(quant_policy.exclude_module_names),
                "min_parameters": quant_policy.min_parameters,
                "precision": int(spec.bits or 0),
                "block_size": MXFP_BLOCK_SIZE,
            },
        },
    )


def execute_mxfp_standard_component(
    context: XQTContext,
    root_model: nn.Module,
    component: QuantizationComponentPlan,
    *,
    quantize_fn: Any = quantize_with_mxfp_standard,
) -> tuple[nn.Module, QuantizationReport]:
    """Apply canonical MXFP storage to one planned model component."""

    target_model = resolve_component_model(root_model, component.target_path)
    effective_policy = build_effective_selection_policy(component)
    result = quantize_fn(
        target_model,
        policy=effective_policy,
        strategy=component.strategy or effective_policy.get("strategy"),
        inplace=True,
    )
    updated_model = replace_component_model(
        root_model, component.target_path, result.model
    )
    algorithm_executable = component.method not in {"awq", "gptq"}
    method_semantics = (
        "awq_gptq_label_only_standard_mxfp_storage_quantization"
        if not algorithm_executable
        else "standard_mxfp_weight_only_storage_quantization"
    )
    report = build_component_quantization_report(
        context,
        component,
        backend=result.backend,
        strategy=result.strategy,
        quantized_modules=result.quantized_modules,
        nature=QuantizationNature.PSEUDO,
        algorithm_executable=algorithm_executable,
        method_semantics=method_semantics,
        effective_policy=effective_policy,
        result_metadata=result.metadata,
        execution_state=result.strategy,
    )
    return updated_model, report


__all__ = [
    "MXFPStandardQuantizationResult",
    "MXFPStandardWeightOnlyLinear",
    "execute_mxfp_standard_component",
    "quantize_with_mxfp_standard",
]
