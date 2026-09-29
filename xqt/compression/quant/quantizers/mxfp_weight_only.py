"""MXFP weight-only quantization backend."""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any, Mapping, Optional

import torch
import torch.nn.functional as F
from torch import nn

from xqt.core.compilation import can_mutate_runtime_cache as _can_mutate_runtime_cache

from xqt.contracts import QuantizedModel
from xqt.contracts.packing_int4 import pack_subbyte_values, unpack_subbyte_values
from xqt.contracts.precision_format import resolve_precision_format
from xqt.core.types import XQTContext

from ..execution.component import (
    ordered_unique,
    prefix_module_names,
    replace_component_model,
    resolve_component_model,
)
from ..execution.reporting import build_component_quantization_report
from ..execution.selection import (
    build_effective_selection_policy,
    module_selection_reason_metadata,
    selection_policy_metadata,
)
from ..policy import QuantizationPolicy, should_quantize_module
from ..strategy import normalize_quant_strategy
from ..types import QuantizationComponentPlan, QuantizationNature, QuantizationReport
from .base import (
    policy_from_mapping as _policy_from_mapping,
    replace_submodule as _replace_submodule,
)




@dataclass
class MXFPQuantizationResult(QuantizedModel):
    """Result returned by the MXFP weight-only quantization backend."""

    backend: str = "pytorch"
    strategy: str = "w4a16_mxfp4"


def _validate_mxfp_precision(precision: int) -> int:
    if isinstance(precision, bool):
        raise ValueError(f"mxfp precision must be 4, 6, or 8, got {precision}")
    normalized = int(precision)
    if normalized != precision:
        raise ValueError(f"mxfp precision must be an integer, got {precision}")
    if normalized not in {4, 6, 8}:
        raise ValueError(f"mxfp precision must be 4, 6, or 8, got {precision}")
    return normalized


def _validate_mxfp_block_size(
    precision: int,
    block_size: int,
    *,
    require_standard_block: bool = False,
) -> int:
    """Validate a block size for the MXFP approximation backend.

    The registry's block size is the standard MXFP artifact contract. This
    quantizer currently stores signed integer lanes plus FP32 block scales, so
    it is deliberately allowed to use another positive block size while it is
    marked as a non-standard approximation in its report metadata.
    """

    format_name = f"mxfp{_validate_mxfp_precision(precision)}"
    format_spec = resolve_precision_format(format_name)
    required = None if format_spec.scale is None else format_spec.scale.block_size
    normalized = int(block_size)
    if normalized <= 0 or normalized != block_size:
        raise ValueError(f"{format_name} block_size must be a positive integer")
    if require_standard_block and required is not None and normalized != required:
        raise ValueError(f"{format_name} requires block_size={required}, got {normalized}")
    return normalized


def _standard_mxfp_block_size(precision: int) -> int | None:
    format_spec = resolve_precision_format(f"mxfp{_validate_mxfp_precision(precision)}")
    return None if format_spec.scale is None else format_spec.scale.block_size


def _pack_signed_int4(values: torch.Tensor) -> torch.Tensor:
    return pack_subbyte_values(values, format_name="int4")


def _unpack_signed_int4(packed: torch.Tensor, block_size: int) -> torch.Tensor:
    return unpack_subbyte_values(packed, block_size, format_name="int4").to(torch.float32)


def _pack_mxfp_blocks(
    tensor: torch.Tensor,
    *,
    precision: int,
    block_size: int,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    normalized_precision = _validate_mxfp_precision(precision)
    block_size = _validate_mxfp_block_size(normalized_precision, block_size)
    weight = tensor.to(torch.float32)
    if weight.ndim != 2:
        raise ValueError("mxfp weight-only quantizer expects a 2D weight tensor")
    rows, input_features = weight.shape
    padded_input_features = ((int(input_features) + block_size - 1) // block_size) * block_size
    if padded_input_features != int(input_features):
        weight = F.pad(weight, (0, padded_input_features - int(input_features)))
    blocks = weight.reshape(rows, -1, block_size)
    block_max = torch.clamp(blocks.abs().amax(dim=2, keepdim=True), min=1e-10)
    max_int = (1 << (normalized_precision - 1)) - 1
    scale = block_max / max_int
    quantized = torch.round(blocks / scale).to(torch.int32)
    quantized = torch.clamp(quantized, min=-max_int, max=max_int)
    if normalized_precision == 8:
        packed = quantized.to(torch.int8).reshape(rows, padded_input_features)
    elif normalized_precision == 6:
        # Phase 1 weight-only path keeps one int8 lane per value.
        packed = quantized.to(torch.int8).reshape(rows, padded_input_features)
    else:
        packed = _pack_signed_int4(quantized.to(torch.int8).reshape(rows, padded_input_features))
    return packed.contiguous(), scale.reshape(rows, -1).to(torch.float32), padded_input_features


def _unpack_mxfp_blocks(
    packed: torch.Tensor,
    scale: torch.Tensor,
    *,
    precision: int,
    block_size: int,
    padded_input_features: int,
) -> torch.Tensor:
    normalized_precision = _validate_mxfp_precision(precision)
    rows = int(scale.shape[0])
    groups = int(scale.shape[1])
    if normalized_precision in {8, 6}:
        mantissas = packed.to(torch.float32).reshape(rows, groups, block_size)
    else:
        unpacked = _unpack_signed_int4(packed.to(torch.uint8), padded_input_features)
        mantissas = unpacked.reshape(rows, groups, block_size)
    dequantized = mantissas * scale.reshape(rows, groups, 1).to(
        dtype=torch.float32,
        device=mantissas.device,
    )
    return dequantized.reshape(rows, padded_input_features)


class MXFPWeightOnlyLinear(nn.Module):
    """Linear using a non-standard block-scaled integer approximation.

    This module is intentionally not a standard MXFP artifact: it stores
    signed integer lanes and FP32 block scales. ``block_size`` remains
    configurable for compatibility with the experimental path, while standard
    MXFP contracts continue to require the registry-defined block size.
    """

    def __init__(
        self,
        packed_weight: torch.Tensor,
        weight_scale: torch.Tensor,
        *,
        bias: torch.Tensor | None,
        input_features: int,
        output_features: int,
        block_size: int,
        mx_precision: int,
        padded_input_features: int,
    ) -> None:
        super().__init__()
        self.input_features = int(input_features)
        self.output_features = int(output_features)
        self.mx_precision = _validate_mxfp_precision(mx_precision)
        self.block_size = _validate_mxfp_block_size(self.mx_precision, block_size)
        self.requested_precision_format = f"mxfp{self.mx_precision}"
        self.format_contract = "approximation"
        self.standard_mxfp_compliant = False
        self.standard_block_size = _standard_mxfp_block_size(self.mx_precision)
        self.block_size_matches_standard = self.block_size == self.standard_block_size
        self.padded_input_features = int(padded_input_features)
        self._dense_weight_cache: dict[tuple[str, str], torch.Tensor] = {}
        self._dense_bias_cache: dict[tuple[str, str], torch.Tensor | None] = {}
        if self.mx_precision == 4:
            self.register_buffer("packed_weight", packed_weight.to(torch.uint8))
        else:
            self.register_buffer("packed_weight", packed_weight.to(torch.int8))
        self.register_buffer("weight_scale", weight_scale.to(torch.float32))
        if bias is None:
            self.register_buffer("bias", None)
        else:
            self.register_buffer("bias", bias.detach().clone().to(torch.float32))

    @classmethod
    def from_linear(
        cls,
        module: nn.Linear,
        *,
        mx_precision: int,
        block_size: int,
    ) -> "MXFPWeightOnlyLinear":
        normalized_precision = _validate_mxfp_precision(mx_precision)
        normalized_block_size = _validate_mxfp_block_size(normalized_precision, block_size)
        weight = module.weight.detach().to(torch.float32)
        packed, scale, padded_input_features = _pack_mxfp_blocks(
            weight,
            precision=normalized_precision,
            block_size=normalized_block_size,
        )
        rows = int(module.out_features)
        bias = None if module.bias is None else module.bias.detach().to(torch.float32)
        return cls(
            packed,
            scale,
            bias=bias,
            input_features=module.in_features,
            output_features=module.out_features,
            block_size=normalized_block_size,
            mx_precision=normalized_precision,
            padded_input_features=padded_input_features,
        )

    def dequantize_weight(self) -> torch.Tensor:
        unpacked = _unpack_mxfp_blocks(
            self.packed_weight,
            self.weight_scale,
            precision=self.mx_precision,
            block_size=self.block_size,
            padded_input_features=self.padded_input_features,
        )
        return unpacked[:, : self.input_features]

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
        weight = self.dequantize_weight().to(device=device, dtype=dtype).detach()
        self._dense_weight_cache[key] = weight
        return weight

    def dense_bias(
        self,
        *,
        dtype: torch.dtype,
        device: torch.device,
    ) -> torch.Tensor | None:
        if not _can_mutate_runtime_cache():
            return None if self.bias is None else self.bias.to(device=device, dtype=dtype).detach()
        key = (str(device), str(dtype))
        if key in self._dense_bias_cache:
            return self._dense_bias_cache[key]
        bias = None if self.bias is None else self.bias.to(device=device, dtype=dtype).detach()
        self._dense_bias_cache[key] = bias
        return bias

    def tilelang_dense_linear_args(
        self,
        *,
        dtype: torch.dtype,
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor | None, None]:
        """Expose dense cache args for generic Linear engines."""

        return (
            self.dense_weight(dtype=dtype, device=device),
            self.dense_bias(dtype=dtype, device=device),
            None,
        )

    def tilelang_packed_mxfp_dequant_gemm_args(
        self,
        *,
        dtype: torch.dtype,
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, None, int, int]:
        """Expose packed MXFP4 inputs for TileLang operator wrappers."""

        if self.mx_precision != 4:
            raise ValueError(
                "TileLang packed MXFP dequant GEMM path currently supports MXFP4 only"
            )
        bias = None
        if self.bias is not None:
            bias = self.bias.to(device=device, dtype=dtype)
        return (
            self.packed_weight.to(device=device),
            self.weight_scale.to(device=device, dtype=dtype).unsqueeze(-1),
            bias,
            None,
            self.input_features,
            self.block_size,
        )

    def triton_mxfp_gemm_args(
        self,
        *,
        dtype: torch.dtype,
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, int, int]:
        """Expose packed MXFP inputs for Triton operator wrappers."""

        bias = None
        if self.bias is not None:
            bias = self.bias.to(device=device, dtype=dtype)
        return (
            self.packed_weight.to(device=device),
            self.weight_scale.to(device=device, dtype=torch.float32),
            bias,
            self.block_size,
            self.mx_precision,
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        weight = self.dense_weight(dtype=inputs.dtype, device=inputs.device)
        bias = self.dense_bias(dtype=inputs.dtype, device=inputs.device)
        return F.linear(inputs, weight, bias)


def quantize_with_mxfp_weight_only(
    model: nn.Module,
    *,
    policy: Optional[Mapping[str, Any] | QuantizationPolicy] = None,
    strategy: Optional[str] = None,
    inplace: bool = True,
) -> MXFPQuantizationResult:
    """Quantize Linear modules with the current block-scaled integer approximation."""

    quant_policy = (
        policy if isinstance(policy, QuantizationPolicy) else _policy_from_mapping(policy or {})
    )
    policy_mapping = dict(policy) if isinstance(policy, Mapping) else {}
    configured_precision = _validate_mxfp_precision(policy_mapping.get("precision", 8) or 8)
    configured_block_size = _validate_mxfp_block_size(
        configured_precision,
        policy_mapping.get("block_size", 32) or 32,
    )
    standard_block_size = _standard_mxfp_block_size(configured_precision)
    selected_strategy = (
        normalize_quant_strategy(
            strategy,
            {
                "dtype": getattr(quant_policy, "dtype", "mxfp"),
                "scheme": getattr(quant_policy, "scheme", "weight_only"),
            },
        )
        or "mxfp_weight_only"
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
            MXFPWeightOnlyLinear.from_linear(
                module,
                mx_precision=configured_precision,
                block_size=configured_block_size,
            ),
        )
        quantized_modules.append(name)

    return MXFPQuantizationResult(
        model=target_model,
        strategy=selected_strategy,
        quantized_modules=quantized_modules,
        metadata={
            "implementation": "mxfp_weight_only_linear",
            "weight_encoding": f"int{configured_precision}_shared_block_scale_approximation",
            "requested_precision_format": f"mxfp{configured_precision}",
            "format_contract": "approximation",
            "standard_mxfp_compliant": False,
            "standard_block_size": standard_block_size,
            "block_size_matches_standard": configured_block_size == standard_block_size,
            "mx_precision": configured_precision,
            "block_size": configured_block_size,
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
                "precision": configured_precision,
                "block_size": configured_block_size,
            },
        },
    )


def execute_mxfp_weight_only_component(
    context: XQTContext,
    root_model: nn.Module,
    component: QuantizationComponentPlan,
    *,
    quantize_fn: Any = quantize_with_mxfp_weight_only,
) -> tuple[nn.Module, QuantizationReport]:
    """Execute the MXFP weight-only quantizer for a component."""

    target_model = resolve_component_model(root_model, component.target_path)
    effective_policy = build_effective_selection_policy(component)
    result = quantize_fn(
        target_model,
        policy=effective_policy,
        strategy=component.strategy or effective_policy.get("strategy"),
        inplace=True,
    )
    updated_model = replace_component_model(root_model, component.target_path, result.model)
    algorithm_executable = component.method not in {"awq", "gptq"}
    method_semantics = (
        "awq_gptq_label_only_groupwise_weight_only_storage_quantization"
        if component.method in {"awq", "gptq"}
        else "groupwise_mxfp_weight_only_storage_quantization"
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
        execution_state="w4a16_mxfp4",
    )
    return updated_model, report


__all__ = [
    "MXFPQuantizationResult",
    "MXFPWeightOnlyLinear",
    "execute_mxfp_weight_only_component",
    "quantize_with_mxfp_weight_only",
]
