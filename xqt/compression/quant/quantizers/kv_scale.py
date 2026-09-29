"""KV cache scale calibration (C7) - model-side artifact only.

Produces per-tensor k_scale / v_scale for attention projections. Field names
align with vLLM ``.attn.k_scale`` / ``.attn.v_scale``. Does not manage a KV
cache or attach a serving engine.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from math import isfinite
from typing import Any, Callable, Iterable, Mapping, Sequence

import torch
from torch import nn

from xqt.core.types import XQTContext
from xqt.contracts.model_structure import ModelStructureContract
from xqt.contracts.kv_cache_quant import KvCacheQuantizationSpec
from xqt.compression.quant.calibration.scale_artifact import run_calibration_batches
from xqt.compression.quant.execution.reporting import build_component_quantization_report
from xqt.compression.quant.types import QuantizationComponentPlan, QuantizationNature, QuantizationReport


_K_NAME_PATTERNS = ("k_proj", "wk", "to_k", "key_proj", "qkv")
_V_NAME_PATTERNS = ("v_proj", "wv", "to_v", "value_proj", "qkv")


@dataclass(frozen=True)
class KvScaleArtifact:
    """Per-tensor K/V scales for one attention layer (or shared prefix)."""

    layer_path: str
    k_scale: float
    v_scale: float
    num_samples: int
    observer: str = "minmax"
    qmax: int = 127

    def __post_init__(self) -> None:
        if not str(self.layer_path).strip() and self.layer_path != "":
            raise ValueError("KvScaleArtifact.layer_path must be a string")
        if (
            not isfinite(float(self.k_scale))
            or not isfinite(float(self.v_scale))
            or float(self.k_scale) <= 0.0
            or float(self.v_scale) <= 0.0
        ):
            raise ValueError("k_scale and v_scale must be positive")
        if int(self.num_samples) <= 0:
            raise ValueError("num_samples must be positive")
        if not 0 < int(self.qmax) <= 127:
            raise ValueError("qmax must lie in [1, 127] for signed INT8")

    def to_dict(self) -> dict[str, Any]:
        """Serialize with vLLM-aligned field names."""

        return {
            "layer_path": self.layer_path,
            "k_scale": float(self.k_scale),
            "v_scale": float(self.v_scale),
            "attn.k_scale": float(self.k_scale),
            "attn.v_scale": float(self.v_scale),
            "num_samples": int(self.num_samples),
            "observer": self.observer,
            "qmax": int(self.qmax),
            "quantization_spec": KvCacheQuantizationSpec.calibrated_int8(
                observer=self.observer,
                qmax=self.qmax,
            ).to_dict(),
        }

    def buffer_names(self) -> dict[str, str]:
        """Module-relative buffer names matching vLLM conventions."""

        prefix = f"{self.layer_path}." if self.layer_path else ""
        return {
            "k_scale": f"{prefix}attn.k_scale",
            "v_scale": f"{prefix}attn.v_scale",
        }


def _parent_path(name: str) -> str:
    if "." not in name:
        return ""
    return name.rsplit(".", 1)[0]


def _leaf_name(name: str) -> str:
    return name.rsplit(".", 1)[-1].lower()


def _is_k_proj(name: str) -> bool:
    leaf = _leaf_name(name)
    return any(token in leaf for token in _K_NAME_PATTERNS)


def _is_v_proj(name: str) -> bool:
    leaf = _leaf_name(name)
    return any(token in leaf for token in _V_NAME_PATTERNS)


def _logical_projection_role(name: str) -> str | None:
    normalized = str(name).strip().lower().replace("_projection", "")
    normalized = normalized.replace("_proj", "")
    if (
        normalized in {"k", "key"}
        or "key" in normalized
        or normalized.startswith("k_")
    ):
        return "k"
    if (
        normalized in {"v", "value"}
        or "value" in normalized
        or normalized.startswith("v_")
    ):
        return "v"
    return None


def _merged_kv_slices(
    model: nn.Module,
    structure_contract: ModelStructureContract | None,
) -> dict[tuple[str, str], tuple[int, int]]:
    if structure_contract is None:
        return {}
    named = dict(model.named_modules())
    slices: dict[tuple[str, str], tuple[int, int]] = {}
    for merged in structure_contract.merged_projections:
        module = named.get(merged.module_path)
        if module is None:
            continue
        out_features = getattr(module, "out_features", None)
        if out_features is None or sum(merged.split_out_features) != int(out_features):
            raise ValueError(
                "merged projection split_out_features must sum to module.out_features "
                f"for {merged.module_path!r}"
            )
        offset = 0
        for part, width in zip(merged.parts, merged.split_out_features):
            role = _logical_projection_role(part)
            if role is not None:
                slices[(merged.module_path, role)] = (offset, offset + int(width))
            offset += int(width)
    return slices


def discover_kv_projection_modules(
    model: nn.Module,
    *,
    module_names: Sequence[str] | None = None,
    structure_contract: ModelStructureContract | None = None,
) -> dict[str, dict[str, str]]:
    """Map layer prefix -> {k: module_path, v: module_path}.

    Supports separate ``k_proj``/``v_proj`` and fused ``qkv`` Linear modules.
    When ``structure_contract`` is provided, declared merged projections and roles
    take precedence over name heuristics.
    """

    named = dict(model.named_modules())
    layers: dict[str, dict[str, str]] = {}

    if structure_contract is not None:
        for merged in structure_contract.merged_projections:
            parts_roles = {_logical_projection_role(part) for part in merged.parts}
            has_k = "k" in parts_roles
            has_v = "v" in parts_roles
            if has_k and has_v and merged.module_path in named:
                if module_names is None or merged.module_path in module_names:
                    parent = _parent_path(merged.module_path)
                    layers.setdefault(parent, {})["k"] = merged.module_path
                    layers.setdefault(parent, {})["v"] = merged.module_path
                    layers.setdefault(parent, {})["fused_qkv"] = merged.module_path

    candidates = [
        name
        for name, module in named.items()
        if name and isinstance(module, nn.Linear)
        and (module_names is None or name in module_names)
    ]
    for name in candidates:
        leaf = _leaf_name(name)
        parent = _parent_path(name)
        if parent in layers and "fused_qkv" in layers[parent]:
            continue
        if leaf in {"qkv", "wqkv", "query_key_value"}:
            layers.setdefault(parent, {})["k"] = name
            layers.setdefault(parent, {})["v"] = name
            layers.setdefault(parent, {})["fused_qkv"] = name
            continue
        if _is_k_proj(name):
            layers.setdefault(parent, {})["k"] = name
        if _is_v_proj(name):
            layers.setdefault(parent, {})["v"] = name
    return {
        path: roles
        for path, roles in layers.items()
        if "k" in roles and "v" in roles
    }


def _symmetric_scale(max_abs: float, *, qmax: int, eps: float) -> float:
    return max(float(max_abs), float(eps)) / float(qmax)


def calibrate_kv_scales(
    model: nn.Module,
    calibration_inputs: Iterable[Any],
    *,
    module_names: Sequence[str] | None = None,
    qmax: int = 127,
    eps: float = 1e-6,
    observer: str = "minmax",
    forward_kwargs: Mapping[str, Any] | None = None,
    structure_contract: ModelStructureContract | None = None,
) -> dict[str, KvScaleArtifact]:
    """Calibrate per-tensor K/V scales from projection *outputs*.

    Only ``observer="minmax"`` is supported in the first batch.
    """

    if observer != "minmax":
        raise ValueError(
            "calibrate_kv_scales currently supports observer='minmax' only; "
            f"got {observer!r}"
        )
    if not 0 < int(qmax) <= 127:
        raise ValueError("qmax must lie in [1, 127] for signed INT8")
    if not isfinite(float(eps)) or float(eps) <= 0.0:
        raise ValueError("eps must be a finite positive number")

    layers = discover_kv_projection_modules(
        model,
        module_names=module_names,
        structure_contract=structure_contract,
    )
    if not layers:
        return {}

    modules = dict(model.named_modules())
    merged_slices = _merged_kv_slices(model, structure_contract)
    hook_targets: list[tuple[str, str, bool, tuple[int, int] | None]] = []
    for layer_path, roles in layers.items():
        fused_qkv = "fused_qkv" in roles
        for role in ("k", "v"):
            projection_slice = merged_slices.get((roles[role], role))
            if fused_qkv and projection_slice is None:
                raise ValueError(
                    "fused QKV calibration requires exact split_out_features in "
                    "ModelStructureContract; equal-width Q/K/V is not assumed"
                )
            hook_targets.append(
                (roles[role], f"{layer_path}|{role}", fused_qkv, projection_slice)
            )

    max_abs: dict[str, torch.Tensor | None] = {
        stat_key: None for _module_path, stat_key, _fused, _slice in hook_targets
    }
    sample_counts: dict[str, int] = {
        stat_key: 0 for _module_path, stat_key, _fused, _slice in hook_targets
    }
    handles: list[Any] = []

    try:
        for module_path, key, fused, projection_slice in hook_targets:
            module = modules[module_path]

            def make_hook(
                stat_key: str,
                fused: bool,
                projection_slice: tuple[int, int] | None,
            ) -> Callable[[nn.Module, tuple[Any, ...], Any], None]:
                def hook(
                    _module: nn.Module,
                    _inputs: tuple[Any, ...],
                    output: Any,
                ) -> None:
                    value = output
                    if isinstance(value, (tuple, list)):
                        value = value[0] if value else value
                    if not isinstance(value, torch.Tensor):
                        return
                    tensor = value.detach()
                    if fused and projection_slice is not None:
                        start, end = projection_slice
                        tensor = tensor[..., start:end]
                    tensor = tensor.to(dtype=torch.float32)
                    flat = tensor.reshape(-1)
                    if flat.numel() == 0:
                        return
                    current = flat.abs().amax()
                    previous = max_abs[stat_key]
                    max_abs[stat_key] = (
                        current if previous is None else torch.maximum(previous, current)
                    )
                    sample_counts[stat_key] += int(flat.numel())

                return hook

            handles.append(
                module.register_forward_hook(
                    make_hook(key, fused, projection_slice)
                )
            )

        batch_count = run_calibration_batches(
            model,
            calibration_inputs,
            forward_kwargs=forward_kwargs,
        )
    finally:
        while handles:
            handles.pop().remove()

    if batch_count <= 0:
        raise ValueError("calibrate_kv_scales requires at least one calibration batch")

    artifacts: dict[str, KvScaleArtifact] = {}
    for layer_path, roles in layers.items():
        k_key = f"{layer_path}|k"
        v_key = f"{layer_path}|v"
        k_max = max_abs.get(k_key)
        v_max = max_abs.get(v_key)
        if (
            sample_counts.get(k_key, 0) <= 0
            or sample_counts.get(v_key, 0) <= 0
            or k_max is None
            or v_max is None
        ):
            continue
        artifacts[layer_path] = KvScaleArtifact(
            layer_path=layer_path,
            k_scale=_symmetric_scale(float(k_max.item()), qmax=int(qmax), eps=float(eps)),
            v_scale=_symmetric_scale(float(v_max.item()), qmax=int(qmax), eps=float(eps)),
            num_samples=min(sample_counts[k_key], sample_counts[v_key]),
            observer=observer,
            qmax=int(qmax),
        )
    return artifacts


def attach_kv_scale_buffers(
    model: nn.Module,
    artifacts: Mapping[str, KvScaleArtifact],
) -> list[str]:
    """Register ``attn.k_scale`` / ``attn.v_scale`` buffers on layer modules."""

    attached: list[str] = []
    named = dict(model.named_modules())
    for layer_path, artifact in artifacts.items():
        module = named.get(layer_path, model if not layer_path else None)
        if module is None:
            continue
        module.register_buffer(
            "k_scale",
            torch.tensor(float(artifact.k_scale), dtype=torch.float32),
        )
        module.register_buffer(
            "v_scale",
            torch.tensor(float(artifact.v_scale), dtype=torch.float32),
        )
        # vLLM-aligned aliases when the module is an attention block.
        if not hasattr(module, "attn"):
            module.register_buffer(
                "attn_k_scale",
                torch.tensor(float(artifact.k_scale), dtype=torch.float32),
            )
            module.register_buffer(
                "attn_v_scale",
                torch.tensor(float(artifact.v_scale), dtype=torch.float32),
            )
        attached.append(layer_path)
    return attached


def kv_scales_to_compute_metadata(
    artifacts: Mapping[str, KvScaleArtifact],
) -> dict[str, Any]:
    """Build ``kv_cache_quant`` metadata for ComputeConfig / quant pair."""

    if not artifacts:
        raise ValueError("kv_scales_to_compute_metadata requires at least one layer")
    specs = {
        (artifact.observer, int(artifact.qmax)) for artifact in artifacts.values()
    }
    if len(specs) != 1:
        raise ValueError("KV scale artifacts must share observer and qmax")
    observer, qmax = next(iter(specs))
    spec = KvCacheQuantizationSpec.calibrated_int8(
        observer=observer,
        qmax=qmax,
    )
    return {
        "kv_cache_quant": {
            "schema_version": 1,
            "mode": "per_tensor_scale",
            "dtype": "int8",
            "spec": spec.to_dict(),
            "field_convention": "vllm.attn.k_scale",
            "layers": {
                path: artifact.to_dict() for path, artifact in artifacts.items()
            },
        }
    }


def evaluate_kv_quantization(
    reference: torch.Tensor,
    candidate: torch.Tensor,
    *,
    cosine_threshold: float = 0.99,
    max_abs_threshold: float | None = None,
    relative_l2_threshold: float | None = None,
) -> dict[str, Any]:
    """Measure tensor error against an unquantized attention reference."""

    ref = reference.detach().to(dtype=torch.float32).reshape(-1)
    cand = candidate.detach().to(device=ref.device, dtype=torch.float32).reshape(-1)
    if ref.numel() != cand.numel():
        raise ValueError("reference and candidate must have the same number of elements")
    if ref.numel() == 0:
        return {
            "numel": 0,
            "cosine": 1.0,
            "mean_abs": 0.0,
            "rmse": 0.0,
            "max_abs": 0.0,
            "relative_l2": 0.0,
            "cosine_threshold": float(cosine_threshold),
            "max_abs_threshold": max_abs_threshold,
            "relative_l2_threshold": relative_l2_threshold,
            "passed": True,
        }
    error = cand - ref
    ref_norm = float(ref.norm().item())
    cand_norm = float(cand.norm().item())
    if ref_norm <= torch.finfo(torch.float32).eps and cand_norm <= torch.finfo(torch.float32).eps:
        cos = 1.0
    else:
        cos = float(
            torch.nn.functional.cosine_similarity(
                ref.unsqueeze(0),
                cand.unsqueeze(0),
                dim=1,
            ).item()
        )
    mean_abs = float(error.abs().mean().item())
    rmse = float(error.square().mean().sqrt().item())
    max_abs = float(error.abs().amax().item())
    relative_l2 = float(error.norm().item() / max(ref_norm, torch.finfo(torch.float32).eps))
    passed = cos >= float(cosine_threshold)
    if max_abs_threshold is not None:
        passed = passed and max_abs <= float(max_abs_threshold)
    if relative_l2_threshold is not None:
        passed = passed and relative_l2 <= float(relative_l2_threshold)
    return {
        "numel": int(ref.numel()),
        "cosine": cos,
        "mean_abs": mean_abs,
        "rmse": rmse,
        "max_abs": max_abs,
        "relative_l2": relative_l2,
        "cosine_threshold": float(cosine_threshold),
        "max_abs_threshold": max_abs_threshold,
        "relative_l2_threshold": relative_l2_threshold,
        "passed": passed,
    }


def evaluate_kv_scale_cosine(
    reference: torch.Tensor,
    candidate: torch.Tensor,
    *,
    threshold: float = 0.99,
) -> dict[str, Any]:
    """Compatibility wrapper for the former cosine-only evaluator."""

    result = evaluate_kv_quantization(
        reference,
        candidate,
        cosine_threshold=threshold,
    )
    result["threshold"] = float(threshold)
    return result


def execute_kv_scale_component(
    context: XQTContext,
    root_model: nn.Module,
    component: QuantizationComponentPlan,
) -> tuple[nn.Module, QuantizationReport]:
    """Calibrate KV scales and attach buffers; no weight quantization."""

    from xqt.compression.quant.execution.component import (
        resolve_component_model,
        replace_component_model,
    )

    target = resolve_component_model(root_model, component.target_path)
    calibration = context.calibration_inputs
    if calibration is None:
        calibration = context.example_inputs
    if calibration is None:
        raise ValueError(
            "KV scale calibration requires context.calibration_inputs or example_inputs"
        )
    if isinstance(calibration, torch.Tensor) or not isinstance(
        calibration, (list, tuple)
    ):
        batches: list[Any] = [calibration]
    else:
        batches = list(calibration)
    sample_limit = component.policy.get("sample_limit")
    if sample_limit is not None:
        batches = batches[: int(sample_limit)]

    qmax = int(component.policy.get("qmax", 127))
    eps = float(component.policy.get("eps", 1e-6))
    structure_contract = context.structure_contract
    if structure_contract is not None and component.target_path:
        prefix = f"{component.target_path}."
        local_merged = tuple(
            replace(item, module_path=item.module_path[len(prefix) :])
            for item in structure_contract.merged_projections
            if item.module_path.startswith(prefix)
        )
        structure_contract = replace(
            structure_contract,
            merged_projections=local_merged,
        )
    artifacts = calibrate_kv_scales(
        target,
        batches,
        qmax=qmax,
        eps=eps,
        observer=str(component.policy.get("observer", "minmax")),
        structure_contract=structure_contract,
    )
    attached = attach_kv_scale_buffers(target, artifacts)
    updated = replace_component_model(root_model, component.target_path, target)
    lineage = {
        "kv_scales": {path: art.to_dict() for path, art in artifacts.items()},
        "attached_layers": attached,
        **kv_scales_to_compute_metadata(artifacts),
    }
    report = build_component_quantization_report(
        context,
        component,
        backend="pytorch",
        method=component.method or "kv_scale",
        strategy=component.strategy or "kv_scale",
        quantized_modules=attached,
        nature=QuantizationNature.PSEUDO,
        algorithm_executable=True,
        method_semantics="kv_cache_scale_artifact_only",
        execution_state="kv_scale",
        extra_metadata={
            "kv_scale_lineage": lineage,
            "field_convention": "vllm.attn.k_scale",
        },
    )
    report.calibration_samples = report.calibration_samples or len(batches)
    report.calibration_summary = dict(report.calibration_summary or {})
    report.calibration_summary["kv_scale_lineage"] = lineage
    return updated, report


__all__ = [
    "KvScaleArtifact",
    "attach_kv_scale_buffers",
    "calibrate_kv_scales",
    "discover_kv_projection_modules",
    "evaluate_kv_quantization",
    "evaluate_kv_scale_cosine",
    "execute_kv_scale_component",
    "kv_scales_to_compute_metadata",
]
