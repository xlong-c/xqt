"""Typed KV-cache quantization semantics shared by artifacts and runtimes."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

from xqt.core.errors import XQTConfigError

from .precision_format import (
    PrecisionFormatSpec,
    normalize_precision_format,
    resolve_precision_format,
)


KV_CACHE_QUANTIZATION_SCHEMA_VERSION = 1


@dataclass(frozen=True, slots=True)
class KvCacheQuantizationSpec:
    """Describe how KV values are stored and how their scales are produced.

    ``static_calibrated`` describes model-side artifacts consumed by external
    serving engines. ``runtime_dynamic`` describes cache formats whose scales
    are computed while writing each token. These modes intentionally remain
    distinct even when they use the same integer dtype.
    """

    dtype: str
    scale_mode: str
    scale_granularity: str
    value_domain: str = "projection_output"
    observer: str | None = None
    qmin: int | None = None
    qmax: int | None = None
    packing: str | None = None
    algorithm: str = "symmetric"
    transform: str = "none"
    residual_dtype: str | None = None
    window_size: int | None = None
    top_ratio: float | None = None
    staging_size: int | None = None
    schema_version: int = KV_CACHE_QUANTIZATION_SCHEMA_VERSION

    def __post_init__(self) -> None:
        try:
            dtype = normalize_precision_format(self.dtype)
        except ValueError as exc:
            raise XQTConfigError(f"unsupported KV-cache quantization dtype {self.dtype!r}") from exc
        scale_mode = str(self.scale_mode).strip().lower()
        granularity = str(self.scale_granularity).strip().lower()
        value_domain = str(self.value_domain).strip().lower()
        observer = None if self.observer is None else str(self.observer).strip().lower()
        algorithm = str(self.algorithm).strip().lower()
        transform = str(self.transform).strip().lower()
        residual_dtype = (
            None if self.residual_dtype is None else str(self.residual_dtype).strip().lower()
        )
        if dtype not in {"int8", "int4"}:
            raise XQTConfigError(f"unsupported KV-cache quantization dtype {dtype!r}")
        precision_format = resolve_precision_format(dtype)
        if scale_mode not in {"static_calibrated", "runtime_dynamic"}:
            raise XQTConfigError(
                "KvCacheQuantizationSpec.scale_mode must be "
                "'static_calibrated' or 'runtime_dynamic'"
            )
        if value_domain not in {"projection_output", "cache_entry"}:
            raise XQTConfigError(
                "KvCacheQuantizationSpec.value_domain must be "
                "'projection_output' or 'cache_entry'"
            )
        if scale_mode == "runtime_dynamic" and value_domain != "cache_entry":
            raise XQTConfigError(
                "runtime_dynamic KV scales must describe cache_entry values"
            )
        expected_granularity = {
            "static_calibrated": "per_layer_tensor",
            "runtime_dynamic": "per_token_head",
        }[scale_mode]
        if granularity != expected_granularity:
            raise XQTConfigError(
                f"{scale_mode} KV scales require granularity {expected_granularity!r}; "
                f"got {granularity!r}"
            )
        if scale_mode == "static_calibrated":
            if observer != "minmax":
                raise XQTConfigError(
                    "static_calibrated KV scales currently require observer='minmax'"
                )
            if dtype != "int8":
                raise XQTConfigError(
                    "static_calibrated KV artifacts currently support int8 only"
                )
        elif observer is not None:
            raise XQTConfigError(
                "runtime_dynamic KV scales must not declare a calibration observer"
            )

        value_range = precision_format.integer_range
        if value_range is None:
            raise XQTConfigError(f"KV-cache dtype {dtype!r} must be an integer format")
        if dtype == "int8":
            # int8 storage has an asymmetric two's-complement range
            # (-128, 127), while this contract deliberately uses a symmetric
            # quantizer so the representable interval is [-127, 127].
            expected_qmax = min(abs(value_range[0]), abs(value_range[1]))
            expected_qmin = -expected_qmax
        else:
            expected_qmin, expected_qmax = value_range
        qmin = expected_qmin if self.qmin is None else int(self.qmin)
        qmax = expected_qmax if self.qmax is None else int(self.qmax)
        if dtype == "int8" and not (
            -127 <= qmin < 0 < qmax <= 127 and qmin == -qmax
        ):
            raise XQTConfigError(
                "symmetric int8 KV quantization requires qmin=-qmax within [-127, 127]"
            )
        if dtype == "int4" and (qmin, qmax) != (-8, 7):
            raise XQTConfigError("int4 KV quantization requires qmin=-8 and qmax=7")
        expected_packing = "dense" if dtype == "int8" else "packed_nibble"
        packing = expected_packing if self.packing is None else str(self.packing).strip().lower()
        if packing != expected_packing:
            raise XQTConfigError(
                f"{dtype} KV quantization requires packing={expected_packing!r}"
            )
        if algorithm not in {"symmetric", "oscar", "hyquant", "hyquant_oscar"}:
            raise XQTConfigError(f"unsupported KV quantization algorithm {algorithm!r}")
        if transform not in {"none", "hadamard"}:
            raise XQTConfigError(f"unsupported KV quantization transform {transform!r}")
        if dtype == "int8" and (algorithm != "symmetric" or transform != "none"):
            raise XQTConfigError("int8 KV quantization currently supports symmetric/no-transform only")
        if algorithm in {"oscar", "hyquant_oscar"} and transform != "hadamard":
            raise XQTConfigError(f"{algorithm} KV quantization requires transform='hadamard'")
        if algorithm == "hyquant" and transform != "none":
            raise XQTConfigError("hyquant requires transform='none'")
        if algorithm in {"hyquant", "hyquant_oscar"}:
            if dtype != "int4" or residual_dtype != "bf16":
                raise XQTConfigError("HyQuant requires int4 compressed KV and bf16 anchors")
            if self.window_size is not None and int(self.window_size) <= 0:
                raise XQTConfigError("HyQuant window_size must be positive")
            if self.top_ratio is not None and not 0.0 < float(self.top_ratio) <= 1.0:
                raise XQTConfigError("HyQuant top_ratio must be in (0, 1]")
            if self.staging_size is not None and int(self.staging_size) <= 0:
                raise XQTConfigError("HyQuant staging_size must be positive")
        elif residual_dtype is not None or self.window_size is not None or self.top_ratio is not None or self.staging_size is not None:
            raise XQTConfigError("hybrid anchor settings are only valid for HyQuant")

        try:
            schema_version = int(self.schema_version)
        except (TypeError, ValueError) as exc:
            raise XQTConfigError("KvCacheQuantizationSpec.schema_version must be int") from exc
        if schema_version != KV_CACHE_QUANTIZATION_SCHEMA_VERSION:
            raise XQTConfigError(
                "unsupported KvCacheQuantizationSpec.schema_version "
                f"{schema_version}; supported: {KV_CACHE_QUANTIZATION_SCHEMA_VERSION}"
            )

        object.__setattr__(self, "dtype", dtype)
        object.__setattr__(self, "scale_mode", scale_mode)
        object.__setattr__(self, "scale_granularity", granularity)
        object.__setattr__(self, "value_domain", value_domain)
        object.__setattr__(self, "observer", observer)
        object.__setattr__(self, "qmin", qmin)
        object.__setattr__(self, "qmax", qmax)
        object.__setattr__(self, "packing", packing)
        object.__setattr__(self, "algorithm", algorithm)
        object.__setattr__(self, "transform", transform)
        object.__setattr__(self, "residual_dtype", residual_dtype)
        object.__setattr__(self, "schema_version", schema_version)

    @classmethod
    def calibrated_int8(
        cls,
        *,
        observer: str = "minmax",
        qmax: int = 127,
        value_domain: str = "projection_output",
    ) -> KvCacheQuantizationSpec:
        if not 0 < int(qmax) <= 127:
            raise XQTConfigError("int8 KV qmax must lie in [1, 127]")
        return cls(
            dtype="int8",
            scale_mode="static_calibrated",
            scale_granularity="per_layer_tensor",
            value_domain=value_domain,
            observer=observer,
            qmin=-int(qmax),
            qmax=int(qmax),
        )

    @classmethod
    def for_graph_decode(
        cls,
        mode: str,
        *,
        window_size: int = 128,
        top_ratio: float = 0.05,
        staging_size: int = 128,
    ) -> KvCacheQuantizationSpec:
        normalized = str(mode).strip().lower()
        if normalized == "oscar_int4":
            normalized = "oscar"
        if normalized == "int8":
            return cls(
                dtype="int8",
                scale_mode="runtime_dynamic",
                scale_granularity="per_token_head",
                value_domain="cache_entry",
            )
        if normalized in {"int4", "oscar"}:
            return cls(
                dtype="int4",
                scale_mode="runtime_dynamic",
                scale_granularity="per_token_head",
                value_domain="cache_entry",
                algorithm="oscar",
                transform="hadamard",
            )
        if normalized in {"hyquant", "hyquant_oscar"}:
            return cls(
                dtype="int4",
                scale_mode="runtime_dynamic",
                scale_granularity="per_token_head",
                value_domain="cache_entry",
                algorithm=normalized,
                transform="hadamard" if normalized.endswith("_oscar") else "none",
                residual_dtype="bf16",
                window_size=window_size,
                top_ratio=top_ratio,
                staging_size=staging_size,
            )
        raise XQTConfigError(f"unsupported graph decode KV quantization mode {mode!r}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "dtype": self.dtype,
            "scale_mode": self.scale_mode,
            "scale_granularity": self.scale_granularity,
            "value_domain": self.value_domain,
            "observer": self.observer,
            "qmin": self.qmin,
            "qmax": self.qmax,
            "packing": self.packing,
            "algorithm": self.algorithm,
            "transform": self.transform,
            "residual_dtype": self.residual_dtype,
            "window_size": self.window_size,
            "top_ratio": self.top_ratio,
            "staging_size": self.staging_size,
        }

    @property
    def precision_format(self) -> PrecisionFormatSpec:
        return resolve_precision_format(self.dtype)

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> KvCacheQuantizationSpec:
        if not isinstance(payload, Mapping):
            raise XQTConfigError(
                "KvCacheQuantizationSpec.from_dict expects a mapping; "
                f"got {type(payload).__name__}"
            )
        try:
            return cls(
                dtype=str(payload["dtype"]),
                scale_mode=str(payload["scale_mode"]),
                scale_granularity=str(payload["scale_granularity"]),
                value_domain=str(payload.get("value_domain", "projection_output")),
                observer=(None if payload.get("observer") is None else str(payload["observer"])),
                qmin=None if payload.get("qmin") is None else int(payload["qmin"]),
                qmax=None if payload.get("qmax") is None else int(payload["qmax"]),
                packing=None if payload.get("packing") is None else str(payload["packing"]),
                algorithm=str(payload.get("algorithm", "symmetric")),
                transform=str(payload.get("transform", "none")),
                residual_dtype=(
                    None if payload.get("residual_dtype") is None else str(payload["residual_dtype"])
                ),
                window_size=(
                    None if payload.get("window_size") is None else int(payload["window_size"])
                ),
                top_ratio=(None if payload.get("top_ratio") is None else float(payload["top_ratio"])),
                staging_size=(
                    None if payload.get("staging_size") is None else int(payload["staging_size"])
                ),
                schema_version=int(
                    payload.get("schema_version", KV_CACHE_QUANTIZATION_SCHEMA_VERSION)
                ),
            )
        except KeyError as exc:
            raise XQTConfigError(
                f"KvCacheQuantizationSpec missing required field: {exc.args[0]}"
            ) from exc


__all__ = [
    "KV_CACHE_QUANTIZATION_SCHEMA_VERSION",
    "KvCacheQuantizationSpec",
]
