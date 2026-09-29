"""Shared numeric-format and sub-byte encoding contracts.

Numeric formats describe value encodings and format-implied scale metadata.
They do not describe which quantizers, runtimes, or kernels can execute them;
those capabilities remain owned by their respective components.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from typing import Any, Iterable, Mapping


@dataclass(frozen=True, slots=True)
class PackingFormatSpec:
    """One canonical code-packing unit, independent of matrix/backend layout."""

    bits_per_value: int
    values_per_unit: int
    bytes_per_unit: int
    value_encoding: str
    value_order: str = "low_first"
    padding_code: int = 0

    def __post_init__(self) -> None:
        for name in ("bits_per_value", "values_per_unit", "bytes_per_unit"):
            value = _normalize_count(getattr(self, name), name=name)
            if value <= 0:
                raise ValueError(f"PackingFormatSpec.{name} must be a positive int")
            object.__setattr__(self, name, value)
        if self.bits_per_value > 8 or self.bytes_per_unit > 8:
            raise ValueError("canonical code packing supports at most 8 bits per value and 64-bit units")
        if self.bits_per_value * self.values_per_unit != self.bytes_per_unit * 8:
            raise ValueError("packing unit must contain exactly bits_per_value * values_per_unit bits")
        if not str(self.value_encoding).strip():
            raise ValueError("PackingFormatSpec.value_encoding must be non-empty")
        if self.value_order not in {"low_first", "high_first"}:
            raise ValueError("PackingFormatSpec.value_order must be low_first or high_first")
        padding_code = _normalize_count(self.padding_code, name="padding_code")
        if padding_code >= (1 << self.bits_per_value):
            raise ValueError("PackingFormatSpec.padding_code must fit bits_per_value")
        object.__setattr__(self, "value_encoding", str(self.value_encoding).strip().lower())
        object.__setattr__(self, "padding_code", padding_code)

    def storage_bytes_for(self, value_count: int) -> int:
        """Return canonical byte count for a final-axis value count."""

        count = _normalize_count(value_count, name="value_count")
        units = (count + self.values_per_unit - 1) // self.values_per_unit
        return units * self.bytes_per_unit

    def value_capacity_for(self, storage_bytes: int) -> int:
        """Return value capacity, rejecting partial canonical packing units."""

        count = _normalize_count(storage_bytes, name="storage_bytes")
        if count % self.bytes_per_unit:
            raise ValueError("storage_bytes must contain whole packing units")
        return (count // self.bytes_per_unit) * self.values_per_unit

    def padding_values_for(self, value_count: int) -> int:
        """Return the number of padding codes needed for canonical packing."""

        count = _normalize_count(value_count, name="value_count")
        return self.value_capacity_for(self.storage_bytes_for(count)) - count

    def to_dict(self) -> dict[str, object]:
        return {
            "bits_per_value": self.bits_per_value,
            "values_per_unit": self.values_per_unit,
            "bytes_per_unit": self.bytes_per_unit,
            "value_encoding": self.value_encoding,
            "value_order": self.value_order,
            "padding_code": self.padding_code,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> PackingFormatSpec:
        if not isinstance(payload, Mapping):
            raise TypeError("PackingFormatSpec.from_dict expects a mapping")
        return cls(**{key: value for key, value in payload.items() if key in cls.__dataclass_fields__})


def _normalize_count(value: int, *, name: str) -> int:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a non-negative int")
    try:
        count = int(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be a non-negative int") from exc
    if count < 0 or count != value:
        raise ValueError(f"{name} must be a non-negative int")
    return count


@dataclass(frozen=True, slots=True)
class ScaleFormatSpec:
    """Format-implied scale encoding; actual shape remains quantizer metadata."""

    dtype: str
    storage_dtype: str
    granularity: str
    block_size: int | None = None
    global_scale_dtype: str | None = None

    def __post_init__(self) -> None:
        for name in ("dtype", "storage_dtype", "granularity"):
            value = str(getattr(self, name)).strip().lower()
            if not value:
                raise ValueError(f"ScaleFormatSpec.{name} must be non-empty")
            object.__setattr__(self, name, value)
        if self.block_size is not None:
            block_size = _normalize_count(self.block_size, name="block_size")
            if block_size <= 0:
                raise ValueError("ScaleFormatSpec.block_size must be a positive int")
            object.__setattr__(self, "block_size", block_size)
        if (self.granularity == "blockwise") != (self.block_size is not None):
            raise ValueError("blockwise scale formats require block_size, other granularities must omit it")
        if self.global_scale_dtype is not None:
            value = str(self.global_scale_dtype).strip().lower()
            if not value:
                raise ValueError("ScaleFormatSpec.global_scale_dtype must be non-empty")
            object.__setattr__(self, "global_scale_dtype", value)

    def to_dict(self) -> dict[str, object]:
        return {
            "dtype": self.dtype,
            "storage_dtype": self.storage_dtype,
            "granularity": self.granularity,
            "block_size": self.block_size,
            "global_scale_dtype": self.global_scale_dtype,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> ScaleFormatSpec:
        if not isinstance(payload, Mapping):
            raise TypeError("ScaleFormatSpec.from_dict expects a mapping")
        return cls(**{key: value for key, value in payload.items() if key in cls.__dataclass_fields__})


@dataclass(frozen=True, slots=True)
class PrecisionFormatSpec:
    """Stable description of a scalar encoding and its canonical code form."""

    name: str
    family: str
    bits: int | None
    encoding: str
    storage_dtype: str
    signed: bool | None = None
    exponent_bits: int | None = None
    mantissa_bits: int | None = None
    max_finite: float | None = None
    scale: ScaleFormatSpec | None = None
    packing: PackingFormatSpec | None = None
    requires_weight_scale: bool = False
    supports_activation_scale: bool = False
    quant_scheme_supported: bool = False
    supports_zero_point: bool = False
    codebook_values: tuple[float, ...] | None = None
    logical_dtype: str | None = None
    nan_encoding: str | None = None
    infinity_encoding: str | None = None

    def __post_init__(self) -> None:
        name = str(self.name).strip().lower()
        family = str(self.family).strip().lower()
        encoding = str(self.encoding).strip().lower()
        storage_dtype = str(self.storage_dtype).strip().lower()
        if not name or not encoding or not storage_dtype:
            raise ValueError("precision format name, encoding, and storage_dtype must be non-empty")
        if family not in {"integer", "float", "microscaled_float", "codebook", "none"}:
            raise ValueError(f"unsupported precision format family {family!r}")
        bits = self.bits
        if bits is not None:
            bits = _normalize_count(bits, name="bits")
            if bits <= 0:
                raise ValueError("PrecisionFormatSpec.bits must be a positive int or None")
        if family == "none" and bits is not None:
            raise ValueError("none precision format must not declare bits")
        if family in {"integer", "float", "microscaled_float"} and bits is None:
            raise ValueError(f"{family} precision formats must declare bits")
        if family == "integer" and self.signed is None:
            raise ValueError("integer precision formats must declare signed")
        if self.signed is not None and not isinstance(self.signed, bool):
            raise TypeError("PrecisionFormatSpec.signed must be bool or None")
        if family != "integer" and self.signed is False:
            raise ValueError("only integer precision formats may be unsigned")
        exponent_bits = self.exponent_bits
        mantissa_bits = self.mantissa_bits
        for field_name in ("exponent_bits", "mantissa_bits"):
            value = getattr(self, field_name)
            if value is not None:
                value = _normalize_count(value, name=field_name)
                object.__setattr__(self, field_name, value)
                if field_name == "exponent_bits":
                    exponent_bits = value
                else:
                    mantissa_bits = value
        if (exponent_bits is None) != (mantissa_bits is None):
            raise ValueError("exponent_bits and mantissa_bits must be declared together")
        if exponent_bits is not None and mantissa_bits is not None:
            if family not in {"float", "microscaled_float"}:
                raise ValueError("only floating precision formats may declare exponent/mantissa bits")
            if 1 + exponent_bits + mantissa_bits != bits:
                raise ValueError("sign, exponent, and mantissa bits must match format width")
        if family == "integer":
            if encoding == "twos_complement" and not self.signed:
                raise ValueError("twos_complement integer formats must be signed")
            if encoding == "unsigned_binary" and self.signed:
                raise ValueError("unsigned_binary integer formats must be unsigned")
        if self.max_finite is not None:
            value = float(self.max_finite)
            if not isfinite(value) or value <= 0:
                raise ValueError("PrecisionFormatSpec.max_finite must be positive")
            object.__setattr__(self, "max_finite", value)
        if self.codebook_values is not None:
            values = tuple(float(value) for value in self.codebook_values)
            if not values or any(not isfinite(value) for value in values):
                raise ValueError("PrecisionFormatSpec.codebook_values must be non-empty and finite")
            if bits is not None and len(values) > (1 << bits):
                raise ValueError("codebook_values exceed the format's code capacity")
            object.__setattr__(self, "codebook_values", values)
        if self.logical_dtype is not None:
            logical_dtype = str(self.logical_dtype).strip().lower()
            if not logical_dtype:
                raise ValueError("PrecisionFormatSpec.logical_dtype must be non-empty or None")
            object.__setattr__(self, "logical_dtype", logical_dtype)
        special_encodings: list[str | None] = []
        for field_name in ("nan_encoding", "infinity_encoding"):
            value = getattr(self, field_name)
            if value is not None:
                value = str(value).strip().lower()
                if not value:
                    raise ValueError(
                        f"PrecisionFormatSpec.{field_name} must be non-empty or None"
                    )
                if family not in {"float", "microscaled_float"}:
                    raise ValueError(f"only floating formats may declare {field_name}")
                object.__setattr__(self, field_name, value)
            special_encodings.append(value)
        if (special_encodings[0] is None) != (special_encodings[1] is None):
            raise ValueError("nan_encoding and infinity_encoding must be declared together")
        for bool_field_name in (
            "requires_weight_scale",
            "supports_activation_scale",
            "quant_scheme_supported",
            "supports_zero_point",
        ):
            if not isinstance(getattr(self, bool_field_name), bool):
                raise TypeError(f"PrecisionFormatSpec.{bool_field_name} must be bool")
        if self.packing is not None and bits is not None and self.packing.bits_per_value != bits:
            raise ValueError("packing width must match precision format width")
        if self.packing is not None and storage_dtype != "uint8":
            raise ValueError("canonical sub-byte packing requires uint8 storage")
        object.__setattr__(self, "name", name)
        object.__setattr__(self, "family", family)
        object.__setattr__(self, "encoding", encoding)
        object.__setattr__(self, "storage_dtype", storage_dtype)
        object.__setattr__(self, "bits", bits)

    @property
    def is_subbyte(self) -> bool:
        return self.bits is not None and self.bits < 8

    @property
    def is_float(self) -> bool:
        return self.family in {"float", "microscaled_float"}

    @property
    def integer_range(self) -> tuple[int, int] | None:
        if self.family != "integer" or self.bits is None:
            return None
        if self.signed:
            return -(1 << (self.bits - 1)), (1 << (self.bits - 1)) - 1
        return 0, (1 << self.bits) - 1

    def storage_bytes_for(self, value_count: int) -> int:
        """Return canonical storage bytes when the format defines its layout."""

        count = _normalize_count(value_count, name="value_count")
        if self.packing is not None:
            return self.packing.storage_bytes_for(count)
        if self.bits is None or self.bits % 8:
            raise ValueError(
                f"{self.name} has no byte-aligned width or canonical packing descriptor"
            )
        return count * (self.bits // 8)

    def padding_values_for(self, value_count: int) -> int:
        """Return canonical padding count, or reject formats with no packing rule."""

        _normalize_count(value_count, name="value_count")
        if self.packing is not None:
            return self.packing.padding_values_for(count)
        if self.bits is None or self.bits % 8:
            raise ValueError(
                f"{self.name} has no byte-aligned width or canonical packing descriptor"
            )
        return 0

    def to_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "family": self.family,
            "bits": self.bits,
            "encoding": self.encoding,
            "storage_dtype": self.storage_dtype,
            "signed": self.signed,
            "exponent_bits": self.exponent_bits,
            "mantissa_bits": self.mantissa_bits,
            "max_finite": self.max_finite,
            "scale": None if self.scale is None else self.scale.to_dict(),
            "packing": None if self.packing is None else self.packing.to_dict(),
            "requires_weight_scale": self.requires_weight_scale,
            "supports_activation_scale": self.supports_activation_scale,
            "quant_scheme_supported": self.quant_scheme_supported,
            "supports_zero_point": self.supports_zero_point,
            "codebook_values": None if self.codebook_values is None else list(self.codebook_values),
            "logical_dtype": self.logical_dtype,
            "nan_encoding": self.nan_encoding,
            "infinity_encoding": self.infinity_encoding,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> PrecisionFormatSpec:
        if not isinstance(payload, Mapping):
            raise TypeError("PrecisionFormatSpec.from_dict expects a mapping")
        values = {key: value for key, value in payload.items() if key in cls.__dataclass_fields__}
        scale = values.get("scale")
        packing = values.get("packing")
        if isinstance(scale, Mapping):
            values["scale"] = ScaleFormatSpec.from_dict(scale)
        if isinstance(packing, Mapping):
            values["packing"] = PackingFormatSpec.from_dict(packing)
        if values.get("codebook_values") is not None:
            values["codebook_values"] = tuple(values["codebook_values"])
        return cls(**values)


class PrecisionFormatRegistry:
    """Process-local registry that lets component packages add numeric formats."""

    def __init__(self) -> None:
        self._formats: dict[str, PrecisionFormatSpec] = {}
        self._aliases: dict[str, str] = {}

    def register(
        self,
        spec: PrecisionFormatSpec,
        *,
        aliases: Iterable[str] = (),
    ) -> PrecisionFormatSpec:
        if not isinstance(spec, PrecisionFormatSpec):
            raise TypeError("register expects a PrecisionFormatSpec")
        if spec.name in self._formats or spec.name in self._aliases:
            raise ValueError(f"precision format {spec.name!r} is already registered")
        normalized_aliases = tuple(str(alias).strip().lower() for alias in aliases)
        if any(not alias for alias in normalized_aliases):
            raise ValueError("precision format aliases must be non-empty")
        if len(set(normalized_aliases)) != len(normalized_aliases):
            raise ValueError(f"precision format {spec.name!r} contains duplicate aliases")
        if spec.name in normalized_aliases:
            raise ValueError("a precision format name cannot also be registered as its alias")
        for alias in normalized_aliases:
            if alias in self._formats or alias in self._aliases:
                raise ValueError(f"precision format alias {alias!r} is already registered")
        self._formats[spec.name] = spec
        self._aliases.update({alias: spec.name for alias in normalized_aliases})
        return spec

    def resolve(self, value: str, *, allow_none: bool = False) -> PrecisionFormatSpec:
        name = str(value).strip().lower()
        canonical = self._aliases.get(name, name)
        try:
            spec = self._formats[canonical]
        except KeyError as exc:
            allowed = ", ".join(self.names())
            raise ValueError(f"unsupported precision format {value!r}; registered: {allowed}") from exc
        if spec.family == "none" and not allow_none:
            raise ValueError("precision format 'none' is only valid for optional tensor roles")
        return spec

    def names(self) -> tuple[str, ...]:
        return tuple(sorted(self._formats))


PRECISION_FORMATS = PrecisionFormatRegistry()
_FP4_E2M1_CODE_VALUES = (
    0.0,
    0.5,
    1.0,
    1.5,
    2.0,
    3.0,
    4.0,
    6.0,
    -0.0,
    -0.5,
    -1.0,
    -1.5,
    -2.0,
    -3.0,
    -4.0,
    -6.0,
)


def _register_builtin(spec: PrecisionFormatSpec, *aliases: str) -> None:
    PRECISION_FORMATS.register(spec, aliases=aliases)


_register_builtin(PrecisionFormatSpec("none", "none", None, "none", "none"))
_register_builtin(
    PrecisionFormatSpec(
        "fp16", "float", 16, "binary16", "float16", True, 5, 10, 65504.0
    ),
    "float16",
    "half",
    "torch.float16",
)
_register_builtin(
    PrecisionFormatSpec(
        "bf16", "float", 16, "bfloat16", "bfloat16", True, 8, 7, 3.3895313892515355e38
    ),
    "bfloat16",
    "torch.bfloat16",
)
_register_builtin(
    PrecisionFormatSpec(
        "fp32", "float", 32, "binary32", "float32", True, 8, 23, 3.4028234663852886e38
    ),
    "float32",
    "float",
    "torch.float32",
)
_register_builtin(
    PrecisionFormatSpec(
        "int32", "integer", 32, "twos_complement", "int32", True, supports_zero_point=True
    )
)
_register_builtin(
    PrecisionFormatSpec(
        "int8",
        "integer",
        8,
        "twos_complement",
        "int8",
        True,
        requires_weight_scale=True,
        supports_activation_scale=True,
        quant_scheme_supported=True,
        supports_zero_point=True,
    )
)
_register_builtin(
    PrecisionFormatSpec(
        "uint8",
        "integer",
        8,
        "unsigned_binary",
        "uint8",
        False,
        requires_weight_scale=True,
        supports_activation_scale=True,
        supports_zero_point=True,
    ),
    "unsigned_int8",
    "u8",
)
_register_builtin(
    PrecisionFormatSpec(
        "int4",
        "integer",
        4,
        "twos_complement",
        "uint8",
        True,
        packing=PackingFormatSpec(4, 2, 1, "twos_complement"),
        requires_weight_scale=True,
        quant_scheme_supported=True,
        supports_zero_point=True,
    )
)
_register_builtin(
    PrecisionFormatSpec(
        "uint4",
        "integer",
        4,
        "unsigned_binary",
        "uint8",
        False,
        packing=PackingFormatSpec(4, 2, 1, "unsigned_binary"),
        requires_weight_scale=True,
        supports_zero_point=True,
    ),
    "unsigned_int4",
    "u4",
)
_register_builtin(
    PrecisionFormatSpec(
        "int3",
        "integer",
        3,
        "offset_binary",
        "uint8",
        True,
        packing=PackingFormatSpec(3, 8, 3, "offset_binary", padding_code=4),
        requires_weight_scale=True,
        supports_zero_point=True,
    )
)
_register_builtin(
    PrecisionFormatSpec(
        "int2",
        "integer",
        2,
        "offset_binary",
        "uint8",
        True,
        packing=PackingFormatSpec(2, 4, 1, "offset_binary", padding_code=2),
        requires_weight_scale=True,
        supports_zero_point=True,
    )
)
_register_builtin(
    PrecisionFormatSpec(
        "fp8_e4m3", "float", 8, "e4m3fn", "uint8", True, 4, 3, 448.0,
        requires_weight_scale=True,
        supports_activation_scale=True,
        quant_scheme_supported=True,
        logical_dtype="float8_e4m3fn",
        nan_encoding="canonical_nan",
        infinity_encoding="not_representable",
    ),
    "float8_e4m3fn",
    "torch.float8_e4m3fn",
)
_register_builtin(
    PrecisionFormatSpec(
        "fp8_e5m2", "float", 8, "e5m2", "uint8", True, 5, 2, 57344.0,
        requires_weight_scale=True,
        supports_activation_scale=True,
        quant_scheme_supported=True,
        logical_dtype="float8_e5m2",
        nan_encoding="ieee_nan",
        infinity_encoding="ieee_inf",
    ),
    "float8_e5m2",
    "torch.float8_e5m2",
)
_register_builtin(
    PrecisionFormatSpec(
        "fp4",
        "float",
        4,
        "e2m1",
        "uint8",
        True,
        2,
        1,
        6.0,
        ScaleFormatSpec("fp32", "float32", "groupwise"),
        PackingFormatSpec(4, 2, 1, "fp4_e2m1_code"),
        True,
        False,
        True,
        codebook_values=_FP4_E2M1_CODE_VALUES,
    ),
    "fp4_e2m1",
    "fp4_e2m1fn",
    "fp4e2m1",
)
_register_builtin(
    PrecisionFormatSpec(
        "nvfp4",
        "microscaled_float",
        4,
        "e2m1",
        "uint8",
        True,
        2,
        1,
        6.0,
        ScaleFormatSpec("fp8_e4m3", "float32", "blockwise", 16, "fp32"),
        PackingFormatSpec(4, 2, 1, "fp4_e2m1_code"),
        True,
        False,
        True,
        codebook_values=_FP4_E2M1_CODE_VALUES,
    ),
    "nv_fp4",
    "nv-fp4",
)
_register_builtin(
    PrecisionFormatSpec(
        "mxfp4",
        "microscaled_float",
        4,
        "e2m1",
        "uint8",
        True,
        2,
        1,
        6.0,
        ScaleFormatSpec("e8m0", "uint8", "blockwise", 32),
        PackingFormatSpec(4, 2, 1, "fp4_e2m1_code"),
        True,
        False,
        True,
        codebook_values=_FP4_E2M1_CODE_VALUES,
    )
)
_register_builtin(
    PrecisionFormatSpec(
        "mxfp8",
        "microscaled_float",
        8,
        "e4m3",
        "uint8",
        True,
        4,
        3,
        448.0,
        ScaleFormatSpec("e8m0", "uint8", "blockwise", 32),
        requires_weight_scale=True,
        quant_scheme_supported=True,
    )
)
_register_builtin(
    PrecisionFormatSpec(
        "mxfp6",
        "microscaled_float",
        6,
        "mxfp6",
        "uint8",
        True,
        scale=ScaleFormatSpec("e8m0", "uint8", "blockwise", 32),
        requires_weight_scale=True,
        quant_scheme_supported=True,
    )
)
_register_builtin(
    PrecisionFormatSpec("codebook", "codebook", None, "codebook_index", "uint8", requires_weight_scale=True)
)


def resolve_precision_format(value: str, *, allow_none: bool = False) -> PrecisionFormatSpec:
    """Resolve a canonical format name or registered alias."""

    return PRECISION_FORMATS.resolve(value, allow_none=allow_none)


def normalize_precision_format(value: str, *, allow_none: bool = False) -> str:
    return resolve_precision_format(value, allow_none=allow_none).name


def register_precision_format(
    spec: PrecisionFormatSpec,
    *,
    aliases: Iterable[str] = (),
) -> PrecisionFormatSpec:
    """Register a component or vendor format before constructing its contracts."""

    return PRECISION_FORMATS.register(spec, aliases=aliases)


__all__ = [
    "PRECISION_FORMATS",
    "PackingFormatSpec",
    "PrecisionFormatRegistry",
    "PrecisionFormatSpec",
    "ScaleFormatSpec",
    "normalize_precision_format",
    "register_precision_format",
    "resolve_precision_format",
]
