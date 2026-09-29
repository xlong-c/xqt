"""Canonical MXFP4/MXFP8 value and E8M0 scale encodings."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final

import torch

from .precision_format import resolve_precision_format

MXFP_BLOCK_SIZE: Final[int] = 32
_E2M1_SPEC: Final = resolve_precision_format("mxfp4")
if _E2M1_SPEC.codebook_values is None or _E2M1_SPEC.max_finite is None:
    raise RuntimeError("MXFP4 registry entry is missing its E2M1 codebook or range")
_E2M1_MAGNITUDES: Final[tuple[float, ...]] = tuple(
    sorted({abs(value) for value in _E2M1_SPEC.codebook_values})
)
_E2M1_THRESHOLDS: Final[tuple[float, ...]] = tuple(
    (lower + upper) / 2.0
    for lower, upper in zip(_E2M1_MAGNITUDES, _E2M1_MAGNITUDES[1:])
)
_E4M3_POSITIVE_VALUES: Final[tuple[float, ...]] = tuple(
    (mantissa / 512.0)
    if exponent == 0
    else ((1.0 + mantissa / 8.0) * (2.0 ** (exponent - 7)))
    if exponent < 15
    else ((1.0 + mantissa / 8.0) * 256.0)
    for code in range(127)
    for exponent, mantissa in ((code >> 3, code & 0x7),)
)
if _E4M3_POSITIVE_VALUES[-1] != 448.0:
    raise RuntimeError("E4M3FN lookup table must end at its maximum finite value")


def _format_name(value: str) -> str:
    spec = resolve_precision_format(value)
    if spec.name not in {"mxfp4", "mxfp8"}:
        raise ValueError(f"standard MXFP packing supports mxfp4/mxfp8, got {value!r}")
    return spec.name


def _require_uint8(tensor: torch.Tensor, *, name: str) -> None:
    if not isinstance(tensor, torch.Tensor) or tensor.dtype != torch.uint8:
        raise TypeError(f"{name} must use canonical uint8 byte storage")


def encode_e8m0_scale(scale: torch.Tensor) -> torch.Tensor:
    """Encode positive scale values as E8M0 exponent bytes.

    E8M0 has no zero value: byte 0 represents 2**-127 and byte 254
    represents 2**127. Byte 255 is reserved for NaN.
    """

    values = scale.to(torch.float32)
    if not bool(torch.isfinite(values).all()) or bool((values < 0).any()):
        raise ValueError("E8M0 scales must be finite and non-negative")
    minimum = torch.tensor(2.0**-127, device=values.device, dtype=values.dtype)
    safe = values.clamp_min(minimum)
    mantissa, exponent = torch.frexp(safe)
    rounded_exponent = torch.where(mantissa == 0.5, exponent - 1, exponent)
    encoded_exponent = torch.where(
        rounded_exponent < -127,
        torch.full_like(rounded_exponent, -127),
        rounded_exponent,
    ).clamp(max=127)
    return (encoded_exponent + 127).to(torch.uint8).contiguous()


def decode_e8m0_scale(encoded: torch.Tensor) -> torch.Tensor:
    """Decode canonical E8M0 exponent bytes to float32 scale values."""

    _require_uint8(encoded, name="E8M0 scale")
    exponents = encoded.to(torch.int16) - 127
    values = torch.exp2(exponents.to(torch.float32))
    return torch.where(encoded == 255, torch.full_like(values, torch.nan), values)


def encode_mxfp4_values(values: torch.Tensor) -> torch.Tensor:
    """Encode values to E2M1 nibbles with round-to-nearest, ties-to-even."""

    source = values.to(torch.float32)
    if not bool(torch.isfinite(source).all()):
        raise ValueError("E2M1 encoding requires finite values")
    magnitude = source.abs().clamp_max(float(_E2M1_SPEC.max_finite))
    codes = torch.zeros_like(magnitude, dtype=torch.uint8)
    for lower_code, threshold in enumerate(_E2M1_THRESHOLDS):
        upper_wins_tie = (lower_code & 1) == 1
        crossed = magnitude >= threshold if upper_wins_tie else magnitude > threshold
        codes = codes + crossed.to(torch.uint8)
    return codes | (torch.signbit(source).to(torch.uint8) << 3)


def decode_mxfp4_values(codes: torch.Tensor) -> torch.Tensor:
    """Decode E2M1 nibbles to float32 values."""

    if codes.dtype != torch.uint8:
        raise TypeError("E2M1 codes must use uint8 storage")
    if bool((codes > 15).any()):
        raise ValueError("E2M1 codes must fit in four bits")
    codebook = torch.tensor(
        (*_E2M1_MAGNITUDES, *(-value for value in _E2M1_MAGNITUDES)),
        device=codes.device,
        dtype=torch.float32,
    )
    return codebook[codes.to(torch.long)]


def pack_mxfp4_codes(codes: torch.Tensor) -> torch.Tensor:
    """Pack adjacent E2M1 values, even K in the low nibble."""

    if codes.ndim != 2 or codes.shape[1] % 2:
        raise ValueError("MXFP4 codes must be rank-2 with an even trailing dimension")
    if codes.dtype != torch.uint8 or bool((codes > 15).any()):
        raise ValueError("MXFP4 codes must be uint8 values in [0, 15]")
    return (codes[:, 0::2] | (codes[:, 1::2] << 4)).contiguous()


def unpack_mxfp4_codes(packed: torch.Tensor, *, padded_k: int) -> torch.Tensor:
    _require_uint8(packed, name="MXFP4 packed weight")
    if packed.ndim != 2 or int(padded_k) != int(packed.shape[1]) * 2:
        raise ValueError("MXFP4 packed weight shape does not match padded_k")
    low = packed & 0x0F
    high = (packed >> 4) & 0x0F
    return torch.stack((low, high), dim=-1).reshape(packed.shape[0], int(padded_k))


def _e4m3_table(device: torch.device) -> torch.Tensor:
    return torch.tensor(_E4M3_POSITIVE_VALUES, device=device, dtype=torch.float32)


def encode_mxfp8_values(values: torch.Tensor) -> torch.Tensor:
    """Encode values to E4M3FN bytes with round-to-nearest, ties-to-even."""

    source = values.to(torch.float32)
    if not bool(torch.isfinite(source).all()):
        raise ValueError("E4M3FN encoding requires finite values")
    max_finite = resolve_precision_format("mxfp8").max_finite
    if max_finite is None:
        raise RuntimeError("MXFP8 registry entry is missing its finite range")
    magnitude = source.abs().clamp_max(float(max_finite)).contiguous()
    table = _e4m3_table(source.device)
    upper_index = torch.searchsorted(table, magnitude).clamp(max=126)
    lower_index = (upper_index - 1).clamp_min(0)
    lower = table[lower_index]
    upper = table[upper_index]
    lower_distance = magnitude - lower
    upper_distance = upper - magnitude
    upper_code = upper_index.to(torch.uint8)
    upper_wins_tie = (upper_code & 1) == 0
    choose_upper = (upper_distance < lower_distance) | (
        (upper_distance == lower_distance) & upper_wins_tie
    )
    codes = torch.where(choose_upper, upper_code, lower_index.to(torch.uint8))
    return codes | (torch.signbit(source).to(torch.uint8) << 7)


def decode_mxfp8_values(codes: torch.Tensor) -> torch.Tensor:
    """Decode E4M3FN bytes to float32 values."""

    _require_uint8(codes, name="E4M3FN codes")
    magnitude_code = codes & 0x7F
    table = _e4m3_table(codes.device)
    magnitude = table[magnitude_code.clamp_max(126).long()]
    magnitude = torch.where(
        magnitude_code == 127,
        torch.full_like(magnitude, torch.nan),
        magnitude,
    )
    return torch.where((codes & 0x80) != 0, -magnitude, magnitude)


def _quantize_mxfp(values: torch.Tensor, *, format_name: str) -> MXFPQuantizedTensor:
    canonical_format = _format_name(format_name)
    if values.ndim != 2 or int(values.shape[0]) <= 0 or int(values.shape[1]) <= 0:
        raise ValueError(
            "MXFP weight quantization expects a non-empty rank-2 [N, K] tensor"
        )
    source = values.detach().to(torch.float32)
    if not bool(torch.isfinite(source).all()):
        raise ValueError("MXFP quantization requires finite weights")
    rows, logical_k = (int(source.shape[0]), int(source.shape[1]))
    padded_k = ((logical_k + MXFP_BLOCK_SIZE - 1) // MXFP_BLOCK_SIZE) * MXFP_BLOCK_SIZE
    if padded_k != logical_k:
        source = torch.nn.functional.pad(source, (0, padded_k - logical_k))
    grouped = source.reshape(rows, padded_k // MXFP_BLOCK_SIZE, MXFP_BLOCK_SIZE)
    spec = resolve_precision_format(canonical_format)
    if spec.max_finite is None:
        raise RuntimeError(f"{canonical_format} format has no finite range")
    scale_raw = grouped.abs().amax(dim=-1) / float(spec.max_finite)
    scale_bytes = encode_e8m0_scale(scale_raw)
    scale_values = decode_e8m0_scale(scale_bytes)
    normalized = grouped / scale_values.unsqueeze(-1)
    if canonical_format == "mxfp4":
        codes = encode_mxfp4_values(normalized).reshape(rows, padded_k)
        storage = pack_mxfp4_codes(codes)
    else:
        storage = encode_mxfp8_values(normalized).reshape(rows, padded_k).contiguous()
    return MXFPQuantizedTensor(
        format_name=canonical_format,
        storage=storage,
        scale=scale_bytes,
        logical_shape=(rows, logical_k),
        padded_k=padded_k,
    )


@dataclass(frozen=True, slots=True)
class MXFPQuantizedTensor:
    """Canonical row-major MXFP weight codes and E8M0 scale bytes."""

    format_name: str
    storage: torch.Tensor
    scale: torch.Tensor
    logical_shape: tuple[int, int]
    padded_k: int

    def __post_init__(self) -> None:
        canonical_format = _format_name(self.format_name)
        object.__setattr__(self, "format_name", canonical_format)
        shape = tuple(int(dim) for dim in self.logical_shape)
        if len(shape) != 2 or min(shape) <= 0:
            raise ValueError(
                "MXFP logical_shape must contain positive [N, K] dimensions"
            )
        padded_k = int(self.padded_k)
        if padded_k < shape[1] or padded_k % MXFP_BLOCK_SIZE:
            raise ValueError(
                "MXFP padded_k must cover K and be divisible by block size 32"
            )
        _require_uint8(self.storage, name=f"{canonical_format} storage")
        _require_uint8(self.scale, name="E8M0 scale storage")
        expected_codes = padded_k // 2 if canonical_format == "mxfp4" else padded_k
        expected_scales = (shape[0], padded_k // MXFP_BLOCK_SIZE)
        if tuple(self.storage.shape) != (shape[0], expected_codes):
            raise ValueError(f"{canonical_format} storage shape is not canonical")
        if tuple(self.scale.shape) != expected_scales:
            raise ValueError("E8M0 scale shape must be [N, padded_K / 32]")
        if self.storage.device != self.scale.device:
            raise ValueError("MXFP values and scale bytes must be on the same device")
        object.__setattr__(self, "logical_shape", shape)
        object.__setattr__(self, "padded_k", padded_k)

    @property
    def group_size(self) -> int:
        return MXFP_BLOCK_SIZE

    def dequantize(self, *, dtype: torch.dtype = torch.float32) -> torch.Tensor:
        rows, logical_k = self.logical_shape
        if self.format_name == "mxfp4":
            codes = unpack_mxfp4_codes(self.storage, padded_k=self.padded_k)
            values = decode_mxfp4_values(codes)
        else:
            values = decode_mxfp8_values(self.storage)
        grouped = values.reshape(rows, -1, MXFP_BLOCK_SIZE)
        restored = grouped * decode_e8m0_scale(self.scale).unsqueeze(-1)
        return restored.reshape(rows, self.padded_k)[:, :logical_k].to(dtype)

    def to_metadata_dict(self) -> dict[str, object]:
        spec = resolve_precision_format(self.format_name)
        return {
            "format": self.format_name,
            "format_contract": "standard",
            "value_encoding": spec.encoding,
            "storage_dtype": "uint8",
            "scale_encoding": "e8m0",
            "scale_storage_dtype": "uint8",
            "scale_shape": list(self.scale.shape),
            "logical_shape": list(self.logical_shape),
            "padded_k": self.padded_k,
            "block_size": MXFP_BLOCK_SIZE,
            "packing": "low_nibble_first"
            if self.format_name == "mxfp4"
            else "byte_aligned",
        }


def quantize_mxfp4_reference(values: torch.Tensor) -> MXFPQuantizedTensor:
    return _quantize_mxfp(values, format_name="mxfp4")


def quantize_mxfp8_reference(values: torch.Tensor) -> MXFPQuantizedTensor:
    return _quantize_mxfp(values, format_name="mxfp8")


__all__ = [
    "MXFP_BLOCK_SIZE",
    "MXFPQuantizedTensor",
    "decode_e8m0_scale",
    "decode_mxfp4_values",
    "decode_mxfp8_values",
    "encode_e8m0_scale",
    "encode_mxfp4_values",
    "encode_mxfp8_values",
    "pack_mxfp4_codes",
    "quantize_mxfp4_reference",
    "quantize_mxfp8_reference",
    "unpack_mxfp4_codes",
]
