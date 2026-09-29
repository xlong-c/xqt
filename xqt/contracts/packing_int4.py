"""Canonical low-bit code packing helpers shared by quant and runtime."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from .precision_format import PackingFormatSpec, resolve_precision_format


def _packing_for_format(format_name: str) -> PackingFormatSpec:
    spec = resolve_precision_format(format_name)
    if spec.packing is None:
        raise ValueError(f"precision format {spec.name!r} has no canonical sub-byte packing")
    return spec.packing


def encode_integer_codes(values: torch.Tensor, *, format_name: str) -> torch.Tensor:
    """Map logical integer values to the unsigned codes used by a format."""

    if not isinstance(values, torch.Tensor) or values.ndim == 0:
        raise TypeError("values must be a tensor with at least one dimension")
    if values.dtype == torch.bool or values.is_floating_point() or values.is_complex():
        raise TypeError("integer values must use an integer tensor dtype")
    spec = resolve_precision_format(format_name)
    if spec.family != "integer" or spec.bits is None:
        raise ValueError(f"precision format {spec.name!r} is not an integer format")
    if spec.bits > 63:
        raise ValueError(f"integer code mapping supports at most 63 bits, got {spec.bits}")
    value_range = spec.integer_range
    if value_range is None:
        raise ValueError(f"precision format {spec.name!r} does not declare an integer range")
    integer_values = values.to(torch.int64)
    minimum, maximum = value_range
    if bool(((integer_values < minimum) | (integer_values > maximum)).any()):
        raise ValueError(f"{spec.name} values must lie in [{minimum}, {maximum}]")
    encoding = spec.packing.value_encoding if spec.packing is not None else spec.encoding
    mask = (1 << spec.bits) - 1
    if encoding == "twos_complement":
        codes = integer_values & mask
    elif encoding == "offset_binary":
        codes = integer_values - minimum
    elif encoding == "unsigned_binary":
        codes = integer_values
    else:
        raise ValueError(
            f"integer encoding {encoding!r} for {spec.name!r} has no canonical value mapper"
        )
    return codes.to(torch.uint8 if spec.bits <= 8 else torch.int64)


def decode_integer_codes(codes: torch.Tensor, *, format_name: str) -> torch.Tensor:
    """Map unsigned integer codes back to logical integer values."""

    if not isinstance(codes, torch.Tensor) or codes.ndim == 0:
        raise TypeError("codes must be a tensor with at least one dimension")
    if codes.dtype == torch.bool or codes.is_floating_point() or codes.is_complex():
        raise TypeError("codes must use an integer tensor dtype")
    spec = resolve_precision_format(format_name)
    if spec.family != "integer" or spec.bits is None:
        raise ValueError(f"precision format {spec.name!r} is not an integer format")
    if spec.bits > 63:
        raise ValueError(f"integer code mapping supports at most 63 bits, got {spec.bits}")
    code_values = codes.to(torch.int64)
    mask = (1 << spec.bits) - 1
    if bool(((code_values < 0) | (code_values > mask)).any()):
        raise ValueError(f"{spec.name} codes must lie in [0, {mask}]")
    encoding = spec.packing.value_encoding if spec.packing is not None else spec.encoding
    if encoding == "twos_complement":
        sign_bit = 1 << (spec.bits - 1)
        values = (code_values ^ sign_bit) - sign_bit
    elif encoding == "offset_binary":
        value_range = spec.integer_range
        if value_range is None:
            raise ValueError(f"precision format {spec.name!r} does not declare an integer range")
        values = code_values + value_range[0]
    elif encoding == "unsigned_binary":
        values = code_values
    else:
        raise ValueError(
            f"integer encoding {encoding!r} for {spec.name!r} has no canonical value mapper"
        )
    if spec.signed:
        if spec.bits <= 8:
            dtype = torch.int8
        elif spec.bits <= 16:
            dtype = torch.int16
        elif spec.bits <= 32:
            dtype = torch.int32
        else:
            dtype = torch.int64
    else:
        dtype = torch.uint8 if spec.bits <= 8 else torch.int64
    return values.to(dtype)


def pack_subbyte_codes(codes: torch.Tensor, *, format_name: str) -> torch.Tensor:
    """Pack already-encoded unsigned codes using a format's canonical bit order."""

    if not isinstance(codes, torch.Tensor) or codes.ndim == 0:
        raise TypeError("codes must be a tensor with at least one dimension")
    if codes.dtype == torch.bool or codes.is_floating_point() or codes.is_complex():
        raise TypeError("codes must use an integer tensor dtype")
    packing = _packing_for_format(format_name)
    code_values = codes.to(torch.int64)
    max_code = (1 << packing.bits_per_value) - 1
    if bool(((code_values < 0) | (code_values > max_code)).any()):
        raise ValueError(f"codes must lie in [0, {max_code}] for {format_name}")
    if int(code_values.shape[-1]) == 0:
        return torch.empty((*codes.shape[:-1], 0), dtype=torch.uint8, device=codes.device)
    padding = packing.padding_values_for(int(code_values.shape[-1]))
    if padding:
        code_values = F.pad(
            code_values,
            (0, padding),
            value=packing.padding_code,
        )
    unit_count = int(code_values.shape[-1]) // packing.values_per_unit
    units = code_values.reshape(*code_values.shape[:-1], unit_count, packing.values_per_unit)
    unit_bits = packing.bytes_per_unit * 8
    shifts = torch.arange(packing.values_per_unit, dtype=torch.int64, device=units.device)
    shifts *= packing.bits_per_value
    if packing.value_order == "high_first":
        shifts = unit_bits - packing.bits_per_value - shifts
    encoded = (units << shifts).sum(dim=-1)
    packed_bytes = torch.stack(
        tuple((encoded >> (byte * 8)) & 0xFF for byte in range(packing.bytes_per_unit)),
        dim=-1,
    )
    return packed_bytes.reshape(*codes.shape[:-1], -1).to(torch.uint8).contiguous()


def pack_subbyte_values(values: torch.Tensor, *, format_name: str) -> torch.Tensor:
    """Encode and pack signed or unsigned integer values for a sub-byte format."""

    packing = _packing_for_format(format_name)
    spec = resolve_precision_format(format_name)
    if spec.family != "integer":
        raise ValueError(
            f"pack_subbyte_values only maps integer formats; use pack_subbyte_codes for {spec.name!r}"
        )
    if packing.bits_per_value != spec.bits:
        raise ValueError(f"{spec.name} packing width does not match its integer width")
    return pack_subbyte_codes(
        encode_integer_codes(values, format_name=format_name),
        format_name=format_name,
    )


def unpack_subbyte_codes(
    packed: torch.Tensor,
    logical_values: int,
    *,
    format_name: str,
) -> torch.Tensor:
    """Unpack unsigned codes without applying signed or floating interpretation."""

    if not isinstance(packed, torch.Tensor) or packed.ndim == 0:
        raise TypeError("packed must be a tensor with at least one dimension")
    if packed.dtype != torch.uint8:
        raise TypeError("packed sub-byte storage must use torch.uint8")
    if isinstance(logical_values, bool):
        raise ValueError("logical_values must be a non-negative int")
    try:
        count = int(logical_values)
    except (TypeError, ValueError) as exc:
        raise ValueError("logical_values must be a non-negative int") from exc
    if count != logical_values or count < 0:
        raise ValueError("logical_values must be a non-negative int")
    packing = _packing_for_format(format_name)
    capacity = packing.value_capacity_for(int(packed.shape[-1]))
    unit_count = capacity // packing.values_per_unit
    if count > capacity:
        raise ValueError("logical_values exceeds the packed storage capacity")
    byte_units = packed.reshape(
        *packed.shape[:-1], unit_count, packing.bytes_per_unit
    ).to(torch.int64)
    encoded = torch.zeros(byte_units.shape[:-1], dtype=torch.int64, device=packed.device)
    for byte in range(packing.bytes_per_unit):
        encoded |= byte_units[..., byte] << (byte * 8)
    unit_bits = packing.bytes_per_unit * 8
    mask = (1 << packing.bits_per_value) - 1
    shifts = torch.arange(packing.values_per_unit, dtype=torch.int64, device=packed.device)
    shifts *= packing.bits_per_value
    if packing.value_order == "high_first":
        shifts = unit_bits - packing.bits_per_value - shifts
    codes = (encoded.unsqueeze(-1) >> shifts) & mask
    return codes.reshape(*packed.shape[:-1], capacity)[..., :count]


def unpack_subbyte_values(
    packed: torch.Tensor,
    logical_values: int,
    *,
    format_name: str,
) -> torch.Tensor:
    """Unpack and interpret integer values or a registered codebook format."""

    spec = resolve_precision_format(format_name)
    codes = unpack_subbyte_codes(packed, logical_values, format_name=format_name)
    if spec.family == "integer":
        return decode_integer_codes(codes, format_name=format_name)
    if spec.codebook_values is not None:
        if bool((codes.to(torch.int64) >= len(spec.codebook_values)).any()):
            raise ValueError(f"{spec.name} contains a code outside its registered codebook")
        codebook = torch.tensor(spec.codebook_values, dtype=torch.float32, device=codes.device)
        return codebook[codes.to(torch.int64)]
    raise ValueError(f"precision format {spec.name!r} has no canonical value decoder")


def _encode_signed_nibble(values: torch.Tensor) -> torch.Tensor:
    return encode_integer_codes(values, format_name="int4")


def _decode_signed_nibble(values: torch.Tensor) -> torch.Tensor:
    return decode_integer_codes(values, format_name="int4").to(torch.float32)


def _pack_int4(values: torch.Tensor) -> torch.Tensor:
    return pack_subbyte_values(values, format_name="int4")


def _unpack_int4(packed: torch.Tensor, input_features: int) -> torch.Tensor:
    return unpack_subbyte_values(
        packed,
        input_features,
        format_name="int4",
    ).to(torch.float32)


def _safe_positive(value: torch.Tensor, *, eps: float = 1e-6) -> torch.Tensor:
    return torch.clamp(value, min=eps)


def _normalize_group_size(group_size: int, input_features: int) -> int:
    return max(1, min(int(group_size), int(input_features)))


def _pad_weight_for_groups(
    weight: torch.Tensor,
    *,
    input_features: int,
    group_size: int,
) -> tuple[torch.Tensor, int]:
    padded_input_features = (
        (int(input_features) + int(group_size) - 1) // int(group_size)
    ) * int(group_size)
    if padded_input_features != input_features:
        weight = F.pad(weight, (0, padded_input_features - input_features))
    return weight, padded_input_features


def _quantize_grouped_fp4_weight(
    weight: torch.Tensor,
    *,
    group_size: int,
    input_features: int,
    output_features: int,
    group_multiplier: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    weight, padded_input_features = _pad_weight_for_groups(
        weight.detach().to(torch.float32),
        input_features=input_features,
        group_size=group_size,
    )
    grouped_weight = weight.reshape(output_features, -1, group_size)
    max_abs = grouped_weight.abs().amax(dim=2, keepdim=True)
    scale = torch.where(max_abs > 0, max_abs / 7.0, torch.ones_like(max_abs))
    if group_multiplier is not None:
        multiplier = group_multiplier.to(device=scale.device, dtype=scale.dtype)
        if multiplier.ndim == 2:
            multiplier = multiplier.unsqueeze(-1)
        scale = scale * _safe_positive(multiplier)
    quantized = torch.clamp(
        torch.round(grouped_weight / scale),
        min=-8,
        max=7,
    ).to(torch.int8)
    packed_weight = _pack_int4(
        quantized.reshape(output_features, padded_input_features)
    )
    return packed_weight, scale, padded_input_features


def _pack_int2(values: torch.Tensor) -> torch.Tensor:
    """Pack signed INT2 values in [-2, 1] into uint8."""
    return pack_subbyte_values(values, format_name="int2")


def _unpack_int2(packed: torch.Tensor, logical_k: int) -> torch.Tensor:
    """Decode canonical INT2 storage back to signed float32 values in [-2, 1]."""
    return unpack_subbyte_values(packed, logical_k, format_name="int2").to(torch.float32)


def _pack_int3(values: torch.Tensor) -> torch.Tensor:
    """Pack signed INT3 values in [-4, 3] with 8 codes per 3 bytes."""
    return pack_subbyte_values(values, format_name="int3")


def _unpack_int3(packed: torch.Tensor, logical_k: int) -> torch.Tensor:
    """Decode canonical INT3 storage back to signed float32 values in [-4, 3]."""
    return unpack_subbyte_values(packed, logical_k, format_name="int3").to(torch.float32)


__all__ = [
    "_encode_signed_nibble",
    "_decode_signed_nibble",
    "_pack_int4",
    "_unpack_int4",
    "_pack_int3",
    "_unpack_int3",
    "_pack_int2",
    "_unpack_int2",
    "decode_integer_codes",
    "encode_integer_codes",
    "pack_subbyte_codes",
    "pack_subbyte_values",
    "unpack_subbyte_codes",
    "unpack_subbyte_values",
    "_safe_positive",
    "_normalize_group_size",
    "_pad_weight_for_groups",
    "_quantize_grouped_fp4_weight",
]
