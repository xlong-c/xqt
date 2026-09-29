from __future__ import annotations

import pytest
import torch

from xqt.contracts.mxfp import (
    decode_e8m0_scale,
    decode_mxfp4_values,
    decode_mxfp8_values,
    encode_e8m0_scale,
    encode_mxfp4_values,
    encode_mxfp8_values,
    pack_mxfp4_codes,
    quantize_mxfp4_reference,
    quantize_mxfp8_reference,
)
from xqt.contracts.precision_format import resolve_precision_format


def test_standard_mxfp_formats_declare_canonical_block_and_value_encodings() -> None:
    mxfp4 = resolve_precision_format("mxfp4")
    mxfp8 = resolve_precision_format("mxfp8")

    assert (mxfp4.encoding, mxfp4.scale.dtype, mxfp4.scale.block_size) == (
        "e2m1",
        "e8m0",
        32,
    )
    assert (mxfp8.encoding, mxfp8.scale.dtype, mxfp8.scale.block_size) == (
        "e4m3",
        "e8m0",
        32,
    )


def test_e2m1_encoder_uses_even_rounding_and_low_nibble_first_packing() -> None:
    values = torch.tensor([[0.0, 0.25, 0.75, 1.5, 2.0, 3.0, 4.0, 6.0]])
    codes = encode_mxfp4_values(values)

    assert codes.tolist() == [[0, 0, 2, 3, 4, 5, 6, 7]]
    assert pack_mxfp4_codes(codes).tolist() == [[0x00, 0x32, 0x54, 0x76]]
    torch.testing.assert_close(
        decode_mxfp4_values(torch.tensor([0, 1, 7, 8, 15], dtype=torch.uint8)),
        torch.tensor([0.0, 0.5, 6.0, -0.0, -6.0]),
    )


def test_e4m3fn_encoder_uses_canonical_byte_codes() -> None:
    values = torch.tensor([[0.0, 0.5, 1.0, 448.0, -1.0]])
    codes = encode_mxfp8_values(values)

    assert codes.tolist() == [[0x00, 0x30, 0x38, 0x7E, 0xB8]]
    torch.testing.assert_close(
        decode_mxfp8_values(codes),
        values,
    )


def test_e8m0_encoder_rounds_scale_up_to_a_power_of_two() -> None:
    encoded = encode_e8m0_scale(torch.tensor([0.0, 0.75, 1.0, 3.1]))

    assert encoded.tolist() == [0, 127, 127, 129]
    torch.testing.assert_close(
        decode_e8m0_scale(encoded),
        torch.tensor([2.0**-127, 1.0, 1.0, 4.0]),
        rtol=0,
        atol=0,
    )


@pytest.mark.parametrize(
    ("quantize", "expected_storage_width"),
    ((quantize_mxfp4_reference, 32), (quantize_mxfp8_reference, 64)),
)
def test_standard_mxfp_quantizers_pad_k_and_emit_e8m0_bytes(
    quantize,
    expected_storage_width: int,
) -> None:
    weight = torch.linspace(-1.0, 1.0, 70, dtype=torch.float32).reshape(2, 35)
    artifact = quantize(weight)

    assert artifact.logical_shape == (2, 35)
    assert artifact.padded_k == 64
    assert artifact.storage.dtype == torch.uint8
    assert artifact.storage.shape == (2, expected_storage_width)
    assert artifact.scale.dtype == torch.uint8
    assert artifact.scale.shape == (2, 2)
    assert artifact.dequantize().shape == weight.shape
    assert torch.isfinite(artifact.dequantize()).all()


@pytest.mark.parametrize("encoder", (encode_mxfp4_values, encode_mxfp8_values))
def test_standard_mxfp_encoders_reject_nonfinite_values(encoder) -> None:
    with pytest.raises(ValueError, match="finite"):
        encoder(torch.tensor([float("nan")]))
