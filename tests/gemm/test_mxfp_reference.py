from __future__ import annotations

import importlib.util

import pytest
import torch

from xqt.core.errors import XQTBackendError
from xqt.contracts.mxfp import quantize_mxfp4_reference, quantize_mxfp8_reference
from xqt.kernels.ops.gemm import (
    EpilogueSpec,
    GemmProblem,
    GemmSpec,
    PackedWeight,
    PackedWeightMetadata,
    QuantSpec,
    default_registry,
    dispatch_gemm,
    select_kernel,
)


@pytest.mark.parametrize(
    ("format_name", "quantize", "packed_bits", "nibble_order", "kernel_name"),
    (
        ("mxfp4", quantize_mxfp4_reference, 4, "low_high", "mxfp4_reference"),
        ("mxfp8", quantize_mxfp8_reference, 8, None, "mxfp8_reference"),
    ),
)
def test_standard_mxfp_storage_uses_registered_reference_gemm(
    format_name: str,
    quantize,
    packed_bits: int,
    nibble_order: str | None,
    kernel_name: str,
) -> None:
    torch.manual_seed(42)
    weight = torch.randn(2, 35)
    artifact = quantize(weight)
    metadata = PackedWeightMetadata(
        logical_shape=artifact.logical_shape,
        storage_layout="xqt_fp4_nk_v1" if format_name == "mxfp4" else "xqt_mxfp8_nk_v1",
        pack_version="v1",
        weight_dtype=format_name,
        padded_k=artifact.padded_k,
        group_size=32,
        packed_bits=packed_bits,
        nibble_order=nibble_order,
        nibble_signed=False,
    )
    packed = PackedWeight(
        qweight=artifact.storage,
        scales=artifact.scale,
        zero_points=None,
        metadata=metadata,
    )
    quant = QuantSpec(
        weight_dtype=format_name,
        activation_dtype="fp32",
        output_dtype="fp32",
        weight_granularity="blockwise",
        group_size=32,
        weight_scale_source="weight_offline",
    )
    spec = GemmSpec(
        problem=GemmProblem(m=3, n=2, k=35),
        quant=quant,
        epilogue=EpilogueSpec(output_dtype="fp32"),
    )
    activation = torch.randn(3, 35)

    candidates = select_kernel(spec, registry=default_registry())
    result = dispatch_gemm(activation, packed, spec=spec)

    assert any(candidate.name == kernel_name for candidate in candidates)
    assert result.report.selected_kernel == kernel_name
    assert result.report.native is False
    torch.testing.assert_close(result.output, activation @ artifact.dequantize().t())


@pytest.mark.parametrize("format_name", ("mxfp4", "mxfp8"))
def test_standard_mxfp_metadata_rejects_a_noncanonical_block_size(
    format_name: str,
) -> None:
    with pytest.raises(ValueError, match="group_size=32"):
        PackedWeightMetadata(
            logical_shape=(2, 35),
            storage_layout=f"xqt_{format_name}_nk_v1",
            pack_version="v1",
            weight_dtype=format_name,
            padded_k=64,
            group_size=16,
            packed_bits=4 if format_name == "mxfp4" else 8,
            nibble_order="low_high" if format_name == "mxfp4" else None,
            nibble_signed=False,
        )


def test_tilelang_mxfp4_reference_decodes_standard_e8m0_artifact() -> None:
    from xqt.kernels.ops._impl.tilelang.gemm import (
        mxfp4_packed_dequant_gemm_epilogue_reference,
    )

    weight = torch.randn(2, 35)
    activation = torch.randn(3, 35)
    artifact = quantize_mxfp4_reference(weight)

    output = mxfp4_packed_dequant_gemm_epilogue_reference(
        activation,
        artifact.storage,
        artifact.scale,
        input_features=35,
        group_size=32,
    )

    torch.testing.assert_close(output, activation @ artifact.dequantize().t())


def test_legacy_mxfp_kernels_reject_standard_scale_bytes() -> None:
    artifact = quantize_mxfp4_reference(torch.randn(2, 32))
    if importlib.util.find_spec("triton") is not None:
        from xqt.kernels.ops._impl.triton.mxfp_gemm import (
            dequantize_mxfp_weight_triton,
        )

        with pytest.raises(XQTBackendError, match="standard MXFP E8M0 scale bytes"):
            dequantize_mxfp_weight_triton(
                artifact.storage,
                artifact.scale,
                precision=4,
                block_size=32,
                cols=32,
            )

    from xqt.kernels.ops._impl.tilelang.gemm import (
        mxfp4_packed_dequant_gemm_epilogue_tilelang,
    )

    with pytest.raises(XQTBackendError, match="standard E2M1/E8M0 artifacts"):
        mxfp4_packed_dequant_gemm_epilogue_tilelang(
            torch.randn(1, 32),
            artifact.storage,
            artifact.scale,
            input_features=32,
            group_size=32,
        )
