"""GSQ: Highly-Accurate Low-Precision Scalar Quantization for LLMs (ISTA-DASLab).

Paper: GSQ: Highly-Accurate Low-Precision Scalar Quantization for LLMs via Gumbel-Softmax Sampling
arXiv: 2604.18556

Treats scalar weight quantization as a differentiable categorical assignment problem
over discrete integer grids. Uses Gumbel-Softmax sampling with temperature annealing
to jointly optimize per-group scales and discrete grid assignments. Produces standard
symmetric/asymmetric low-bit scalar weights (INT2, INT3, INT4) natively compatible
with existing scalar inference engines and GGUF K-quants.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Mapping, Optional, Sequence

import torch
import torch.nn.functional as F
from torch import nn

from xqt.contracts import QuantizedModel
from xqt.core.types import XQTContext
from xqt.kernels.ops.gemm.layout import (
    pack_int2_signed,
    pack_int3_signed,
    unpack_int2,
    unpack_int3,
)

from ..execution.reporting import build_component_quantization_report
from ..execution.selection import build_effective_selection_policy
from ..policy import QuantizationPolicy, should_quantize_module
from ..types import QuantizationComponentPlan, QuantizationNature, QuantizationReport
from .base import (
    QuantizerOptions,
    QuantizerTemplate,
    policy_from_mapping as _policy_from_mapping,
    replace_submodule as _replace_submodule,
)


@dataclass
class GSQQuantizationResult(QuantizedModel):
    """Result returned by GSQ scalar quantization."""

    backend: str = "pytorch"
    method: str | None = "gsq"
    strategy: str | None = "gsq_scalar"


class GSQWeightOnlyLinear(nn.Module):
    """Scalar weight-only linear layer supporting 2-bit, 3-bit, and 4-bit weights."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        bits: int = 3,
        group_size: int = 64,
        qweight: torch.Tensor,
        scales: torch.Tensor,
        zero_points: torch.Tensor | None = None,
        bias: torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.bits = bits
        self.group_size = group_size

        self.register_buffer("qweight", qweight)
        self.register_buffer("scales", scales)
        if zero_points is not None:
            self.register_buffer("zero_points", zero_points)
        else:
            self.register_buffer("zero_points", None)

        if bias is not None:
            self.register_buffer("bias", bias.clone().detach())
        else:
            self.register_buffer("bias", None)

    @classmethod
    def from_float(
        cls,
        weight: torch.Tensor,
        *,
        bias: torch.Tensor | None = None,
        bits: int = 3,
        group_size: int = 64,
        num_steps: int = 25,
        lr: float = 0.05,
        tau_start: float = 1.0,
        tau_end: float = 0.05,
        calibration_x: torch.Tensor | None = None,
    ) -> "GSQWeightOnlyLinear":
        """Construct a GSQ quantized linear module directly from a float weight tensor."""
        out_features, in_features = weight.shape
        qweight, scales, zero_points = quantize_weight_gsq(
            weight,
            bits=bits,
            group_size=group_size,
            num_steps=num_steps,
            lr=lr,
            tau_start=tau_start,
            tau_end=tau_end,
            calibration_x=calibration_x,
        )
        return cls(
            in_features=in_features,
            out_features=out_features,
            bits=bits,
            group_size=group_size,
            qweight=qweight,
            scales=scales,
            zero_points=zero_points,
            bias=bias,
        )

    def unpack_weights(self) -> torch.Tensor:
        """Decode packed integer storage back to dequantized floating-point weights [N, K]."""
        if self.bits == 2:
            codes = unpack_int2(self.qweight, logical_k=self.in_features).to(torch.float32)
        elif self.bits == 3:
            codes = unpack_int3(self.qweight, logical_k=self.in_features).to(torch.float32)
        elif self.bits == 4:
            # Standard signed int4 unpack from uint8 nibbles
            low = (self.qweight & 0x0F).to(torch.int16) - 8
            high = ((self.qweight >> 4) & 0x0F).to(torch.int16) - 8
            codes = torch.stack((low, high), dim=-1).reshape(self.out_features, -1)[
                :, : self.in_features
            ].to(torch.float32)
        else:
            raise NotImplementedError(f"Unsupported bits: {self.bits}")

        # Scale by group_size
        num_groups = (self.in_features + self.group_size - 1) // self.group_size
        padded_k = num_groups * self.group_size
        if codes.shape[1] < padded_k:
            codes = F.pad(codes, (0, padded_k - codes.shape[1]), value=0)

        grouped = codes.reshape(self.out_features, num_groups, self.group_size)
        scale_expanded = self.scales.unsqueeze(-1)  # [out_features, num_groups, 1]

        if self.zero_points is not None:
            zp_expanded = self.zero_points.unsqueeze(-1)
            dequant = (grouped - zp_expanded) * scale_expanded
        else:
            dequant = grouped * scale_expanded

        return dequant.reshape(self.out_features, -1)[:, : self.in_features]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Run dequantized linear projection with CUDA Triton acceleration and CPU fallback."""
        if x.is_cuda and self.qweight.is_cuda:
            try:
                from xqt.kernels.ops._impl.triton.gemm import (
                    gemm_int2_dequant_triton,
                    gemm_int3_dequant_triton,
                    gemm_int4_dequant_triton,
                )

                orig_shape = x.shape
                x_2d = x.reshape(-1, self.in_features)
                if self.bits == 2:
                    if (
                        1 <= x_2d.shape[0] <= 8
                        and self.in_features % 64 == 0
                        and self.out_features % 8 == 0
                        and x.dtype in {torch.float16, torch.bfloat16}
                    ):
                        try:
                            from xqt.kernels.ops._impl.cuda.w2a16_gemv_sm89 import (
                                native_w2a16_available,
                                pack_w2a16_interleaved,
                                w2a16_decode,
                                w2a16_decode_bias,
                            )

                            if native_w2a16_available():
                                if not hasattr(self, "_packed_w2_exec"):
                                    self._packed_w2_exec = pack_w2a16_interleaved(self.qweight)
                                    s_2d = (
                                        self.scales.squeeze(-1)
                                        if self.scales.ndim == 3
                                        else self.scales
                                    )
                                    self._scales_w2_exec = s_2d.transpose(0, 1).contiguous()
                                    if self.zero_points is not None:
                                        z_2d = (
                                            self.zero_points.squeeze(-1)
                                            if self.zero_points.ndim == 3
                                            else self.zero_points
                                        )
                                        self._zeros_w2_exec = z_2d.transpose(0, 1).contiguous()
                                    else:
                                        self._zeros_w2_exec = None

                                if self.bias is not None:
                                    out = w2a16_decode_bias(
                                        x_2d,
                                        self._packed_w2_exec,
                                        self._scales_w2_exec,
                                        self.bias,
                                        self._zeros_w2_exec,
                                    )
                                else:
                                    out = w2a16_decode(
                                        x_2d,
                                        self._packed_w2_exec,
                                        self._scales_w2_exec,
                                        self._zeros_w2_exec,
                                    )
                                return out.reshape(*orig_shape[:-1], self.out_features)
                        except Exception:
                            pass
                    out = gemm_int2_dequant_triton(
                        x_2d,
                        self.qweight,
                        self.scales,
                        self.zero_points,
                        self.bias,
                        group_size=self.group_size,
                    )
                    return out.reshape(*orig_shape[:-1], self.out_features)
                elif self.bits == 3:
                    out = gemm_int3_dequant_triton(
                        x_2d,
                        self.qweight,
                        self.scales,
                        self.zero_points,
                        self.bias,
                        group_size=self.group_size,
                    )
                    return out.reshape(*orig_shape[:-1], self.out_features)
                elif self.bits == 4:
                    out = gemm_int4_dequant_triton(
                        x_2d,
                        self.qweight,
                        self.scales,
                        self.zero_points,
                        self.bias,
                        group_size=self.group_size,
                        is_biased=True,
                    )
                    return out.reshape(*orig_shape[:-1], self.out_features)
            except Exception:
                pass

        weight = self.unpack_weights().to(dtype=x.dtype, device=x.device)
        bias = self.bias.to(dtype=x.dtype, device=x.device) if self.bias is not None else None
        return F.linear(x, weight, bias)


def quantize_weight_gsq(
    weight: torch.Tensor,
    *,
    bits: int = 3,
    group_size: int = 64,
    num_steps: int = 30,
    lr: float = 0.05,
    tau_start: float = 1.0,
    tau_end: float = 0.05,
    calibration_x: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Quantize a 2D weight matrix using Gumbel-Softmax discrete assignment learning.

    Returns:
        (packed_qweight, scales, zero_points)
    """
    out_features, in_features = weight.shape
    device = weight.device
    num_groups = (in_features + group_size - 1) // group_size
    padded_k = num_groups * group_size

    # Pad weight along K if needed
    if in_features % group_size != 0:
        w_padded = F.pad(weight, (0, padded_k - in_features), value=0.0)
    else:
        w_padded = weight.clone()

    w_grouped = w_padded.reshape(out_features, num_groups, group_size).float()

    # Define discrete grid levels
    if bits == 2:
        grid = torch.tensor([-2.0, -1.0, 0.0, 1.0], device=device)
        max_level = 2.0
    elif bits == 3:
        grid = torch.tensor([-4.0, -3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0], device=device)
        max_level = 4.0
    elif bits == 4:
        grid = torch.arange(-8.0, 8.0, device=device)
        max_level = 8.0
    else:
        raise ValueError(f"GSQ supports 2, 3, or 4 bits, got {bits}")

    num_levels = len(grid)

    # Initialize scale per group
    max_vals = w_grouped.abs().amax(dim=-1, keepdim=True).clamp_min(1e-5)
    initial_scale = max_vals / max_level
    log_scale = nn.Parameter(torch.log(initial_scale))

    # Initialize logits from distance to grid points
    norm_w = w_grouped / initial_scale
    # Distance to each grid point: [out, groups, group_size, num_levels]
    diff = norm_w.unsqueeze(-1) - grid.view(1, 1, 1, num_levels)
    logits = nn.Parameter(- (diff.pow(2)) * 2.0)

    optimizer = torch.optim.Adam([logits, log_scale], lr=lr)

    for step in range(num_steps):
        optimizer.zero_grad()
        # Temperature annealing
        t = step / max(num_steps - 1, 1)
        tau = tau_start * ((tau_end / tau_start) ** t)

        # Gumbel noise
        gumbel_noise = -torch.log(
            -torch.log(torch.rand_like(logits).clamp_min(1e-8)) + 1e-8
        )
        probs = F.softmax((logits + gumbel_noise) / tau, dim=-1)

        # Reconstructed normalized weight
        recon_norm = (probs * grid.view(1, 1, 1, num_levels)).sum(dim=-1)
        curr_scale = torch.exp(log_scale)
        recon_w = recon_norm * curr_scale

        if calibration_x is not None and calibration_x.shape[-1] == in_features:
            # Activation-weighted Hessian error: || (W - W_hat) X^T ||^2
            flat_recon = recon_w.reshape(out_features, padded_k)[:, :in_features]
            diff_w = weight - flat_recon
            err = diff_w @ calibration_x.reshape(-1, in_features).t()
            loss = err.pow(2).mean()
        else:
            loss = F.mse_loss(recon_w, w_grouped)

        loss.backward()
        optimizer.step()

    # Hard assignment
    best_idx = torch.argmax(logits.detach(), dim=-1)  # [out, groups, group_size]
    discrete_codes = grid[best_idx].to(torch.int8)
    final_scales = torch.exp(log_scale).squeeze(-1).detach()  # [out, groups]

    # Reshape codes back to [out_features, padded_k]
    flat_codes = discrete_codes.reshape(out_features, padded_k)[:, :in_features]

    # Pack into storage
    if bits == 2:
        packed_qweight = pack_int2_signed(flat_codes)
    elif bits == 3:
        packed_qweight = pack_int3_signed(flat_codes)
    elif bits == 4:
        # Pack signed int4 in [-8, 7] into uint8
        shifted = (flat_codes.to(torch.int16) + 8).to(torch.uint8)
        if shifted.shape[1] % 2 != 0:
            shifted = F.pad(shifted, (0, 1), value=8)
        low = shifted[:, 0::2]
        high = shifted[:, 1::2]
        packed_qweight = (low | (high << 4)).contiguous()
    else:
        packed_qweight = flat_codes

    return packed_qweight, final_scales, None


class GSQQuantizer(QuantizerTemplate):
    """Template quantizer implementing Gumbel-Softmax low-precision scalar quantization."""

    def quantize_model(
        self,
        model: nn.Module,
        *,
        options: QuantizerOptions,
        policy: QuantizationPolicy,
    ) -> QuantizedModel:
        bits = int(options.policy.get("bits", 3) or 3)
        group_size = int(options.policy.get("group_size", 64) or 64)
        num_steps = int(options.policy.get("num_steps", 25) or 25)
        calibration_x = options.policy.get("calibration_activations")

        quantized_names: list[str] = []

        for name, module in list(model.named_modules()):
            if not isinstance(module, nn.Linear):
                continue
            if not should_quantize_module(name, module, policy):
                continue

            qweight, scales, zero_points = quantize_weight_gsq(
                module.weight.data,
                bits=bits,
                group_size=group_size,
                num_steps=num_steps,
                calibration_x=calibration_x,
            )

            replacement = GSQWeightOnlyLinear(
                in_features=module.in_features,
                out_features=module.out_features,
                bits=bits,
                group_size=group_size,
                qweight=qweight,
                scales=scales,
                zero_points=zero_points,
                bias=module.bias,
            )

            _replace_submodule(model, name, replacement)
            quantized_names.append(name)

        return GSQQuantizationResult(
            model=model,
            backend="pytorch",
            method="gsq",
            strategy=f"gsq_w{bits}a16",
            quantized_modules=quantized_names,
            metadata={
                "bits": bits,
                "group_size": group_size,
                "quantized_module_count": len(quantized_names),
            },
        )


def quantize_with_gsq(
    model: nn.Module,
    *,
    bits: int = 3,
    group_size: int = 64,
    num_steps: int = 25,
    policy: QuantizationPolicy | None = None,
    calibration_activations: torch.Tensor | None = None,
) -> GSQQuantizationResult:
    """Convenience entry point for GSQ scalar post-training quantization."""
    eff_policy = policy or QuantizationPolicy()
    options = QuantizerOptions(
        backend="pytorch",
        method="gsq",
        strategy=f"gsq_w{bits}a16",
        policy={
            "bits": bits,
            "group_size": group_size,
            "num_steps": num_steps,
            "calibration_activations": calibration_activations,
        },
    )
    quantizer = GSQQuantizer()
    return quantizer.quantize_model(model, options=options, policy=eff_policy)  # type: ignore


def execute_gsq_component(
    context: XQTContext,
    model: Optional[nn.Module],
    component: QuantizationComponentPlan,
) -> tuple[Optional[nn.Module], QuantizationReport]:
    """Component execution route handler for GSQ scalar quantization."""
    if model is None:
        raise ValueError("GSQ quantization requires an active nn.Module")

    options_dict = dict(component.options)
    bits = int(options_dict.get("bits", 3) or 3)
    group_size = int(options_dict.get("group_size", 64) or 64)
    num_steps = int(options_dict.get("num_steps", 25) or 25)

    policy = _policy_from_mapping(component.policy)
    result = quantize_with_gsq(
        model,
        bits=bits,
        group_size=group_size,
        num_steps=num_steps,
        policy=policy,
    )

    report = build_component_quantization_report(
        component=component,
        model=result.model,
        quantized_modules=result.quantized_modules,
        nature=QuantizationNature.WEIGHT_ONLY,
        metadata=result.metadata,
    )
    return result.model, report
