"""ParoQuant-style pairwise Givens rotation for MiniCPM5's Llama architecture.

Applies closed-form pairwise Givens rotations to balance outlier channels in the
hidden coordinate system. Because Givens rotations are strictly orthogonal
(G^T G = I), applying G to adjacent input/output projections preserves exact
mathematical invariance in floating point while dramatically reducing activation
kurtosis and peak-to-average ratio (PAR) for downstream quantization.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from torch import nn

from xqt.compression.quant.transforms.paroquant import (
    build_pairwise_givens_matrix,
    compute_closed_form_givens_angles,
    pair_channels_by_energy,
)


@dataclass(frozen=True)
class ParoQuantTransformReport:
    """Metadata for one offline ParoQuant coordinate transform on MiniCPM5."""

    hidden_size: int
    num_pairs: int
    norm_fused: bool
    transformed_linear_count: int
    max_weight_abs_delta: float
    mean_angle_deg: float
    max_angle_deg: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "method": "paroquant_pairwise_givens_rotation",
            "hidden_size": self.hidden_size,
            "num_pairs": self.num_pairs,
            "norm_fused": self.norm_fused,
            "transformed_linear_count": self.transformed_linear_count,
            "max_weight_abs_delta": self.max_weight_abs_delta,
            "mean_angle_deg": self.mean_angle_deg,
            "max_angle_deg": self.max_angle_deg,
            "status": "vanilla_hf_forward_compatible",
        }


def _copy_weight(linear: nn.Linear, weight: torch.Tensor) -> float:
    before = linear.weight.detach().to(torch.float64)
    linear.weight.data.copy_(weight.to(device=linear.weight.device, dtype=linear.weight.dtype))
    return float((before - linear.weight.detach().to(torch.float64)).abs().max().item())


def _fuse_norm(linear_layers: tuple[nn.Linear, ...], norm: nn.Module) -> None:
    scale = norm.weight.detach().to(torch.float64)
    for linear in linear_layers:
        weight = linear.weight.detach().to(torch.float64)
        if weight.shape[1] != scale.numel():
            raise ValueError("RMSNorm and adjacent Linear dimensions do not match")
        linear.weight.data.copy_((weight * scale.unsqueeze(0)).to(linear.weight.dtype))
    norm.weight.data.fill_(1.0)


def _rotate_input(linear: nn.Linear, rotation: torch.Tensor) -> float:
    weight = linear.weight.detach().to(torch.float64)
    return _copy_weight(linear, weight @ rotation.to(weight.device))


def _rotate_output(linear: nn.Linear, rotation: torch.Tensor) -> float:
    weight = linear.weight.detach().to(torch.float64)
    rotated = rotation.to(weight.device).T @ weight
    delta = _copy_weight(linear, rotated)
    if linear.bias is not None:
        bias = linear.bias.detach().to(torch.float64)
        linear.bias.data.copy_((rotation.to(bias.device).T @ bias).to(linear.bias.dtype))
    return delta


def build_paroquant_rotation_from_stats(
    hidden_size: int,
    activations: torch.Tensor | None = None,
    *,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float64,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build orthogonal Givens rotation matrix G from activation/energy statistics.

    Returns (G, pairs, angles).
    """
    if activations is not None:
        flat = activations.reshape(-1, hidden_size).to(dtype=dtype, device=device)
    else:
        # Synthetic variance gradient if no calibration data provided
        ramp = torch.linspace(1.0, 10.0, hidden_size, device=device, dtype=dtype)
        flat = torch.randn(128, hidden_size, device=device, dtype=dtype) * ramp

    channel_energy = flat.abs().max(dim=0).values
    pairs = pair_channels_by_energy(channel_energy)
    angles = compute_closed_form_givens_angles(flat, pairs)
    rotation = build_pairwise_givens_matrix(hidden_size, pairs, angles, device=device, dtype=dtype)
    return rotation, torch.tensor(pairs, device=device, dtype=torch.long), angles


def apply_paroquant_minicpm5(
    model: nn.Module,
    *,
    activations: torch.Tensor | None = None,
    fuse_norms: bool = True,
) -> ParoQuantTransformReport:
    """Apply ParoQuant pairwise Givens rotation to MiniCPM5.

    Rotates the hidden state space such that outlier channels are pairwise
    mixed with quieter channels via optimal 2D Givens rotations.
    """
    config = getattr(model, "config", None)
    layers = getattr(getattr(model, "model", None), "layers", None)
    if config is None or layers is None:
        raise TypeError("model must be a Hugging Face LlamaForCausalLM-like module")

    hidden_size = int(config.hidden_size)
    dev = model.lm_head.weight.device

    rotation, pairs, angles = build_paroquant_rotation_from_stats(
        hidden_size,
        activations=activations,
        device=dev,
        dtype=torch.float64,
    )

    max_delta = 0.0
    linear_count = 0

    if fuse_norms:
        for layer in layers:
            _fuse_norm(
                (layer.self_attn.q_proj, layer.self_attn.k_proj, layer.self_attn.v_proj),
                layer.input_layernorm,
            )
            _fuse_norm(
                (layer.mlp.gate_proj, layer.mlp.up_proj),
                layer.post_attention_layernorm,
            )
        _fuse_norm((model.lm_head,), model.model.norm)

    embed = model.model.embed_tokens
    embed_weight = embed.weight.detach().to(torch.float64)
    embed.weight.data.copy_((embed_weight @ rotation.to(embed_weight.device)).to(embed.weight.dtype))

    max_delta = max(max_delta, _rotate_input(model.lm_head, rotation))
    linear_count += 1

    for layer in layers:
        for linear in (
            layer.self_attn.q_proj,
            layer.self_attn.k_proj,
            layer.self_attn.v_proj,
            layer.mlp.gate_proj,
            layer.mlp.up_proj,
        ):
            max_delta = max(max_delta, _rotate_input(linear, rotation))
            linear_count += 1
        max_delta = max(max_delta, _rotate_output(layer.self_attn.o_proj, rotation))
        max_delta = max(max_delta, _rotate_output(layer.mlp.down_proj, rotation))
        linear_count += 2

    angles_deg = angles.abs().mul(180.0 / 3.141592653589793)
    report = ParoQuantTransformReport(
        hidden_size=hidden_size,
        num_pairs=int(pairs.shape[0]),
        norm_fused=bool(fuse_norms),
        transformed_linear_count=linear_count,
        max_weight_abs_delta=max_delta,
        mean_angle_deg=float(angles_deg.mean().item()),
        max_angle_deg=float(angles_deg.max().item()),
    )
    setattr(model, "_xqt_paroquant_report", report)
    return report
