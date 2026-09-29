"""FreeAct: Freeing Activations for Multimodal and Diffusion LLM Quantization.

Paper: FreeAct: Freeing Activations for LLM Quantization (March 2026)
arXiv: 2603.01776

Relaxes the rigid static one-to-one transformation constraint (W·T, T⁻¹·X) by
exploiting the rank-deficient nature of activation spaces. Decouples activation
transformations from weights:
- Weight transformation T_W is static and unified, absorbed offline into weights.
- Activation transformations T_X^(m) are token/modality-specific (e.g. vision vs text),
  derived via Moore-Penrose pseudoinverse and subspace projections.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import torch
from torch import nn

from .base import GraphQuantTransform, TransformPlan, TransformReport


def compute_subspace_projection(
    activations: torch.Tensor,
    *,
    energy_threshold: float = 0.999,
) -> tuple[torch.Tensor, int]:
    """Compute the dominant subspace projection matrix P and effective rank r using SVD.

    Returns:
        (P, r): P is the [dim, dim] projection matrix, r is the effective rank.
    """
    flat = activations.reshape(-1, activations.shape[-1]).detach().float()
    dim = flat.shape[-1]
    cov = (flat.t() @ flat) / max(flat.shape[0], 1)

    # Eigen-decomposition of symmetric covariance
    eigenvalues, eigenvectors = torch.linalg.eigh(cov)
    # Sort descending
    idx = torch.argsort(eigenvalues, descending=True)
    eigenvalues = eigenvalues[idx]
    eigenvectors = eigenvectors[:, idx]

    total_energy = eigenvalues.clamp_min(0.0).sum()
    if total_energy < 1e-8:
        return torch.eye(dim, device=activations.device, dtype=torch.float32), dim

    cum_energy = torch.cumsum(eigenvalues.clamp_min(0.0), dim=0) / total_energy
    mask = cum_energy >= energy_threshold
    r = int(torch.nonzero(mask)[0].item()) + 1 if mask.any() else dim
    r = min(max(r, 1), dim)

    v_r = eigenvectors[:, :r]
    proj = v_r @ v_r.t()
    return proj, r


def derive_decoupled_transformations(
    modality_activations: Mapping[str, torch.Tensor],
    dim: int,
    *,
    energy_threshold: float = 0.999,
    device: torch.device | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Derive unified weight transformation T_W and modality-specific activation projectors.

    Returns:
        (T_W, T_X_dict) where:
        - T_W is [dim, dim] unified weight transform.
        - T_X_dict maps modality name to its [dim, dim] activation projection matrix.
    """
    if device is None:
        first_activation = next(iter(modality_activations.values()), None)
        device = first_activation.device if first_activation is not None else torch.device("cpu")
    # 1. Compute joint covariance to build unified T_W
    joint_cov = torch.zeros((dim, dim), device=device, dtype=torch.float32)
    total_tokens = 0
    subspaces: dict[str, tuple[torch.Tensor, int]] = {}

    for mod_name, act in modality_activations.items():
        flat = act.reshape(-1, dim).to(device=device, dtype=torch.float32)
        joint_cov += flat.t() @ flat
        total_tokens += flat.shape[0]
        subspaces[mod_name] = compute_subspace_projection(flat, energy_threshold=energy_threshold)

    if total_tokens > 0:
        joint_cov /= total_tokens
    else:
        joint_cov = torch.eye(dim, device=device, dtype=torch.float32)

    # Unified T_W is derived from orthogonal eigenbasis of joint covariance
    _, v_joint = torch.linalg.eigh(joint_cov)
    t_w = v_joint.to(dtype=torch.float32)

    # Invertible / pseudo-inverse of T_W
    t_w_inv = t_w.t()  # since T_W is orthogonal

    # 2. For each modality, derive decoupled T_X^(m)
    t_x_dict: dict[str, torch.Tensor] = {}
    eye = torch.eye(dim, device=device, dtype=torch.float32)

    for mod_name, (p_m, _rank) in subspaces.items():
        # Condition: X @ (T_X^(m))^T @ T_W^T @ W^T = X @ W^T
        # T_X^(m) = P_m @ T_W_inv + (I - P_m)
        p_m = p_m.to(device=device, dtype=torch.float32)
        p_null = eye - p_m
        t_x_m = p_m @ t_w_inv + p_null
        t_x_dict[mod_name] = t_x_m

    return t_w, t_x_dict


class FreeActDynamicProjection(nn.Module):
    """Dynamic token-wise or modality-wise activation projector for FreeAct."""

    def __init__(
        self,
        dim: int,
        modality_projectors: Mapping[str, torch.Tensor],
        default_modality: str = "text",
    ) -> None:
        super().__init__()
        self.dim = dim
        self.default_modality = default_modality
        self.projectors = nn.ParameterDict(
            {
                name: nn.Parameter(proj.clone().detach().float(), requires_grad=False)
                for name, proj in modality_projectors.items()
            }
        )

    def forward(
        self,
        x: torch.Tensor,
        *,
        modality: str | torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Apply modality-specific activation transformation.

        Args:
            x: Input tensor [..., dim].
            modality:
                - None: uses default_modality.
                - str: name of the modality (e.g. "vision" or "text").
                - torch.Tensor: integer/boolean mask tensor [..., 1] or [...] with
                  0 for default modality and 1 for alternate modality.
        """
        if modality is None:
            modality = self.default_modality

        if isinstance(modality, str):
            proj = self.projectors.get(modality, self.projectors[self.default_modality])
            proj = proj.to(device=x.device, dtype=x.dtype)
            return x @ proj.t()

        if isinstance(modality, torch.Tensor):
            # Token-wise routing between 2 modalities (e.g., text=0, vision=1)
            keys = list(self.projectors.keys())
            key0 = self.default_modality
            key1 = [k for k in keys if k != key0][0] if len(keys) > 1 else key0

            proj0 = self.projectors[key0].to(device=x.device, dtype=x.dtype)
            proj1 = self.projectors[key1].to(device=x.device, dtype=x.dtype)

            out0 = x @ proj0.t()
            out1 = x @ proj1.t()

            mask = modality
            while mask.ndim < x.ndim:
                mask = mask.unsqueeze(-1)
            mask = mask.to(device=x.device, dtype=x.dtype)
            return (1.0 - mask) * out0 + mask * out1

        return x


@dataclass(frozen=True)
class FreeActTransform:
    """Decoupled subspace projection transform for Multimodal and Diffusion LLMs."""

    name: str = "freeact"
    required_kernels: tuple[str, ...] = ()
    modality_activations: Mapping[str, torch.Tensor] = field(default_factory=dict)
    energy_threshold: float = 0.999

    def match(self, model: nn.Module) -> TransformPlan | None:
        """Find linear layers in model that can be transformed."""
        linears = [
            name
            for name, mod in model.named_modules()
            if name and isinstance(mod, nn.Linear)
        ]
        if not linears:
            return None

        return TransformPlan(
            transform_name=self.name,
            targets=tuple(linears),
            # The weight-side transform is only valid together with the
            # modality-specific activation projector.  ``apply`` cannot
            # install that projector into an arbitrary model forward, so do
            # not advertise an offline rewrite that would change semantics.
            absorbed_ops=(),
            online_ops=("freeact_dynamic_projection",),
            metadata={
                "num_linears": len(linears),
                "requires_runtime_projector": True,
            },
        )

    def apply(self, model: nn.Module, plan: TransformPlan) -> TransformReport:
        """Report the projection opportunity without mutating ``model``.

        Absorbing ``T_W`` into a Linear requires applying the corresponding
        modality-specific ``T_X`` to every activation at runtime.  A generic
        ``nn.Module`` does not expose a modality routing contract, and the
        runtime FreeAct execution view is intentionally disabled for decode.
        Mutating weights here would therefore silently change model outputs.
        Call :func:`derive_decoupled_transformations` and install
        :class:`FreeActDynamicProjection` in a model-specific runtime before
        performing any weight absorption.
        """
        named_modules = dict(model.named_modules())
        projector_records: dict[str, dict[str, Any]] = {}

        for target_name in plan.targets:
            mod = named_modules.get(target_name)
            if not isinstance(mod, nn.Linear):
                continue

            dim = mod.in_features
            # Filter modality activations matching dimension
            matched_acts = {
                k: v
                for k, v in self.modality_activations.items()
                if v.shape[-1] == dim
            }
            projector_records[target_name] = {
                "dim": dim,
                "modalities": list(matched_acts),
                "requires_runtime_projector": True,
            }

        return TransformReport(
            transform_name=self.name,
            applied=False,
            absorbed_ops=(),
            online_ops=("freeact_dynamic_projection",),
            required_kernels=tuple(self.required_kernels),
            targets=plan.targets,
            notes=("runtime_projector_required", "model_unchanged"),
            metadata={
                "projector_records": projector_records,
                "energy_threshold": self.energy_threshold,
            },
        )
