"""ParoQuant: Pairwise Rotation Quantization (ICLR 2026).

Paper: ParoQuant: Pairwise Rotation Quantization for Efficient Reasoning LLM Inference
arXiv: 2511.10645

Applies pairwise Givens rotations to channel pairs (pairing outlier channels with
smooth channels) to redistribute outlier energy with minimal online overhead.
For adjacent linear operations:
    Y = X @ W_pred.T @ W_succ.T
We insert an orthogonal matrix G composed of independent 2D Givens rotations:
    W_pred' = G.T @ W_pred
    W_succ' = W_succ @ G
Outputs remain mathematically identical before quantization, while outlier peaks
are balanced across paired coordinates.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Sequence

import torch
from torch import nn

from .base import GraphQuantTransform, TransformPlan, TransformReport


def build_pairwise_givens_matrix(
    dim: int,
    pairs: Sequence[tuple[int, int]],
    angles: torch.Tensor | Sequence[float],
    *,
    device: torch.device | None = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Construct an orthogonal matrix G from independent 2D Givens rotations.

    Each pair (i, j) defines a 2D rotation:
        G[i, i] = cos(θ),  G[i, j] = -sin(θ)
        G[j, i] = sin(θ),  G[j, j] = cos(θ)
    All other coordinates have G[k, k] = 1.
    """
    if dim <= 0:
        raise ValueError(f"dim must be positive, got {dim}")

    g = torch.eye(dim, device=device, dtype=dtype)
    angles_tensor = (
        angles.to(device=device, dtype=dtype)
        if isinstance(angles, torch.Tensor)
        else torch.tensor(angles, device=device, dtype=dtype)
    )

    used_indices: set[int] = set()
    for idx, (i, j) in enumerate(pairs):
        if i == j:
            continue
        if i < 0 or i >= dim or j < 0 or j >= dim:
            raise ValueError(f"Pair ({i}, {j}) out of bounds for dim {dim}")
        if i in used_indices or j in used_indices:
            raise ValueError(f"Overlapping pair index detected: ({i}, {j})")
        used_indices.add(i)
        used_indices.add(j)

        theta = angles_tensor[idx]
        c = torch.cos(theta)
        s = torch.sin(theta)

        g[i, i] = c
        g[i, j] = -s
        g[j, i] = s
        g[j, j] = c

    return g


def pair_channels_by_energy(
    energies: torch.Tensor,
) -> list[tuple[int, int]]:
    """Pair highest energy outlier channels with lowest energy normal channels.

    Given a 1D tensor of channel energy metrics (e.g. peak magnitude or RMS),
    sorts descending and pairs the top outlier with the bottom smooth channel.
    """
    if energies.ndim != 1:
        raise ValueError(f"energies must be 1D tensor, got shape {energies.shape}")

    dim = energies.numel()
    sorted_indices = torch.argsort(energies, descending=True).tolist()

    pairs: list[tuple[int, int]] = []
    num_pairs = dim // 2
    for k in range(num_pairs):
        high_idx = sorted_indices[k]
        low_idx = sorted_indices[dim - 1 - k]
        pairs.append((min(high_idx, low_idx), max(high_idx, low_idx)))

    return pairs


def compute_closed_form_givens_angles(
    activations: torch.Tensor,
    pairs: Sequence[tuple[int, int]],
) -> torch.Tensor:
    """Compute closed-form Givens rotation angles to balance peak outlier energy.

    For each pair (i, j) with activation peaks M_i and M_j, finds theta in [-pi/4, pi/4]
    that equalizes the dynamic range after rotation.
    """
    if activations.ndim < 2:
        raise ValueError("activations must have at least 2 dimensions [..., dim]")

    flat_act = activations.reshape(-1, activations.shape[-1])
    angles = []

    for i, j in pairs:
        col_i = flat_act[:, i]
        col_j = flat_act[:, j]

        max_i = col_i.abs().max().item()
        max_j = col_j.abs().max().item()

        if max_i + max_j < 1e-8:
            angles.append(0.0)
            continue

        # If one channel dominates, a 45-degree (pi/4) rotation halves and shares the peak energy.
        # Direction depends on which channel is larger:
        if max_i > max_j:
            ratio = max_j / max_i
            theta = (1.0 - ratio) * (math.pi / 4.0)
        else:
            ratio = max_i / max_j
            theta = -(1.0 - ratio) * (math.pi / 4.0)

        angles.append(theta)

    return torch.tensor(angles, dtype=torch.float32, device=activations.device)


def optimize_givens_angles(
    activations: torch.Tensor,
    pairs: Sequence[tuple[int, int]],
    *,
    num_steps: int = 40,
    lr: float = 0.05,
) -> torch.Tensor:
    """Lightweight optimization of Givens angles to minimize channel dynamic range disparity."""
    flat_act = activations.reshape(-1, activations.shape[-1]).detach().float()
    num_pairs = len(pairs)
    if num_pairs == 0:
        return torch.empty(0, dtype=torch.float32)

    angles = nn.Parameter(torch.zeros(num_pairs, dtype=torch.float32))
    optimizer = torch.optim.Adam([angles], lr=lr)

    i_indices = torch.tensor([p[0] for p in pairs], dtype=torch.long)
    j_indices = torch.tensor([p[1] for p in pairs], dtype=torch.long)

    act_i = flat_act[:, i_indices]  # [N, num_pairs]
    act_j = flat_act[:, j_indices]  # [N, num_pairs]

    for _ in range(num_steps):
        optimizer.zero_grad()
        c = torch.cos(angles).unsqueeze(0)  # [1, num_pairs]
        s = torch.sin(angles).unsqueeze(0)  # [1, num_pairs]

        rot_i = act_i * c + act_j * s
        rot_j = -act_i * s + act_j * c

        # Loss: equalize peak dynamic ranges across the pair
        peak_diff = (rot_i.abs().amax(dim=0) - rot_j.abs().amax(dim=0)).pow(2)
        loss = peak_diff.mean()
        loss.backward()
        optimizer.step()

    return angles.detach().clone()


class ParoQuantOnlineRotation(nn.Module):
    """In-place 2D pairwise Givens rotation for unabsorbed online boundaries."""

    def __init__(
        self,
        dim: int,
        pairs: Sequence[tuple[int, int]],
        angles: torch.Tensor | Sequence[float],
    ) -> None:
        super().__init__()
        self.dim = dim
        self.register_buffer(
            "i_indices", torch.tensor([p[0] for p in pairs], dtype=torch.long)
        )
        self.register_buffer(
            "j_indices", torch.tensor([p[1] for p in pairs], dtype=torch.long)
        )
        angles_tensor = (
            angles.clone().detach()
            if isinstance(angles, torch.Tensor)
            else torch.tensor(angles, dtype=torch.float32)
        )
        self.register_buffer("cos_angles", torch.cos(angles_tensor))
        self.register_buffer("sin_angles", torch.sin(angles_tensor))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply pairwise 2D Givens rotations to input activations."""
        out = x.clone()
        xi = out[..., self.i_indices]
        xj = out[..., self.j_indices]

        c = self.cos_angles
        s = self.sin_angles

        out[..., self.i_indices] = xi * c + xj * s
        out[..., self.j_indices] = -xi * s + xj * c
        return out


@dataclass(frozen=True)
class ParoQuantTransform:
    """Pairwise Givens rotation transform for adjacent Linear module pairs."""

    name: str = "paroquant"
    required_kernels: tuple[str, ...] = ()
    mode: str = "closed_form"  # "closed_form" or "learned"
    calibration_activations: torch.Tensor | None = None

    def match(self, model: nn.Module) -> TransformPlan | None:
        """Find adjacent Linear module pairs with matching dimensions."""
        linears: list[tuple[str, nn.Linear]] = [
            (name, mod)
            for name, mod in model.named_modules()
            if name and isinstance(mod, nn.Linear)
        ]
        pairs: list[dict[str, Any]] = []

        for i in range(len(linears) - 1):
            pred_name, pred_mod = linears[i]
            succ_name, succ_mod = linears[i + 1]

            if pred_mod.out_features == succ_mod.in_features:
                dim = pred_mod.out_features
                pairs.append(
                    {
                        "predecessor": pred_name,
                        "successor": succ_name,
                        "dim": dim,
                    }
                )

        if not pairs:
            return None

        targets: list[str] = []
        absorbed: list[str] = []
        for pair in pairs:
            targets.extend([pair["predecessor"], pair["successor"]])
            absorbed.append(f"{pair['predecessor']}->{pair['successor']}")

        return TransformPlan(
            transform_name=self.name,
            targets=tuple(sorted(set(targets))),
            absorbed_ops=tuple(absorbed),
            online_ops=(),
            metadata={"pairs": pairs, "mode": self.mode},
        )

    def apply(self, model: nn.Module, plan: TransformPlan) -> TransformReport:
        """Apply pairwise Givens rotations offline to predecessor and successor weights."""
        named_modules = dict(model.named_modules())
        pairs_meta = plan.metadata.get("pairs", [])
        absorbed_ops: list[str] = []

        for pair in pairs_meta:
            pred_name = pair["predecessor"]
            succ_name = pair["successor"]
            dim = pair["dim"]

            pred_mod = named_modules.get(pred_name)
            succ_mod = named_modules.get(succ_name)

            if not isinstance(pred_mod, nn.Linear) or not isinstance(succ_mod, nn.Linear):
                continue

            # Determine channel energies
            if self.calibration_activations is not None and self.calibration_activations.shape[-1] == dim:
                act = self.calibration_activations.reshape(-1, dim)
                energies = act.abs().amax(dim=0)
            else:
                # Proxy: output weight norm of predecessor
                energies = pred_mod.weight.data.pow(2).sum(dim=1).sqrt()
                if energies.numel() != dim:
                    energies = succ_mod.weight.data.pow(2).sum(dim=0).sqrt()

            channel_pairs = pair_channels_by_energy(energies)
            if not channel_pairs:
                continue

            # Compute or optimize angles
            if (
                self.mode == "learned"
                and self.calibration_activations is not None
                and self.calibration_activations.shape[-1] == dim
            ):
                angles = optimize_givens_angles(self.calibration_activations, channel_pairs)
            else:
                if self.calibration_activations is not None and self.calibration_activations.shape[-1] == dim:
                    angles = compute_closed_form_givens_angles(
                        self.calibration_activations, channel_pairs
                    )
                else:
                    # Default balanced rotation of pi/4 for paired outlier suppression
                    angles = torch.full(
                        (len(channel_pairs),),
                        math.pi / 4.0,
                        dtype=torch.float32,
                    )

            # Build Givens rotation matrix G
            g = build_pairwise_givens_matrix(
                dim, channel_pairs, angles, device=pred_mod.weight.device, dtype=pred_mod.weight.dtype
            )

            # Absorb: W_pred' = G^T @ W_pred
            with torch.no_grad():
                pred_mod.weight.copy_(g.t() @ pred_mod.weight)
                if pred_mod.bias is not None:
                    pred_mod.bias.copy_(g.t() @ pred_mod.bias)

                # Absorb: W_succ' = W_succ @ G
                succ_mod.weight.copy_(succ_mod.weight @ g)

            absorbed_ops.append(f"{pred_name}->{succ_name}")

        return TransformReport(
            transform_name=self.name,
            applied=len(absorbed_ops) > 0,
            absorbed_ops=tuple(absorbed_ops),
            online_ops=(),
            required_kernels=tuple(self.required_kernels),
            targets=plan.targets,
            metadata={"mode": self.mode, "pairs_count": len(absorbed_ops)},
        )
