"""RCO: Model Compression with Exact Budget Constraints via Riemannian Manifolds (ISTA-DASLab).

Paper: Model Compression with Exact Budget Constraints via Riemannian Manifolds
arXiv: 2605.00649 (May 2026, Helcig & Alistarh)

Solves mixed-precision bit-width allocation under exact budget constraints.
Treats the budget constraint as a smooth Riemannian manifold in logit space:
    C(p) = sum_l (w_l * sum_k p_lk * b_k) = Budget
Optimizes module reconstruction error using Riemannian gradient projection on the
manifold, then discretizes to exact per-module bit allocations.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Sequence

import torch
import torch.nn.functional as F
from torch import nn

from .policy import QuantizationPolicy


@dataclass(frozen=True)
class RCOAllocationPlan:
    """Budget-constrained allocation plan produced by RCO.

    Discrete per-module bit choices cannot realize every floating-point
    average budget.  ``achieved_avg_bits`` is therefore the feasible value
    selected below the requested target; ``metadata`` records the gap.
    """

    module_bits: dict[str, int]
    target_avg_bits: float
    achieved_avg_bits: float
    estimated_loss: float
    module_weights: dict[str, float] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_quantization_policies(
        self,
        *,
        default_scheme: str = "weight_only",
    ) -> dict[str, QuantizationPolicy]:
        """Convert allocated module bit-widths into XQT QuantizationPolicy objects."""
        policies: dict[str, QuantizationPolicy] = {}
        for name, bits in self.module_bits.items():
            policies[name] = QuantizationPolicy(
                dtype=f"int{bits}",
                scheme=default_scheme,
                include_module_names=(name,),
            )
        return policies

    def to_dict(self) -> dict[str, Any]:
        return {
            "module_bits": dict(self.module_bits),
            "target_avg_bits": self.target_avg_bits,
            "achieved_avg_bits": self.achieved_avg_bits,
            "estimated_loss": self.estimated_loss,
            "module_weights": dict(self.module_weights),
            "metadata": dict(self.metadata),
        }


def _estimate_module_error(
    weight: torch.Tensor,
    bits: int,
    *,
    calibration_x: torch.Tensor | None = None,
) -> float:
    """Proxy error estimation for a linear weight under a given bit-width."""
    max_val = weight.abs().max().item()
    if max_val < 1e-8:
        return 0.0

    # Theoretical uniform quantization noise power ~ Delta^2 / 12
    num_levels = 2**bits
    delta = (2.0 * max_val) / max_level if (max_level := (num_levels - 1)) > 0 else max_val
    base_mse = (delta**2) / 12.0

    if calibration_x is not None:
        act_energy = calibration_x.pow(2).mean().item()
        return base_mse * act_energy * weight.numel()

    return base_mse * weight.numel()


class RCOBudgetPlanner:
    """Riemannian Constrained Optimization planner for mixed-precision quantization."""

    def __init__(
        self,
        candidate_bits: Sequence[int] = (2, 3, 4),
        *,
        num_steps: int = 50,
        lr: float = 0.1,
    ) -> None:
        if not candidate_bits:
            raise ValueError("candidate_bits must be non-empty")
        self.candidate_bits = sorted(candidate_bits)
        self.num_steps = num_steps
        self.lr = lr

    def plan_model(
        self,
        model: nn.Module,
        *,
        target_avg_bits: float,
        calibration_activations: Mapping[str, torch.Tensor] | None = None,
    ) -> RCOAllocationPlan:
        """Find a low-error discrete allocation at or below ``target_avg_bits``."""
        min_bits = self.candidate_bits[0]
        max_bits = self.candidate_bits[-1]
        if not (min_bits <= target_avg_bits <= max_bits):
            raise ValueError(
                f"target_avg_bits={target_avg_bits} must be in [{min_bits}, {max_bits}]"
            )

        # 1. Collect quantizable linear modules and their parameter counts
        linears: list[tuple[str, nn.Linear]] = [
            (name, mod)
            for name, mod in model.named_modules()
            if name and isinstance(mod, nn.Linear)
        ]
        if not linears:
            raise ValueError("No nn.Linear modules found in model to allocate bits for")

        param_counts = [mod.weight.numel() for _, mod in linears]
        total_params = sum(param_counts)
        weights = [p / total_params for p in param_counts]

        num_modules = len(linears)
        num_candidates = len(self.candidate_bits)
        b_tensor = torch.tensor(self.candidate_bits, dtype=torch.float32)

        # 2. Compute error proxy matrix E [num_modules, num_candidates]
        error_matrix = torch.zeros((num_modules, num_candidates), dtype=torch.float32)
        for i, (name, mod) in enumerate(linears):
            calib_x = (
                calibration_activations.get(name)
                if calibration_activations is not None
                else None
            )
            for j, b in enumerate(self.candidate_bits):
                error_matrix[i, j] = _estimate_module_error(
                    mod.weight.data, b, calibration_x=calib_x
                )

        w_tensor = torch.tensor(weights, dtype=torch.float32).unsqueeze(-1)  # [L, 1]

        # 3. Initialize logits on the manifold C(p) = target_avg_bits
        # Interpolate between min and max bits
        t = (target_avg_bits - min_bits) / max(max_bits - min_bits, 1e-5)
        # Logit initialization biased towards target bits
        alpha = torch.zeros((num_modules, num_candidates), dtype=torch.float32)
        target_idx = min(
            range(num_candidates),
            key=lambda k: abs(self.candidate_bits[k] - target_avg_bits),
        )
        alpha[:, target_idx] = 2.0

        # Project initial alpha onto the manifold C(p) = target_avg_bits
        alpha = self._retract_to_manifold(alpha, w_tensor, b_tensor, target_avg_bits)

        # 4. Riemannian Gradient Descent on the Manifold
        for _ in range(self.num_steps):
            p = F.softmax(alpha, dim=-1)  # [L, K]

            # Euclidean gradient of loss f(p) = sum_l sum_k p_lk * E_lk
            # grad_alpha = p * (E - sum_k p_lk * E_lk)
            exp_err = (p * error_matrix).sum(dim=-1, keepdim=True)
            grad_f = p * (error_matrix - exp_err)

            # Normal vector to constraint manifold C(p) = target_avg_bits
            # grad_C = w_l * p * (b - sum_k p_lk * b_k)
            exp_b = (p * b_tensor.unsqueeze(0)).sum(dim=-1, keepdim=True)
            grad_c = w_tensor * p * (b_tensor.unsqueeze(0) - exp_b)

            # Riemannian projection: g_M = grad_f - (<grad_f, grad_c> / ||grad_c||^2) * grad_c
            dot_prod = (grad_f * grad_c).sum()
            norm_c_sq = (grad_c * grad_c).sum().clamp_min(1e-8)
            g_manifold = grad_f - (dot_prod / norm_c_sq) * grad_c

            # Step in tangent space
            alpha = alpha - self.lr * g_manifold

            # Retract back to manifold
            alpha = self._retract_to_manifold(alpha, w_tensor, b_tensor, target_avg_bits)

        # 5. Discrete allocation: Budget-constrained greedy discretization
        final_p = F.softmax(alpha, dim=-1)
        module_names = [name for name, _ in linears]
        module_bits = self._discretize_to_budget(
            final_p, error_matrix, weights, self.candidate_bits, target_avg_bits, module_names
        )

        # Compute achieved stats
        achieved_bits = sum(
            weights[i] * module_bits[module_names[i]] for i in range(num_modules)
        )
        total_loss = sum(
            error_matrix[i, self.candidate_bits.index(module_bits[module_names[i]])].item()
            for i in range(num_modules)
        )

        budget_gap = max(0.0, target_avg_bits - achieved_bits)
        return RCOAllocationPlan(
            module_bits=module_bits,
            target_avg_bits=target_avg_bits,
            achieved_avg_bits=round(achieved_bits, 4),
            estimated_loss=round(total_loss, 4),
            module_weights={module_names[i]: round(weights[i], 5) for i in range(num_modules)},
            metadata={
                "candidate_bits": list(self.candidate_bits),
                "exact_budget_satisfied": budget_gap <= 1e-4,
                "budget_gap": round(budget_gap, 4),
            },
        )

    def _retract_to_manifold(
        self,
        alpha: torch.Tensor,
        w_tensor: torch.Tensor,
        b_tensor: torch.Tensor,
        target_budget: float,
    ) -> torch.Tensor:
        """Find scalar shift lambda such that C(softmax(alpha + lambda * b)) = target_budget."""
        low = -20.0
        high = 20.0

        for _ in range(30):
            mid = (low + high) / 2.0
            shifted = alpha + mid * b_tensor.unsqueeze(0)
            p = F.softmax(shifted, dim=-1)
            avg_bits = (w_tensor * (p * b_tensor.unsqueeze(0)).sum(dim=-1, keepdim=True)).sum().item()

            if avg_bits < target_budget:
                low = mid
            else:
                high = mid

        best_shift = (low + high) / 2.0
        return alpha + best_shift * b_tensor.unsqueeze(0)

    def _discretize_to_budget(
        self,
        probs: torch.Tensor,
        error_matrix: torch.Tensor,
        weights: Sequence[float],
        candidates: Sequence[int],
        target_avg_bits: float,
        names: Sequence[str],
    ) -> dict[str, int]:
        """Greedy knapsack projection to integer bit assignment satisfying target budget."""
        num_modules = probs.shape[0]
        # Start everyone at minimum bit
        current_bit_idx = [0] * num_modules

        def current_avg() -> float:
            return sum(weights[i] * candidates[current_bit_idx[i]] for i in range(num_modules))

        # Iteratively upgrade the module with the highest error reduction per extra bit
        while True:
            best_upgrade = -1
            best_efficiency = -1.0

            for i in range(num_modules):
                c_idx = current_bit_idx[i]
                if c_idx + 1 < len(candidates):
                    next_bit = candidates[c_idx + 1]
                    curr_bit = candidates[c_idx]
                    bit_cost = weights[i] * (next_bit - curr_bit)

                    if current_avg() + bit_cost <= target_avg_bits + 1e-4:
                        err_reduction = (
                            error_matrix[i, c_idx].item() - error_matrix[i, c_idx + 1].item()
                        )
                        efficiency = err_reduction / max(bit_cost, 1e-8)
                        if efficiency > best_efficiency:
                            best_efficiency = efficiency
                            best_upgrade = i

            if best_upgrade == -1:
                break

            current_bit_idx[best_upgrade] += 1

        return {names[i]: candidates[current_bit_idx[i]] for i in range(num_modules)}


def plan_mixed_precision_rco(
    model: nn.Module,
    *,
    target_avg_bits: float,
    candidate_bits: Sequence[int] = (2, 3, 4),
    calibration_activations: Mapping[str, torch.Tensor] | None = None,
) -> RCOAllocationPlan:
    """Convenience functional entry point for RCO budget-constrained planning."""
    planner = RCOBudgetPlanner(candidate_bits=candidate_bits)
    return planner.plan_model(
        model,
        target_avg_bits=target_avg_bits,
        calibration_activations=calibration_activations,
    )
