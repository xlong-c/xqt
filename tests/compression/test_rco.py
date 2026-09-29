"""Tests for RCO (Riemannian Constrained Optimization) mixed-precision budget planner."""

from __future__ import annotations

import pytest
import torch
from torch import nn

from xqt.compression.quant.rco import (
    RCOAllocationPlan,
    RCOBudgetPlanner,
    plan_mixed_precision_rco,
)


class MultiLayerToyModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.fc1 = nn.Linear(32, 64)
        self.fc2 = nn.Linear(64, 64)
        self.fc3 = nn.Linear(64, 32)
        self.fc4 = nn.Linear(32, 16)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc4(self.fc3(self.fc2(self.fc1(x))))


def test_rco_exact_budget_satisfaction() -> None:
    model = MultiLayerToyModel()
    target_bits = 2.75

    plan = plan_mixed_precision_rco(
        model,
        target_avg_bits=target_bits,
        candidate_bits=(2, 3, 4),
    )

    assert isinstance(plan, RCOAllocationPlan)
    assert len(plan.module_bits) == 4
    # All allocated bits must be in candidate set
    for name, bits in plan.module_bits.items():
        assert bits in (2, 3, 4)

    # Achieved average bits must strictly not exceed target
    assert plan.achieved_avg_bits <= target_bits + 1e-3
    assert plan.achieved_avg_bits >= 2.0
    assert plan.metadata["budget_gap"] == pytest.approx(
        target_bits - plan.achieved_avg_bits, abs=1e-4
    )
    assert plan.metadata["exact_budget_satisfied"] is (
        plan.metadata["budget_gap"] <= 1e-4
    )


def test_rco_boundary_budgets() -> None:
    model = MultiLayerToyModel()

    # Minimum budget
    plan_min = plan_mixed_precision_rco(
        model,
        target_avg_bits=2.0,
        candidate_bits=(2, 3, 4),
    )
    assert all(b == 2 for b in plan_min.module_bits.values())
    assert plan_min.achieved_avg_bits == 2.0

    # Maximum budget
    plan_max = plan_mixed_precision_rco(
        model,
        target_avg_bits=4.0,
        candidate_bits=(2, 3, 4),
    )
    assert all(b == 4 for b in plan_max.module_bits.values())
    assert plan_max.achieved_avg_bits == 4.0


def test_rco_to_quantization_policies() -> None:
    model = MultiLayerToyModel()
    plan = plan_mixed_precision_rco(
        model,
        target_avg_bits=3.0,
        candidate_bits=(2, 3, 4),
    )

    policies = plan.to_quantization_policies()
    assert len(policies) == 4
    for name, policy in policies.items():
        assert policy.dtype in ("int2", "int3", "int4")
        assert name in policy.include_module_names


def test_rco_sensitivity_priority() -> None:
    model = MultiLayerToyModel()

    # Provide extreme calibration activations: fc1 has massive outlier energy, fc4 is tiny
    calib = {
        "fc1": torch.randn(10, 32) * 50.0,
        "fc4": torch.randn(10, 32) * 0.01,
    }

    plan = plan_mixed_precision_rco(
        model,
        target_avg_bits=3.0,
        candidate_bits=(2, 4),
        calibration_activations=calib,
    )

    # Sensitive layer fc1 should receive higher or equal bits compared to fc4
    assert plan.module_bits["fc1"] >= plan.module_bits["fc4"]
