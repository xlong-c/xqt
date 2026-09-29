"""Tests for ParoQuant Pairwise Givens Rotation Transform."""

from __future__ import annotations

import math
import pytest
import torch
from torch import nn

from xqt.compression.quant.transforms.paroquant import (
    ParoQuantOnlineRotation,
    ParoQuantTransform,
    build_pairwise_givens_matrix,
    compute_closed_form_givens_angles,
    optimize_givens_angles,
    pair_channels_by_energy,
)


def test_build_pairwise_givens_matrix_orthogonality() -> None:
    dim = 16
    pairs = [(0, 15), (1, 14), (2, 13)]
    angles = [math.pi / 4, -math.pi / 6, math.pi / 3]

    g = build_pairwise_givens_matrix(dim, pairs, angles)
    assert g.shape == (dim, dim)

    # Orthogonality: G @ G.T == I
    eye = torch.eye(dim, dtype=torch.float32)
    assert torch.allclose(g @ g.t(), eye, atol=1e-5)
    assert torch.allclose(g.t() @ g, eye, atol=1e-5)

    # Determinant should be 1
    det = torch.linalg.det(g)
    assert torch.allclose(det, torch.tensor(1.0), atol=1e-5)


def test_pair_channels_by_energy() -> None:
    energies = torch.tensor([100.0, 1.0, 50.0, 5.0, 20.0, 10.0])
    pairs = pair_channels_by_energy(energies)

    # Sorted descending indices: [0 (100), 2 (50), 4 (20), 5 (10), 3 (5), 1 (1)]
    # Pairs should pair top with bottom: (0, 1), (2, 3), (4, 5) (ordered (min, max))
    expected_pairs = [(0, 1), (2, 3), (4, 5)]
    assert pairs == expected_pairs


def test_paroquant_mathematical_identity() -> None:
    class TwoLayerModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.fc1 = nn.Linear(16, 32, bias=True)
            self.fc2 = nn.Linear(32, 8, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.fc2(self.fc1(x))

    torch.manual_seed(42)
    model = TwoLayerModel()
    x = torch.randn(4, 16)

    with torch.no_grad():
        y_ref = model(x)

    transform = ParoQuantTransform(mode="closed_form")
    plan = transform.match(model)
    assert plan is not None
    assert "fc1->fc2" in plan.absorbed_ops

    report = transform.apply(model, plan)
    assert report.applied is True

    # Mathematical equivalence check
    with torch.no_grad():
        y_after = model(x)

    assert torch.allclose(y_after, y_ref, atol=1e-5)


def test_paroquant_outlier_balancing() -> None:
    torch.manual_seed(42)
    dim = 8
    # Channel 0 has an extreme outlier peak of 100.0, channel 7 has peak 1.0
    activations = torch.randn(50, dim)
    activations[:, 0] *= 100.0

    pairs = [(0, 7)]
    angles = compute_closed_form_givens_angles(activations, pairs)
    g = build_pairwise_givens_matrix(dim, pairs, angles)

    rotated_act = activations @ g
    max_orig_0 = activations[:, 0].abs().max()
    max_rot_0 = rotated_act[:, 0].abs().max()
    max_rot_7 = rotated_act[:, 7].abs().max()

    # Outlier at channel 0 should be significantly reduced and shared with channel 7
    assert max_rot_0 < max_orig_0 * 0.85
    assert max_rot_7 > 5.0  # Shared energy


def test_paroquant_online_rotation_module() -> None:
    dim = 8
    pairs = [(0, 7), (1, 6)]
    angles = [math.pi / 4, math.pi / 3]

    rot_module = ParoQuantOnlineRotation(dim, pairs, angles)
    x = torch.randn(4, 10, dim)

    g = build_pairwise_givens_matrix(dim, pairs, angles)
    expected = x @ g

    actual = rot_module(x)
    assert torch.allclose(actual, expected, atol=1e-5)
