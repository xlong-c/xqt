"""Tests for FreeAct Multimodal Decoupled Subspace Projection Transform."""

from __future__ import annotations

import pytest
import torch
from torch import nn

from xqt.compression.quant.transforms.freeact import (
    FreeActDynamicProjection,
    FreeActTransform,
    compute_subspace_projection,
    derive_decoupled_transformations,
)


def test_compute_subspace_projection() -> None:
    torch.manual_seed(42)
    dim = 32
    rank = 6

    # Generate strictly low-rank activations (rank 6)
    basis = torch.randn(dim, rank)
    coeffs = torch.randn(100, rank)
    low_rank_act = coeffs @ basis.t()

    proj, r = compute_subspace_projection(low_rank_act, energy_threshold=0.999)

    assert proj.shape == (dim, dim)
    assert r <= rank + 1  # Recovers effective rank

    # Idempotence: P @ P == P
    assert torch.allclose(proj @ proj, proj, atol=1e-4)

    # Symmetry: P.T == P
    assert torch.allclose(proj.t(), proj, atol=1e-4)

    # Reconstructs low-rank data: X @ P ~= X
    reconstructed = low_rank_act @ proj
    assert torch.allclose(reconstructed, low_rank_act, atol=1e-4)


def test_derive_decoupled_transformations_reconstruction() -> None:
    torch.manual_seed(42)
    dim = 16

    # Two distinct modalities
    x_vision = torch.randn(40, dim) * 2.0
    x_text = torch.randn(40, dim) * 0.5

    modality_acts = {"vision": x_vision, "text": x_text}

    t_w, t_x_dict = derive_decoupled_transformations(
        modality_acts, dim, energy_threshold=0.99
    )

    # T_W is orthogonal
    eye = torch.eye(dim, dtype=torch.float32)
    assert torch.allclose(t_w @ t_w.t(), eye, atol=1e-4)

    # Linear weight
    w = torch.randn(8, dim)

    # Original outputs
    y_vision_ref = x_vision @ w.t()
    y_text_ref = x_text @ w.t()

    # Transformed weight: W' = W @ T_W
    w_prime = w @ t_w

    # Decoupled transformed activations: X' = X @ (T_X)^T
    x_vision_prime = x_vision @ t_x_dict["vision"].t()
    x_text_prime = x_text @ t_x_dict["text"].t()

    # Verify that: X' @ W'^T == X @ W^T on both modalities
    y_vision_act = x_vision_prime @ w_prime.t()
    y_text_act = x_text_prime @ w_prime.t()

    assert torch.allclose(y_vision_act, y_vision_ref, atol=1e-4)
    assert torch.allclose(y_text_act, y_text_ref, atol=1e-4)


def test_freeact_dynamic_projection_module() -> None:
    torch.manual_seed(42)
    dim = 16
    x_vision = torch.randn(10, dim)
    x_text = torch.randn(10, dim)

    modality_acts = {"vision": x_vision, "text": x_text}
    t_w, t_x_dict = derive_decoupled_transformations(modality_acts, dim)

    dyn_proj = FreeActDynamicProjection(dim, t_x_dict, default_modality="text")

    # String routing
    out_text = dyn_proj(x_text, modality="text")
    assert torch.allclose(out_text, x_text @ t_x_dict["text"].t(), atol=1e-5)

    out_vision = dyn_proj(x_vision, modality="vision")
    assert torch.allclose(out_vision, x_vision @ t_x_dict["vision"].t(), atol=1e-5)

    # Tensor mask routing
    batch = torch.cat([x_text, x_vision], dim=0)  # [20, dim]
    mask = torch.cat([torch.zeros(10), torch.ones(10)])  # 0=text, 1=vision
    out_mixed = dyn_proj(batch, modality=mask)

    expected = torch.cat([out_text, out_vision], dim=0)
    assert torch.allclose(out_mixed, expected, atol=1e-5)

    # Sample-level masks broadcast over token sequences [B, T, D].
    sequence = batch.reshape(2, 10, dim)
    sample_mask = torch.tensor([0.0, 1.0])
    sequence_out = dyn_proj(sequence, modality=sample_mask)
    sequence_expected = torch.stack(
        [sequence[0] @ t_x_dict["text"].t(), sequence[1] @ t_x_dict["vision"].t()]
    )
    assert torch.allclose(sequence_out, sequence_expected, atol=1e-5)

    low_precision = FreeActDynamicProjection(
        dim,
        {"text": torch.eye(dim), "vision": 2.0 * torch.eye(dim)},
        default_modality="text",
    )
    low_precision_out = low_precision(x_text.to(torch.float16), modality="vision")
    torch.testing.assert_close(
        low_precision_out,
        (2.0 * x_text).to(torch.float16),
        rtol=0,
        atol=0,
    )


def test_freeact_transform_match_and_apply() -> None:
    class ToyVisionLanguageModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.encoder = nn.Linear(16, 16)
            self.decoder = nn.Linear(16, 8)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.decoder(self.encoder(x))

    model = ToyVisionLanguageModel()
    x_vision = torch.randn(20, 16)
    x_text = torch.randn(20, 16)

    transform = FreeActTransform(modality_activations={"vision": x_vision, "text": x_text})
    plan = transform.match(model)
    assert plan is not None
    assert len(plan.targets) == 2
    assert plan.absorbed_ops == ()
    assert plan.online_ops == ("freeact_dynamic_projection",)

    before = {name: value.detach().clone() for name, value in model.state_dict().items()}
    probe = torch.randn(4, 16)
    reference = model(probe)
    report = transform.apply(model, plan)
    assert report.applied is False
    assert report.absorbed_ops == ()
    assert report.online_ops == ("freeact_dynamic_projection",)
    assert "runtime_projector_required" in report.notes
    assert "model_unchanged" in report.notes
    for name, value in model.state_dict().items():
        assert torch.equal(value, before[name])
    torch.testing.assert_close(model(probe), reference)
