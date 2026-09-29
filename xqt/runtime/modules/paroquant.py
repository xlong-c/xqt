"""Runtime execution views for ParoQuant pairwise Givens rotations.

ENGINEERING POLICY:
ParoQuant MUST be offline-folded into weights and RMSNorm scales before deployment
(via apply_paroquant_minicpm5 / fold_transforms), achieving EXACTLY ZERO runtime overhead
and zero memory overhead while reducing activation kurtosis by over 50%.
Online dynamic rotation (ParoQuantOnlineExecutionView) introduces ~31.6 us extra latency
per layer (+84% slowdown in decode) and is STRICTLY PROHIBITED in the production decode
pipeline. It is retained only for research diagnostics and non-foldable non-linearities.
"""

from __future__ import annotations

from typing import Any

import torch
from torch import nn

from xqt.kernels.ops._impl.triton.pointwise import (
    fused_pairwise_givens_reference,
    fused_pairwise_givens_triton,
)


class ParoQuantOnlineExecutionView(nn.Module):
    """Runtime execution view that applies online pairwise Givens rotations before linear projection."""

    _xqt_runtime_execution_view = True
    _decode_graph_permitted = False

    def __init__(
        self,
        base_module: nn.Module,
        pairs: torch.Tensor,
        angles: torch.Tensor,
    ) -> None:
        super().__init__()
        self.base_module = base_module
        num_pairs = int(pairs.shape[0])
        self.register_buffer("pairs", pairs.to(torch.int64))

        cos = torch.cos(angles)
        sin = torch.sin(angles)
        cos_sin = torch.stack([cos, sin], dim=-1)
        self.register_buffer("cos_sin", cos_sin.to(torch.float32))

    def forward(self, x: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
        """Apply online Givens rotation then call base module."""
        if x.is_cuda and self.pairs.is_cuda:
            x_rot = fused_pairwise_givens_triton(x, self.pairs, self.cos_sin)
        else:
            x_rot = fused_pairwise_givens_reference(x, self.pairs, self.cos_sin)
        return self.base_module(x_rot, *args, **kwargs)

    def execution_metadata(self) -> dict[str, Any]:
        return {
            "artifact_view": "runtime_execution",
            "module_type": "ParoQuantOnlineExecutionView",
            "num_pairs": int(self.pairs.shape[0]),
            "base_module": self.base_module.__class__.__name__,
        }
