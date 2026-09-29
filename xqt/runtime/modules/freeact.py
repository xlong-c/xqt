"""Runtime execution view for FreeAct subspace-decoupled quantization.

ENGINEERING POLICY:
FreeAct modifies the linear projection into a dual-branch topology:
  y = (x V)(U S)^T + x W_quant^T
In small-batch / single-token Decode (M=1), un-fused Eager execution launches
three separate small GEMV kernels and an elementwise add, introducing severe
latency regressions (~14.6x slowdown on RTX 4070 Ti SUPER, 269 us vs 18 us).
Therefore, FreeAct dual-branch execution is STRICTLY PROHIBITED in the single-step
decode path (e.g. CudaGraphDecodeSession) until a dedicated fused CUDA C++ kernel is
implemented. FreeAct is strictly an offline SVD outlier-subspace analysis tool and
a high-concurrency large-batch prefill tool.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F
from torch import nn


class FreeActExecutionView(nn.Module):
    """Runtime execution view for FreeAct subspace-decoupled linear projections."""

    _xqt_runtime_execution_view = True
    _decode_graph_permitted = False

    def __init__(
        self,
        base_module: nn.Module,
        projection_matrix: torch.Tensor,
        high_precision_weight: torch.Tensor,
        *,
        bias: torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        self.base_module = base_module
        self.register_buffer("projection_matrix", projection_matrix.to(torch.float32))
        self.register_buffer("high_precision_weight", high_precision_weight.to(torch.float32))
        if bias is not None:
            self.register_buffer("bias", bias)
        else:
            self.register_buffer("bias", None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Run decoupled subspace projection + low-bit orthogonal residual."""
        proj_matrix = self.projection_matrix.to(dtype=x.dtype, device=x.device)
        hp_weight = self.high_precision_weight.to(dtype=x.dtype, device=x.device)

        # 1. Project onto dominant outlier subspace
        x_subspace = x @ proj_matrix

        # 2. Residual orthogonal complement
        x_residual = x - x_subspace

        # 3. Base low-bit module on smooth residual
        y_residual = self.base_module(x_residual)

        # 4. High-precision branch on dominant subspace
        y_subspace = F.linear(x_subspace, hp_weight, None)

        out = y_residual + y_subspace
        if self.bias is not None:
            out = out + self.bias.to(dtype=out.dtype, device=out.device)
        return out

    def execution_metadata(self) -> dict[str, Any]:
        return {
            "artifact_view": "runtime_execution",
            "module_type": "FreeActExecutionView",
            "dim": int(self.projection_matrix.shape[0]),
            "base_module": self.base_module.__class__.__name__,
            "has_bias": self.bias is not None,
        }
