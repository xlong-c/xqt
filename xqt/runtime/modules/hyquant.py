"""HyQuant (Hybrid-Precision Attention Quantization) Runtime Module.

Provides runtime orchestration for HyQuant:
- Prefill-to-decode transition with lightweight vertical-line selection
- 4-segment hybrid KV cache management (INT4 prefix, BF16 vertical lines, BF16 window, BF16 staging)
- Fused Split-K decode attention on Tensor Cores
- Optional integration with OScaR orthogonal rotation
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch
from torch import Tensor, nn

from xqt.core.errors import XQTBackendError
from xqt.kernels.ops.quantization.hyquant import (
    HyQuantKVCacheState,
    identify_vertical_line_tokens,
    partition_kv_hyquant,
)
from xqt.kernels.ops.quantization.oscar import (
    hadamard_matrix,
    oscar_rotate,
    oscar_unrotate,
)
from xqt.kernels.ops._impl.triton.hyquant_kernels import hyquant_decode_attention_triton
from xqt.kernels.ops._impl.cuda.hyquant_decode_sm89 import (
    hyquant_decode_attention_cuda,
    native_hyquant_available,
)


class HyQuantKVCache:
    """Runtime KV Cache manager implementing HyQuant's hybrid precision protocol."""

    def __init__(
        self,
        kv_heads: int,
        head_dim: int,
        window_size: int = 128,
        top_ratio: float = 0.05,
        use_oscar: bool = False,
        flush_group_size: int = 128,
        backend: str = "auto",
        device: torch.device | str = "cuda",
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        self.kv_heads = kv_heads
        self.head_dim = head_dim
        self.window_size = window_size
        self.top_ratio = top_ratio
        self.use_oscar = use_oscar
        self.flush_group_size = flush_group_size
        self.backend = backend
        self.device = device
        self.dtype = dtype

        self.hadamard_h = hadamard_matrix(head_dim, device=device, dtype=dtype) if use_oscar else None
        self.state: Optional[HyQuantKVCacheState] = None
        self.phase: str = "init"

    def initialize_from_prefill(
        self,
        keys: Tensor,
        values: Tensor,
        query_tail: Tensor,
        kv_repeat: int = 1,
    ) -> None:
        """Freeze prefill KV into HyQuant 4-segment hybrid cache layout."""
        self.state = HyQuantKVCacheState.create_from_prefill(
            keys=keys,
            values=values,
            query_tail=query_tail,
            window_size=self.window_size,
            top_ratio=self.top_ratio,
            kv_repeat=kv_repeat,
            use_oscar=self.use_oscar,
            hadamard_h=self.hadamard_h,
            flush_group_size=self.flush_group_size,
        )
        self.phase = "decode"

    def write_decode_token(self, k: Tensor, v: Tensor) -> None:
        """Append a newly generated decode token into staging buffer."""
        if self.state is None or self.phase != "decode":
            raise XQTBackendError("HyQuant cache must be initialized from prefill before decoding")
        # Ensure shape [BH_KV, 1, head_dim]
        k_2d = k.reshape(self.kv_heads, 1, self.head_dim)
        v_2d = v.reshape(self.kv_heads, 1, self.head_dim)
        self.state.append_staging(k_2d, v_2d)

    def decode_attention(
        self,
        q: Tensor,
        splits: int = 16,
        sm_scale: Optional[float] = None,
    ) -> Tensor:
        """Compute hybrid-precision Split-K decode attention."""
        if self.state is None:
            raise XQTBackendError("HyQuant cache state is uninitialized")

        # Construct active BF16 tensor: topk + staging + window
        k_staging_active = self.state.k_staging[:, : self.state.staging_ptr, :]
        v_staging_active = self.state.v_staging[:, : self.state.staging_ptr, :]

        k_bf16 = torch.cat([self.state.k_topk, k_staging_active, self.state.k_window], dim=1)
        v_bf16 = torch.cat([self.state.v_topk, v_staging_active, self.state.v_window], dim=1)

        q_in = q
        if self.use_oscar and self.hadamard_h is not None:
            q_in = oscar_rotate(q, self.hadamard_h)

        use_cuda = (self.backend == "cuda")

        if use_cuda:
            out = hyquant_decode_attention_cuda(
                q=q_in,
                k_quant_packed=self.state.k_quant_packed,
                v_quant_packed=self.state.v_quant_packed,
                k_scale=self.state.k_scale,
                v_scale=self.state.v_scale,
                k_bf16=k_bf16,
                v_bf16=v_bf16,
                splits_int4=splits,
                splits_bf16=max(1, splits // 4),
                sm_scale=sm_scale,
            )
        else:
            out = hyquant_decode_attention_triton(
                q=q_in,
                k_quant_packed=self.state.k_quant_packed,
                v_quant_packed=self.state.v_quant_packed,
                k_scale=self.state.k_scale,
                v_scale=self.state.v_scale,
                k_bf16=k_bf16,
                v_bf16=v_bf16,
                splits=splits,
                sm_scale=sm_scale,
            )

        if self.use_oscar and self.hadamard_h is not None:
            out = oscar_unrotate(out, self.hadamard_h)

        return out
