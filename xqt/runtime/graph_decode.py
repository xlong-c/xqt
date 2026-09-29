"""CUDA-graph greedy decode session for Llama-family models.

The session keeps a static KV cache and captures **one** CUDA graph that
serves every decode step, independent of the sequence length. Two device
scalars drive the graph at replay time:

- ``position``: the cache slot the next token is written to.
- ``valid_len``: the number of written cache slots the attention kernel reads.

``xqt.kernels.ops._impl.triton.decode_kernels`` provides the two decode
kernels that make this possible on a torch-only runtime:

- a single-pass GQA decode attention whose loop bound comes from
  ``valid_len`` (no padding correction, no per-length re-capture), with a
  SIMT default and an opt-in tensor-core variant (``attention_impl="tc"``), and
- a fused HF-Llama RoPE + KV-cache scatter.

Everything else in the decode body is a fused op: one AWQ W4A16 GEMV for the
fused q/k/v and gate/up projections, ``F.rms_norm`` for both normalizations,
and a Triton SwiGLU. The W4A16 LM head can be supplied through ``lm_head``.

Greedy decoding still needs every sampled token as the next input, but that
input only has to reach the device: the graph writes it in place. ``generate``
therefore replays a run of ``readback_chunk`` steps and reads the tokens back
once, which trades a small overrun past EOS for one fewer device-to-host
synchronization per token.

With ``int8_activations=True`` the decode path additionally rounds every
linear-layer activation through a per-row symmetric INT8 quantize/dequantize
step (norm outputs, the fused SwiGLU output, and the attention output). The
weights stay 4-bit, so the resulting route is the QuaRot-style
"INT8 activation + 4-bit weight" configuration (W4A8).

This is a runtime capability, not a serving engine: it is single-request,
greedy, and Llama-family only. It intentionally does not own scheduling,
batching, tokenization, or sampling.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from xqt.core.errors import XQTBackendError
from xqt.contracts.kv_cache_quant import KvCacheQuantizationSpec
from xqt.kernels.ops.quantization.hyquant import (
    identify_vertical_line_tokens,
    partition_kv_hyquant,
)
from xqt.kernels.ops.quantization.oscar import (
    hadamard_matrix,
    oscar_quantize_int4_packed,
    oscar_rotate,
    oscar_unrotate,
)
from xqt.kernels.ops._impl.cuda.hyquant_decode_sm89 import (
    hyquant_decode_attention_cuda,
    native_hyquant_available,
)


@dataclass(frozen=True)
class GraphDecodeResult:
    """Tokens produced by one ``generate`` call plus runtime counters.

    ``decode_steps`` counts replayed steps, which can exceed
    ``generated_tokens`` by up to ``readback_chunk - 1`` when the run stops on
    EOS in the middle of a readback chunk.
    """

    token_ids: list[int]
    prefill_tokens: int
    decode_steps: int
    captured_graphs: int
    hit_eos: bool

    @property
    def generated_tokens(self) -> int:
        return len(self.token_ids)


def _validate_model(model: nn.Module) -> tuple[int, int, int, int, int]:
    """Return (layers, heads, kv_heads, head_dim, hidden) or raise."""

    config = getattr(model, "config", None)
    inner = getattr(model, "model", None)
    if config is None or inner is None or getattr(model, "lm_head", None) is None:
        raise XQTBackendError(
            "CudaGraphDecodeSession requires a Llama-family causal LM "
            "(model.model.* plus lm_head)"
        )
    required = (
        "embed_tokens",
        "rotary_emb",
        "layers",
        "norm",
    )
    missing = [name for name in required if not hasattr(inner, name)]
    if missing:
        raise XQTBackendError(
            f"CudaGraphDecodeSession requires model.model attributes {required}; "
            f"missing {missing}"
        )
    try:
        layers = int(config.num_hidden_layers)
        heads = int(config.num_attention_heads)
        kv_heads = int(config.num_key_value_heads)
        hidden = int(config.hidden_size)
    except AttributeError as exc:
        raise XQTBackendError(
            "CudaGraphDecodeSession requires num_hidden_layers, "
            "num_attention_heads, num_key_value_heads and hidden_size in config"
        ) from exc
    if layers <= 0 or heads <= 0 or kv_heads <= 0:
        raise XQTBackendError("model layer and attention head counts must be positive")
    if heads % kv_heads != 0:
        raise XQTBackendError(
            "num_attention_heads must be divisible by num_key_value_heads for GQA"
        )
    if hidden % heads != 0:
        raise XQTBackendError("hidden_size must be divisible by num_attention_heads")
    return layers, heads, kv_heads, hidden // heads, hidden


def _fuse_awq_projections(parts: Sequence[nn.Module]) -> "_FusedProjection | None":
    """Fuse AWQ decode views that share one input into a single GEMV.

    Returns ``None`` when the modules are not fusable (not materialized AWQ
    runtime views, mismatched input features, or missing decode bindings);
    callers then keep the unfused path.
    """

    from xqt.runtime.modules.awq_w4a16_linear import AWQW4A16Linear

    storages: list[Any] = []
    input_features: int | None = None
    for part in parts:
        storage = getattr(part, "storage", None)
        decode = getattr(part, "decode", None)
        if storage is None or not isinstance(decode, AWQW4A16Linear):
            return None
        features = int(getattr(part, "input_features", 0) or 0)
        if input_features is None:
            input_features = features
        elif features != input_features:
            return None
        storages.append(storage)
    try:
        decode = AWQW4A16Linear.from_signed_groupwise_storages(storages)
    except XQTBackendError:
        return None
    return _FusedProjection(parts, decode)


class _FusedProjection(nn.Module):
    """One decode GEMV for several projections that share the same input.

    Decode rows (M <= 8) go through a single fused AWQ W4A16 GEMV; prefill
    rows keep the per-projection path so no concatenated dense weight is
    materialized. Fusing does not change values: every output row is computed
    from its own weights and the same input vector.
    """

    def __init__(self, parts: Sequence[nn.Module], decode: nn.Module) -> None:
        super().__init__()
        self.input_features = int(getattr(parts[0], "input_features"))
        self.split_sizes = [int(getattr(part, "output_features")) for part in parts]
        self.parts = nn.ModuleList(list(parts))
        self.decode = decode
        # AWQ native decode views refuse inference in training mode.
        self.eval()

    def forward(self, inputs: torch.Tensor) -> tuple[torch.Tensor, ...]:
        flat = inputs.reshape(-1, self.input_features)
        if (
            int(flat.shape[0]) <= 8
            and flat.is_cuda
            and flat.dtype in {torch.float16, torch.bfloat16}
        ):
            pieces = self.decode(flat).split(self.split_sizes, dim=-1)
            leading = inputs.shape[:-1]
            return tuple(
                piece.reshape(*leading, size)
                for piece, size in zip(pieces, self.split_sizes)
            )
        return tuple(part(inputs) for part in self.parts)

    def forward_w4a8(
        self, inputs: torch.Tensor, scale_a: torch.Tensor | float
    ) -> tuple[torch.Tensor, ...]:
        flat = inputs.reshape(-1, self.input_features)
        pieces = self.decode.forward_w4a8(flat, scale_a).split(self.split_sizes, dim=-1)
        leading = inputs.shape[:-1]
        return tuple(
            piece.reshape(*leading, size)
            for piece, size in zip(pieces, self.split_sizes)
        )


def _rms_norm(module: nn.Module, hidden: torch.Tensor, *, fused: bool) -> torch.Tensor:
    """Apply an RMSNorm module, optionally through the fused ATen op.

    HF's ``LlamaRMSNorm`` composes upcast/pow/mean/rsqrt/mul/downcast in about
    seven small kernels per call; across 84 calls per decode step that is the
    largest remaining shared cost. The fused op keeps the same math with one
    kernel but rounds differently, so callers can opt out for bit-faithful HF
    parity.
    """

    weight = getattr(module, "weight", None)
    eps = getattr(module, "variance_epsilon", None)
    if fused and isinstance(weight, torch.Tensor) and eps is not None:
        return F.rms_norm(hidden, (hidden.shape[-1],), weight, float(eps))
    return module(hidden)


def _supports_prequant(module: nn.Module) -> bool:
    """Return whether a projection exposes the optional INT8 prefill view."""

    probe = getattr(module, "supports_prequant", None)
    return bool(probe is not None and probe())


def _apply_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply rotary embeddings the same way HF LlamaAttention does (prefill)."""

    def rotate(x: torch.Tensor) -> torch.Tensor:
        half = x.shape[-1] // 2
        x1, x2 = x[..., :half], x[..., half:]
        return torch.cat((-x2, x1), dim=-1)

    cos = cos.unsqueeze(1)
    sin = sin.unsqueeze(1)
    return q * cos + rotate(q) * sin, k * cos + rotate(k) * sin


def _sdpa_prefill_attention(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor
) -> torch.Tensor:
    """Default prefill attention: the historical SDPA call, unchanged."""

    return F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)


def _resolve_prefill_attention(
    impl: str, *, heads: int, kv_heads: int
) -> Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor]:
    """Return the prefill attention callable for ``impl``.

    ``"sdpa"`` keeps the historical SDPA call. ``"triton"`` routes to the
    GQA-capable Triton forward kernel; ``"tilelang"`` routes to the TileLang
    kernel, which does not implement GQA, so mismatched head counts are
    rejected up front instead of silently producing wrong results. The Triton
    and TileLang kernels require contiguous BHSD inputs, so their wrappers
    materialize a contiguous copy when the caller passes a transposed view.
    """

    if impl == "sdpa":
        return _sdpa_prefill_attention
    if impl == "triton":
        from xqt.kernels.ops._impl.triton.attention import (
            fused_attention_forward_triton,
        )

        def _triton(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
            return fused_attention_forward_triton(
                q.contiguous(),
                k.contiguous(),
                v.contiguous(),
                causal=True,
            )

        return _triton
    if impl == "tilelang":
        if heads != kv_heads:
            raise XQTBackendError(
                "prefill_attention_impl='tilelang' does not support GQA: "
                f"the model has {heads} query heads and {kv_heads} key/value "
                "heads; use 'sdpa' or 'triton'"
            )
        from xqt.kernels.ops._impl.tilelang.attention import (
            fused_attention_forward_tilelang,
        )

        def _tilelang(
            q: torch.Tensor, k: torch.Tensor, v: torch.Tensor
        ) -> torch.Tensor:
            return fused_attention_forward_tilelang(
                q.contiguous(),
                k.contiguous(),
                v.contiguous(),
                causal=True,
            )

        return _tilelang
    raise ValueError("prefill_attention_impl must be 'sdpa', 'triton' or 'tilelang'")


def _dequant_activations(
    inputs: torch.Tensor, scale_a: torch.Tensor, dtype: torch.dtype
) -> torch.Tensor:
    """Undo a per-row INT8 activation scale.

    ``scale_a`` holds one value per row, so it has to be broadcast against the
    leading dimension rather than the trailing one; a bare ``inputs * scale_a``
    only works for a single row and silently mismatches for a multi-row verify.
    """

    scale = scale_a.to(dtype).reshape(-1, *([1] * (inputs.dim() - 1)))
    return inputs.to(dtype) * scale


# The verify window is capped at MAX_DRAFT rows (see SpecDecodeSession), so a
# row-indexed capture buffer of that height covers every multi-row path.
_MAX_CAPTURE_ROWS = 8


class CudaGraphDecodeSession:
    """Greedy single-request decode behind one length-agnostic CUDA graph.

    ``max_cache_len`` fixes the static cache and therefore the graph shapes;
    the number of valid slots is a device tensor updated before every replay.
    Capture happens lazily on the first decode step, or eagerly through
    :meth:`capture`.
    """

    def __init__(
        self,
        model: nn.Module,
        *,
        max_cache_len: int = 4096,
        fuse_projections: bool = True,
        fuse_norms: bool = True,
        lm_head: nn.Module | None = None,
        attention_splits: int = 16,
        attention_impl: str = "simt",
        attention_valid_budget: int | None = None,
        prefill_attention_impl: str = "sdpa",
        int8_activations: bool = False,
        readback_chunk: int = 16,
        int8_prefill: bool = False,
        min_int8_prefill_rows: int = 256,
        kv_quant: str = "none",
        hyquant_window_size: int = 128,
        hyquant_top_ratio: float = 0.05,
        hyquant_staging_size: int = 128,
        capture_layer_ids: Sequence[int] | None = None,
    ) -> None:
        if not torch.cuda.is_available():
            raise XQTBackendError("CudaGraphDecodeSession requires CUDA")
        if max_cache_len < 1:
            raise ValueError("max_cache_len must be positive")
        kv_quant_norm = str(kv_quant).strip().lower()
        if kv_quant_norm == "oscar_int4":
            kv_quant_norm = "oscar"
        valid_kv_quant = {"none", "int8", "int4", "oscar", "hyquant", "hyquant_oscar"}
        if kv_quant_norm not in valid_kv_quant:
            raise ValueError(
                f"kv_quant must be one of {valid_kv_quant}, got {kv_quant!r}"
            )
        kv_quant = kv_quant_norm
        try:
            from xqt.kernels.ops._impl.triton.decode_kernels import (
                decode_attention_forward_triton,
                decode_attention_forward_triton_tc,
                hadamard_matrix,
                pack_write_kv_int4_triton,
                quantize_row_true_int8_triton,
                rmsnorm_int8_triton,
                rmsnorm_true_int8_triton,
                rope_decode_triton,
                rope_write_qkv_int8_triton,
                rope_write_qkv_triton,
                swiglu_int8_triton,
                swiglu_true_int8_triton,
            )
            from xqt.kernels.ops._impl.triton.gemm import (
                quantize_int8_rowwise_triton,
            )
            from xqt.kernels.ops._impl.triton.pointwise import fused_swiglu_triton
            from xqt.kernels.ops._impl.triton.hyquant_kernels import (
                hyquant_decode_attention_triton,
            )
            from xqt.kernels.ops._impl.cuda.hyquant_decode_sm89 import (
                hyquant_decode_attention_cuda,
                native_hyquant_available,
            )
            from xqt.kernels.ops.quantization.hyquant import (
                identify_vertical_line_tokens,
                partition_kv_hyquant,
            )
            from xqt.kernels.ops.quantization.oscar import (
                oscar_quantize_int4_packed,
                oscar_rotate,
                oscar_unrotate,
            )
        except Exception as exc:
            raise XQTBackendError(
                "CudaGraphDecodeSession requires the Triton decode, OScaR, and HyQuant "
                "kernels (triton must be importable)"
            ) from exc

        layers, heads, kv_heads, head_dim, hidden = _validate_model(model)
        self.model = model
        self.max_cache_len = int(max_cache_len)
        self.num_layers = layers
        self.num_q_heads = heads
        self.num_kv_heads = kv_heads
        self.head_dim = head_dim
        self.hidden_size = hidden
        self._kv_quant = kv_quant
        self.hyquant_window_size = int(hyquant_window_size)
        self.hyquant_top_ratio = float(hyquant_top_ratio)
        self.hyquant_staging_size = int(hyquant_staging_size)
        if self.hyquant_window_size <= 0:
            raise ValueError("hyquant_window_size must be positive")
        if not 0.0 < self.hyquant_top_ratio <= 1.0:
            raise ValueError("hyquant_top_ratio must be in (0, 1]")
        if self.hyquant_staging_size <= 0:
            raise ValueError("hyquant_staging_size must be positive")
        self.kv_cache_quantization_spec = (
            None
            if kv_quant == "none"
            else KvCacheQuantizationSpec.for_graph_decode(
                kv_quant,
                window_size=self.hyquant_window_size,
                top_ratio=self.hyquant_top_ratio,
                staging_size=self.hyquant_staging_size,
            )
        )
        self._use_hyquant_cuda = (
            kv_quant in {"hyquant", "hyquant_oscar"}
            and attention_impl in {"cuda", "cuda_hyquant"}
        )

        if kv_quant != "none" and attention_impl not in {"tc", "cuda", "cuda_hyquant"}:
            # Quantized KV cache defaults to TC/CUDA kernel for optimal throughput
            attention_impl = "tc"
        if attention_impl not in {"simt", "tc", "cuda", "cuda_hyquant"}:
            raise ValueError("attention_impl must be 'simt', 'tc', or 'cuda'")
        self._attention_impl = attention_impl
        self._decode_attention = (
            decode_attention_forward_triton_tc
            if attention_impl in {"tc", "cuda", "cuda_hyquant"}
            else decode_attention_forward_triton
        )
        self._hyquant_decode_attention = hyquant_decode_attention_triton
        if prefill_attention_impl not in {"sdpa", "triton", "tilelang"}:
            raise ValueError(
                "prefill_attention_impl must be 'sdpa', 'triton' or 'tilelang'"
            )
        self._prefill_attention_impl = prefill_attention_impl
        self._prefill_attention = _resolve_prefill_attention(
            prefill_attention_impl, heads=heads, kv_heads=kv_heads
        )
        self._rope_write_qkv = rope_write_qkv_triton
        self._rope_write_qkv_int8 = rope_write_qkv_int8_triton
        self._rope_decode = rope_decode_triton
        self._pack_write_kv_int4 = pack_write_kv_int4_triton
        self._swiglu = fused_swiglu_triton
        self._rmsnorm_int8 = rmsnorm_int8_triton
        self._swiglu_int8 = swiglu_int8_triton
        self._rmsnorm_true_int8 = rmsnorm_true_int8_triton
        self._swiglu_true_int8 = swiglu_true_int8_triton
        self._quantize_row_true_int8 = quantize_row_true_int8_triton
        self._int8_activations = bool(int8_activations)
        self._attention_splits = int(attention_splits)
        if self._attention_splits < 1:
            raise ValueError("attention_splits must be positive")
        # Declared ceiling on the valid length this session will verify. It lets the
        # verifier attention pick a narrower exact tile (see ``rows_attention_tile``);
        # ``None`` means "the cache capacity", the historical behaviour. The verifier
        # enforces the declaration host-side: past the budget the tile would be
        # narrower than the split and the reduction would silently regroup.
        if attention_valid_budget is None:
            self._attention_valid_budget = None
        else:
            self._attention_valid_budget = int(attention_valid_budget)
            if not 1 <= self._attention_valid_budget <= self.max_cache_len:
                raise ValueError(
                    "attention_valid_budget must lie in [1, max_cache_len]"
                )
        self._readback_chunk = int(readback_chunk)
        if self._readback_chunk < 1:
            raise ValueError("readback_chunk must be positive")
        self._int8_prefill = bool(int8_prefill)
        self._min_int8_prefill_rows = int(min_int8_prefill_rows)
        if self._min_int8_prefill_rows < 1:
            raise ValueError("min_int8_prefill_rows must be positive")
        self._quantize_int8_rowwise = quantize_int8_rowwise_triton

        dtype = next(model.parameters()).dtype
        self.hadamard_h: torch.Tensor | None = None
        if kv_quant in {"int4", "oscar", "hyquant_oscar"}:
            self.hadamard_h = hadamard_matrix(head_dim, device="cuda", dtype=dtype)
            shape = (1, kv_heads, self.max_cache_len, head_dim // 2)
            cache_dtype = torch.int8
        elif kv_quant == "hyquant":
            shape = (1, kv_heads, self.max_cache_len, head_dim // 2)
            cache_dtype = torch.int8
        elif kv_quant == "int8":
            shape = (1, kv_heads, self.max_cache_len, head_dim)
            cache_dtype = torch.int8
        else:
            shape = (1, kv_heads, self.max_cache_len, head_dim)
            cache_dtype = dtype

        self.k_cache = [
            torch.zeros(shape, dtype=cache_dtype, device="cuda") for _ in range(layers)
        ]
        self.v_cache = [
            torch.zeros(shape, dtype=cache_dtype, device="cuda") for _ in range(layers)
        ]
        if kv_quant in {"int8", "int4", "oscar", "hyquant", "hyquant_oscar"}:
            scale_shape = (1, kv_heads, self.max_cache_len)
            self.k_scale = [
                torch.zeros(scale_shape, dtype=torch.float32, device="cuda")
                for _ in range(layers)
            ]
            self.v_scale = [
                torch.zeros(scale_shape, dtype=torch.float32, device="cuda")
                for _ in range(layers)
            ]
        else:
            self.k_scale = []
            self.v_scale = []

        if kv_quant in {"hyquant", "hyquant_oscar"}:
            max_topk = max(1, int(self.max_cache_len * self.hyquant_top_ratio))
            self.k_topk = [
                torch.zeros((1, kv_heads, max_topk, head_dim), dtype=dtype, device="cuda")
                for _ in range(layers)
            ]
            self.v_topk = [
                torch.zeros((1, kv_heads, max_topk, head_dim), dtype=dtype, device="cuda")
                for _ in range(layers)
            ]
            self.k_window = [
                torch.zeros((1, kv_heads, self.hyquant_window_size, head_dim), dtype=dtype, device="cuda")
                for _ in range(layers)
            ]
            self.v_window = [
                torch.zeros((1, kv_heads, self.hyquant_window_size, head_dim), dtype=dtype, device="cuda")
                for _ in range(layers)
            ]
            self.k_staging = [
                torch.zeros(
                    (1, kv_heads, self.hyquant_staging_size, head_dim),
                    dtype=dtype,
                    device="cuda",
                )
                for _ in range(layers)
            ]
            self.v_staging = [
                torch.zeros(
                    (1, kv_heads, self.hyquant_staging_size, head_dim),
                    dtype=dtype,
                    device="cuda",
                )
                for _ in range(layers)
            ]
            self._hyquant_topk_len = 0
            self._hyquant_win_len = 0
            self._hyquant_quant_len = 0
            self._hyquant_staging_len = 0
            splits_int4 = self._attention_splits
            splits_bf16 = max(1, splits_int4 // 4)
            total_splits = splits_int4 + splits_bf16
            self._hyquant_scratchpad = {
                "part_max": torch.empty(heads, total_splits, dtype=torch.float32, device="cuda"),
                "part_sum": torch.empty(heads, total_splits, dtype=torch.float32, device="cuda"),
                "part_acc": torch.empty(heads, total_splits, head_dim, dtype=torch.float32, device="cuda"),
                "pm_q": torch.empty(heads, splits_int4, dtype=torch.float32, device="cuda"),
                "ps_q": torch.empty(heads, splits_int4, dtype=torch.float32, device="cuda"),
                "pa_q": torch.empty(heads, splits_int4, head_dim, dtype=torch.float32, device="cuda"),
                "pm_a": torch.empty(heads, splits_bf16, dtype=torch.float32, device="cuda"),
                "ps_a": torch.empty(heads, splits_bf16, dtype=torch.float32, device="cuda"),
                "pa_a": torch.empty(heads, splits_bf16, head_dim, dtype=torch.float32, device="cuda"),
            }
            self._hyquant_out_buf = torch.empty(heads, head_dim, dtype=dtype, device="cuda")

        else:
            self.k_topk = []
            self.v_topk = []
            self.k_window = []
            self.v_window = []
            self.k_staging = []
            self.v_staging = []

        if kv_quant in {"int4", "oscar", "hyquant", "hyquant_oscar"}:
            self._q_rope_buf = torch.zeros(
                (1, heads, 1, head_dim), dtype=dtype, device="cuda"
            )
            self._k_rope_buf = torch.zeros(
                (1, kv_heads, 1, head_dim), dtype=dtype, device="cuda"
            )
        self.token = torch.zeros(1, 1, dtype=torch.long, device="cuda")
        self.position = torch.zeros(1, dtype=torch.long, device="cuda")
        self.valid_len = torch.zeros(1, dtype=torch.int32, device="cuda")
        # Persistent sink for the post-final-norm hidden state.  CUDA Graph
        # replay re-executes GPU work only, so the host-side attribute must keep
        # pointing at one buffer: both ``prefill`` and the captured decode body
        # copy into this tensor instead of re-binding the attribute.
        self.last_hidden = torch.zeros(1, 1, hidden, dtype=dtype, device="cuda")
        self.rope_cos, self.rope_sin = self._build_rope_tables(dtype)

        self._graphs: list[torch.cuda.CUDAGraph] = []
        self._warmed = False
        self._pos = torch.zeros(1, dtype=torch.long, device="cuda")
        self._capture_layer_ids = tuple(int(item) for item in (capture_layer_ids or ()))
        self._capture_slots = {
            layer_id: slot for slot, layer_id in enumerate(self._capture_layer_ids)
        }
        if self._capture_layer_ids:
            features = len(self._capture_layer_ids) * self.hidden_size
            self.captured_prefill = torch.zeros(
                (self.max_cache_len, features), dtype=dtype, device="cuda"
            )
            self.captured_rows = torch.zeros(
                (_MAX_CAPTURE_ROWS, features), dtype=dtype, device="cuda"
            )
        else:
            self.captured_prefill = None
            self.captured_rows = None
        self.length = 0
        self.decode_steps = 0
        self._residual_bindings: dict[
            tuple[int, torch.dtype], Callable[[torch.Tensor, torch.Tensor], None]
        ] = {}
        self._fused_qkv, self._fused_gate_up = self._build_fused_projections(
            model, fuse_projections
        )
        self._lm_head_override = lm_head
        self._fuse_norms = bool(fuse_norms)
        if self._int8_activations:
            cfg = getattr(model, "config", None)
            intermediate_size = getattr(cfg, "intermediate_size", self.hidden_size * 3)
            self._norm_int8_buf = torch.zeros(
                (1, self.hidden_size), dtype=torch.int8, device="cuda"
            )
            self._norm_scale_buf = torch.zeros((1,), dtype=torch.float32, device="cuda")
            self._mlp_norm_int8_buf = torch.zeros(
                (1, self.hidden_size), dtype=torch.int8, device="cuda"
            )
            self._mlp_norm_scale_buf = torch.zeros(
                (1,), dtype=torch.float32, device="cuda"
            )
            self._swiglu_int8_buf = torch.zeros(
                (1, intermediate_size), dtype=torch.int8, device="cuda"
            )
            self._swiglu_scale_buf = torch.zeros(
                (1,), dtype=torch.float32, device="cuda"
            )
            self._attn_int8_buf = torch.zeros(
                (1, self.hidden_size), dtype=torch.int8, device="cuda"
            )
            self._attn_scale_buf = torch.zeros((1,), dtype=torch.float32, device="cuda")

    # ------------------------------------------------------------ rope tables
    def _build_rope_tables(
        self, dtype: torch.dtype
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Precompute the HF rotary cos/sin tables for every cache position."""

        model = self.model
        device = next(model.parameters()).device
        probe = torch.zeros(1, 1, self.hidden_size, dtype=dtype, device=device)
        positions = torch.arange(self.max_cache_len, device=device).unsqueeze(0)
        cos, sin = model.model.rotary_emb(probe, positions)
        cos = cos.reshape(self.max_cache_len, self.head_dim).contiguous()
        sin = sin.reshape(self.max_cache_len, self.head_dim).contiguous()
        return cos, sin

    def _logits(self, hidden: torch.Tensor) -> torch.Tensor:
        """Project ``[1, 1, hidden]`` to logits, using the override head if built."""

        if self._lm_head_override is None:
            return self.model.lm_head(hidden)
        out = self._lm_head_override(hidden.reshape(1, self.hidden_size))
        return out.reshape(1, 1, -1)

    def _build_fused_projections(
        self, model: nn.Module, enabled: bool
    ) -> tuple[list["_FusedProjection | None"], list["_FusedProjection | None"]]:
        layers = list(model.model.layers)
        if not enabled:
            return [None] * len(layers), [None] * len(layers)
        qkv: list["_FusedProjection | None"] = []
        gate_up: list["_FusedProjection | None"] = []
        for layer in layers:
            attention = layer.self_attn
            qkv.append(
                _fuse_awq_projections(
                    [attention.q_proj, attention.k_proj, attention.v_proj]
                )
            )
            mlp = layer.mlp
            gate_up.append(_fuse_awq_projections([mlp.gate_proj, mlp.up_proj]))
        return qkv, gate_up

    @property
    def fused_projection_count(self) -> int:
        return sum(1 for item in self._fused_qkv if item is not None) + sum(
            1 for item in self._fused_gate_up if item is not None
        )

    @property
    def captured_graphs(self) -> int:
        return len(self._graphs)

    # ---------------------------------------------------------------- prefill
    @torch.inference_mode()
    def prefill(self, input_ids: torch.Tensor) -> int:
        """Fill the cache with ``input_ids`` and return the first token."""

        if input_ids.dim() != 2 or int(input_ids.shape[0]) != 1:
            raise ValueError("input_ids must be [1, seq_len]")
        seq_len = int(input_ids.shape[1])
        if seq_len < 1 or seq_len > self.max_cache_len:
            raise ValueError(
                f"prompt length must be in [1, {self.max_cache_len}], got {seq_len}"
            )
        model = self.model
        hidden = model.model.embed_tokens(input_ids)
        position_ids = torch.arange(seq_len, device="cuda").unsqueeze(0)
        cos, sin = model.model.rotary_emb(hidden, position_ids)
        for index, layer in enumerate(model.model.layers):
            residual = hidden
            normed = _rms_norm(layer.input_layernorm, hidden, fused=self._fuse_norms)
            attention = layer.self_attn
            q, k, v = self._project_qkv(index, layer, normed, seq_len)
            q, k = _apply_rope(q, k, cos, sin)
            if self._kv_quant in {"int4", "oscar"}:
                assert self.hadamard_h is not None
                q_rot = torch.matmul(q, self.hadamard_h)
                k_rot = torch.matmul(k, self.hadamard_h)
                v_rot = torch.matmul(v, self.hadamard_h)

                k_fp = k_rot.to(torch.float32)
                k_scale = (k_fp.abs().amax(dim=-1) / 7.0).clamp_min(1e-8)
                q_k = (k_fp / k_scale.unsqueeze(-1)).round().clamp(-8, 7).to(torch.int8)
                half = self.head_dim // 2
                k1, k2 = q_k[..., :half], q_k[..., half:]
                k_packed = (k1 & 0x0F) | ((k2 & 0x0F) << 4)
                self.k_cache[index][:, :, :seq_len] = k_packed
                self.k_scale[index][:, :, :seq_len] = k_scale

                v_fp = v_rot.to(torch.float32)
                v_scale = (v_fp.abs().amax(dim=-1) / 7.0).clamp_min(1e-8)
                q_v = (v_fp / v_scale.unsqueeze(-1)).round().clamp(-8, 7).to(torch.int8)
                v1, v2 = q_v[..., :half], q_v[..., half:]
                v_packed = (v1 & 0x0F) | ((v2 & 0x0F) << 4)
                self.v_cache[index][:, :, :seq_len] = v_packed
                self.v_scale[index][:, :, :seq_len] = v_scale

                out = self._prefill_attention(q_rot, k_rot, v_rot)
                out = torch.matmul(out, self.hadamard_h)
            elif self._kv_quant in {"hyquant", "hyquant_oscar"}:
                W = min(self.hyquant_window_size, seq_len)
                prefix_len = seq_len - W
                if prefix_len > 0:
                    vidx, _ = identify_vertical_line_tokens(
                        q[:, :, -W:, :],
                        k[:, :, :prefix_len, :],
                        window_size=W,
                        top_ratio=self.hyquant_top_ratio,
                        kv_repeat=self.num_q_heads // self.num_kv_heads,
                    )
                    topk_count = int(vidx.shape[-1])
                else:
                    vidx = torch.empty((1, self.num_kv_heads, 0), dtype=torch.long, device="cuda")
                    topk_count = 0

                k_topk, v_topk, k_win, v_win, k_comp, v_comp = partition_kv_hyquant(
                    k, v, vidx, window_size=W
                )
                self._hyquant_topk_len = topk_count
                self._hyquant_win_len = W
                self._hyquant_quant_len = k_comp.shape[2]
                self._hyquant_staging_len = 0

                if self._kv_quant == "hyquant_oscar" and self.hadamard_h is not None:
                    k_topk = torch.matmul(k_topk, self.hadamard_h)
                    v_topk = torch.matmul(v_topk, self.hadamard_h)
                    k_win = torch.matmul(k_win, self.hadamard_h)
                    v_win = torch.matmul(v_win, self.hadamard_h)
                    k_comp = torch.matmul(k_comp, self.hadamard_h)
                    v_comp = torch.matmul(v_comp, self.hadamard_h)

                if topk_count > 0:
                    self.k_topk[index][:, :, :topk_count, :].copy_(k_topk)
                    self.v_topk[index][:, :, :topk_count, :].copy_(v_topk)
                if W > 0:
                    self.k_window[index][:, :, :W, :].copy_(k_win)
                    self.v_window[index][:, :, :W, :].copy_(v_win)

                if self._hyquant_quant_len > 0:
                    k_fp = k_comp.to(torch.float32)
                    k_scale = (k_fp.abs().amax(dim=-1) / 7.0).clamp_min(1e-8)
                    q_k = (k_fp / k_scale.unsqueeze(-1)).round().clamp(-8, 7).to(torch.int8)
                    half = self.head_dim // 2
                    k1, k2 = q_k[..., :half], q_k[..., half:]
                    self.k_cache[index][:, :, :self._hyquant_quant_len] = (k1 & 0x0F) | ((k2 & 0x0F) << 4)
                    self.k_scale[index][:, :, :self._hyquant_quant_len] = k_scale

                    v_fp = v_comp.to(torch.float32)
                    v_scale = (v_fp.abs().amax(dim=-1) / 7.0).clamp_min(1e-8)
                    q_v = (v_fp / v_scale.unsqueeze(-1)).round().clamp(-8, 7).to(torch.int8)
                    v1, v2 = q_v[..., :half], q_v[..., half:]
                    self.v_cache[index][:, :, :self._hyquant_quant_len] = (v1 & 0x0F) | ((v2 & 0x0F) << 4)
                    self.v_scale[index][:, :, :self._hyquant_quant_len] = v_scale

                out = self._prefill_attention(q, k, v)
            elif self._kv_quant == "int8":
                k_fp = k.to(torch.float32)
                k_scale = (k_fp.abs().amax(dim=-1) / 127.0).clamp_min(1e-8)
                k_int8 = (
                    (k_fp / k_scale.unsqueeze(-1))
                    .round()
                    .clamp(-128, 127)
                    .to(torch.int8)
                )
                self.k_cache[index][:, :, :seq_len] = k_int8
                self.k_scale[index][:, :, :seq_len] = k_scale

                v_fp = v.to(torch.float32)
                v_scale = (v_fp.abs().amax(dim=-1) / 127.0).clamp_min(1e-8)
                v_int8 = (
                    (v_fp / v_scale.unsqueeze(-1))
                    .round()
                    .clamp(-128, 127)
                    .to(torch.int8)
                )
                self.v_cache[index][:, :, :seq_len] = v_int8
                self.v_scale[index][:, :, :seq_len] = v_scale
                out = self._prefill_attention(q, k, v)
            else:
                self.k_cache[index][:, :, :seq_len] = k
                self.v_cache[index][:, :, :seq_len] = v
                out = self._prefill_attention(q, k, v)

            out = out.transpose(1, 2).reshape(1, seq_len, -1)
            hidden = residual + attention.o_proj(out)
            residual = hidden
            if self._int8_prefill:
                hidden = self._prefill_mlp_int8(index, layer, hidden, residual)
            else:
                # Non-int8 prefill keeps the HF-parity MLP: the fused SwiGLU
                # rounds differently and would break exact greedy reproduction
                # (SpecDecodeSession's correctness gate) and the documented
                # per-token HF equivalence of the default prefill path.
                hidden = residual + self._mlp_forward(
                    index,
                    layer,
                    layer.post_attention_layernorm(hidden),
                    fused_ops=False,
                )
            if self.captured_prefill is not None:
                slot = self._capture_slots.get(index)
                if slot is not None:
                    low = slot * self.hidden_size
                    self.captured_prefill[
                        :seq_len, low : low + self.hidden_size
                    ].copy_(hidden[0])
        normed_last = _rms_norm(model.model.norm, hidden, fused=self._fuse_norms)[
            :, -1:, :
        ]
        logits = self._logits(normed_last)
        self.token.copy_(logits.argmax(-1))
        self.length = seq_len
        self.last_hidden.copy_(normed_last)
        return int(self.token.item())

    def _prefill_mlp_int8(
        self,
        index: int,
        layer: nn.Module,
        hidden: torch.Tensor,
        residual: torch.Tensor,
    ) -> torch.Tensor:
        """Prefill MLP with an MLP-only INT8 W8A8 fast path.

        Attention and q/k/v stay bf16 exactly as in :meth:`prefill`; only the
        gated MLP is routed through the INT8 Tensor Core GEMM when the row count
        clears ``min_int8_prefill_rows`` and the projections expose the AWQ
        pre-quantized view. Every other case falls back to the existing bf16
        fused MLP, so the returned tensor is ``residual + mlp(normed)``.
        """

        mlp = layer.mlp
        normed = _rms_norm(
            layer.post_attention_layernorm, hidden, fused=self._fuse_norms
        )
        rows = int(normed.numel() // self.hidden_size)
        if (
            rows >= self._min_int8_prefill_rows
            and _supports_prequant(mlp.gate_proj)
            and _supports_prequant(mlp.up_proj)
            and _supports_prequant(mlp.down_proj)
        ):
            normed_2d = normed.reshape(rows, self.hidden_size)
            qactivation, activation_scale = self._quantize_int8_rowwise(normed_2d)
            gate = mlp.gate_proj.forward_prequant(qactivation, activation_scale)
            up = mlp.up_proj.forward_prequant(qactivation, activation_scale)
            activation = self._swiglu(gate, up)
            qactivation, activation_scale = self._quantize_int8_rowwise(activation)
            down = mlp.down_proj.forward_prequant(qactivation, activation_scale)
            return residual + down.reshape(normed.shape)
        hidden_mlp = self._mlp_forward(
            index, layer, normed, fused_ops=True, residual=None
        )
        return residual + hidden_mlp

    # ------------------------------------------------------------ graph steps
    def _decode_body(self) -> None:
        """One decode step; ``self.token`` advances in place.

        The caller owns ``position``/``valid_len`` (``_fill_step_state``): both
        eager callers and the captured graph read them from device tensors, and
        ``decode_batch`` must set them *outside* the replayed graph so every
        replay can advance to a fresh slot without re-capture.
        """

        model = self.model
        hidden = model.model.embed_tokens(self.token)
        quantize = self._int8_activations
        for index, layer in enumerate(model.model.layers):
            residual = hidden
            attention = layer.self_attn
            if quantize:
                eps = float(layer.input_layernorm.variance_epsilon)
                self._rmsnorm_true_int8(
                    hidden,
                    layer.input_layernorm.weight,
                    eps=eps,
                    out_q=self._norm_int8_buf,
                    out_scale=self._norm_scale_buf,
                )
                q, k, v = self._project_qkv_w4a8(
                    index, layer, self._norm_int8_buf, self._norm_scale_buf
                )
            else:
                normed = self._norm(layer.input_layernorm, hidden, quantize)
                q, k, v = self._project_qkv(index, layer, normed, 1)

            if self._kv_quant in {"int4", "oscar"}:
                assert self.hadamard_h is not None
                self._rope_decode(
                    q,
                    k,
                    self.rope_cos,
                    self.rope_sin,
                    self._q_rope_buf,
                    self._k_rope_buf,
                    self.position,
                )
                q_rot = torch.matmul(self._q_rope_buf, self.hadamard_h)
                k_rot = torch.matmul(self._k_rope_buf, self.hadamard_h)
                v_rot = torch.matmul(v, self.hadamard_h)
                self._pack_write_kv_int4(
                    k_rot,
                    v_rot,
                    self.k_cache[index],
                    self.v_cache[index],
                    self.k_scale[index],
                    self.v_scale[index],
                    self.position,
                )
                out = self._decode_attention(
                    q_rot,
                    self.k_cache[index],
                    self.v_cache[index],
                    self.valid_len,
                    k_scale=self.k_scale[index],
                    v_scale=self.v_scale[index],
                    splits=self._attention_splits,
                    quantize_out=False,
                )
                out = torch.matmul(out, self.hadamard_h)
            elif self._kv_quant in {"hyquant", "hyquant_oscar"}:
                self._rope_decode(
                    q,
                    k,
                    self.rope_cos,
                    self.rope_sin,
                    self._q_rope_buf,
                    self._k_rope_buf,
                    self.position,
                )
                q_in = self._q_rope_buf.reshape(self.num_q_heads, self.head_dim)
                k_new = self._k_rope_buf
                v_new = v
                if self._kv_quant == "hyquant_oscar" and self.hadamard_h is not None:
                    q_in = torch.matmul(q_in, self.hadamard_h)
                    k_new = torch.matmul(k_new, self.hadamard_h)
                    v_new = torch.matmul(v_new, self.hadamard_h)

                active_win = self._hyquant_win_len
                active_stg = self._hyquant_staging_len
                if active_win < self.hyquant_window_size:
                    self.k_window[index][:, :, active_win : active_win + 1, :].copy_(k_new)
                    self.v_window[index][:, :, active_win : active_win + 1, :].copy_(v_new)
                    active_win += 1
                else:
                    stg_idx = self._hyquant_staging_len
                    self.k_staging[index][:, :, stg_idx : stg_idx + 1, :].copy_(
                        self.k_window[index][:, :, :1, :]
                    )
                    self.v_staging[index][:, :, stg_idx : stg_idx + 1, :].copy_(
                        self.v_window[index][:, :, :1, :]
                    )
                    if self.hyquant_window_size > 1:
                        self.k_window[index][:, :, :-1, :].copy_(
                            self.k_window[index][:, :, 1:, :].clone()
                        )
                        self.v_window[index][:, :, :-1, :].copy_(
                            self.v_window[index][:, :, 1:, :].clone()
                        )
                    self.k_window[index][:, :, -1:, :].copy_(k_new)
                    self.v_window[index][:, :, -1:, :].copy_(v_new)
                    active_stg += 1

                k_bf16 = torch.cat([
                    self.k_topk[index][0, :, :self._hyquant_topk_len, :],
                    self.k_staging[index][0, :, :active_stg, :],
                    self.k_window[index][0, :, :active_win, :],
                ], dim=1).contiguous()
                v_bf16 = torch.cat([
                    self.v_topk[index][0, :, :self._hyquant_topk_len, :],
                    self.v_staging[index][0, :, :active_stg, :],
                    self.v_window[index][0, :, :active_win, :],
                ], dim=1).contiguous()

                if self._use_hyquant_cuda:
                    splits_int4 = self._attention_splits
                    splits_bf16 = max(1, splits_int4 // 4)
                    out = hyquant_decode_attention_cuda(
                        q_in,
                        self.k_cache[index][0, :, :self._hyquant_quant_len, :],
                        self.v_cache[index][0, :, :self._hyquant_quant_len, :],
                        self.k_scale[index][0, :, :self._hyquant_quant_len],
                        self.v_scale[index][0, :, :self._hyquant_quant_len],
                        k_bf16,
                        v_bf16,
                        splits_int4=splits_int4,
                        splits_bf16=splits_bf16,
                        out=self._hyquant_out_buf,
                        scratchpad=self._hyquant_scratchpad,
                    )
                else:
                    splits_int4 = self._attention_splits
                    splits_bf16 = max(1, splits_int4 // 4)
                    out = self._hyquant_decode_attention(
                        q_in,
                        self.k_cache[index][0, :, :self._hyquant_quant_len, :],
                        self.v_cache[index][0, :, :self._hyquant_quant_len, :],
                        self.k_scale[index][0, :, :self._hyquant_quant_len],
                        self.v_scale[index][0, :, :self._hyquant_quant_len],
                        k_bf16,
                        v_bf16,
                        splits_quant=splits_int4,
                        splits_anchor=splits_bf16,
                        out=self._hyquant_out_buf,
                        scratchpad=self._hyquant_scratchpad,
                    )

                if self._kv_quant == "hyquant_oscar" and self.hadamard_h is not None:
                    out = torch.matmul(out, self.hadamard_h)
                out = out.reshape(1, self.num_q_heads, 1, self.head_dim)
            elif self._kv_quant == "int8":
                self._rope_write_qkv_int8(
                    q,
                    k,
                    v,
                    self.rope_cos,
                    self.rope_sin,
                    q,
                    self.k_cache[index],
                    self.v_cache[index],
                    self.k_scale[index],
                    self.v_scale[index],
                    self.position,
                )
                out = self._decode_attention(
                    q,
                    self.k_cache[index],
                    self.v_cache[index],
                    self.valid_len,
                    k_scale=self.k_scale[index],
                    v_scale=self.v_scale[index],
                    splits=self._attention_splits,
                    quantize_out=False,
                )
            else:
                self._rope_write_qkv(
                    q,
                    k,
                    v,
                    self.rope_cos,
                    self.rope_sin,
                    q,
                    self.k_cache[index],
                    self.v_cache[index],
                    self.position,
                )
                out = self._decode_attention(
                    q,
                    self.k_cache[index],
                    self.v_cache[index],
                    self.valid_len,
                    splits=self._attention_splits,
                    quantize_out=False,
                )
            out = out.transpose(1, 2).reshape(1, 1, -1)

            if quantize:
                self._quantize_row_true_int8(
                    out,
                    out_q=self._attn_int8_buf,
                    out_scale=self._attn_scale_buf,
                )
                hidden = self._residual_project_w4a8(
                    attention.o_proj,
                    self._attn_int8_buf,
                    self._attn_scale_buf,
                    residual,
                )
                residual = hidden
                eps_mlp = float(layer.post_attention_layernorm.variance_epsilon)
                self._rmsnorm_true_int8(
                    hidden,
                    layer.post_attention_layernorm.weight,
                    eps=eps_mlp,
                    out_q=self._mlp_norm_int8_buf,
                    out_scale=self._mlp_norm_scale_buf,
                )
                hidden = self._mlp_forward_w4a8(
                    index,
                    layer,
                    self._mlp_norm_int8_buf,
                    self._mlp_norm_scale_buf,
                    residual=residual,
                )
            else:
                hidden = self._residual_project(attention.o_proj, out, residual)
                residual = hidden
                hidden = self._mlp_forward(
                    index,
                    layer,
                    self._norm(layer.post_attention_layernorm, hidden, quantize),
                    fused_ops=True,
                    quantize=quantize,
                    residual=residual,
                )
            # Same capture point as the verify body (layer output, HF-style
            # post-layer index), so a single-step trajectory and a verify
            # window agree row-for-row.  A no-op unless the session was built
            # with ``capture_layer_ids``.  The decode body keeps the [1, 1, H]
            # layout; the row buffer is [rows, H].
            self._capture_layer_rows(index, hidden.reshape(1, -1), 1)
        final_hidden = _rms_norm(model.model.norm, hidden, fused=self._fuse_norms)
        # Keep the post-final-norm state available to teacher-forced cache
        # builders and lightweight drafters.  The copy targets the persistent
        # sink, so readers observe fresh values after every graph replay.
        self.last_hidden.copy_(final_hidden)
        logits = self._logits(final_hidden)
        self.token.copy_(logits.argmax(-1))
        if self._kv_quant in {"hyquant", "hyquant_oscar"}:
            if self._hyquant_win_len < self.hyquant_window_size:
                self._hyquant_win_len += 1
            else:
                self._hyquant_staging_len += 1

    def _capture_layer_rows(self, index: int, hidden: torch.Tensor, rows: int) -> None:
        """Record a layer's output rows for the DSpark draft's context features.

        Row-indexed rather than position-indexed on purpose: the write offset is
        a compile-time constant inside the captured verify graph, so a changing
        cache position cannot invalidate graph reuse. Callers copy the rows they
        actually accepted into position space outside the graph.
        """

        if self.captured_rows is None:
            return
        slot = self._capture_slots.get(index)
        if slot is None:
            return
        low = slot * self.hidden_size
        self.captured_rows[:rows, low : low + self.hidden_size].copy_(hidden)

    def _linear_w4a8_or_fallback(
        self, module: nn.Module, inputs: torch.Tensor, scale_a: torch.Tensor
    ) -> torch.Tensor:
        forward_w4a8 = getattr(module, "forward_w4a8", None)
        if forward_w4a8 is not None:
            return forward_w4a8(inputs, scale_a)
        weight = getattr(module, "weight", None)
        dtype = weight.dtype if weight is not None else torch.bfloat16
        dequant = _dequant_activations(inputs, scale_a, dtype)
        return module(dequant)

    def _project_qkv_w4a8(
        self,
        index: int,
        layer: nn.Module,
        inputs: torch.Tensor,
        scale_a: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        fused = self._fused_qkv[index]
        if fused is not None:
            forward_w4a8 = getattr(fused, "forward_w4a8", None)
            if forward_w4a8 is not None:
                q, k, v = forward_w4a8(inputs, scale_a)
            else:
                dequant = _dequant_activations(inputs, scale_a, torch.bfloat16)
                q, k, v = fused(dequant)
        else:
            attention = layer.self_attn
            q = self._linear_w4a8_or_fallback(attention.q_proj, inputs, scale_a)
            k = self._linear_w4a8_or_fallback(attention.k_proj, inputs, scale_a)
            v = self._linear_w4a8_or_fallback(attention.v_proj, inputs, scale_a)
        rows = int(inputs.numel() // int(inputs.shape[-1]))
        q = q.view(1, rows, self.num_q_heads, self.head_dim).transpose(1, 2)
        k = k.view(1, rows, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = v.view(1, rows, self.num_kv_heads, self.head_dim).transpose(1, 2)
        return q, k, v

    def _mlp_forward_w4a8(
        self,
        index: int,
        layer: nn.Module,
        inputs: torch.Tensor,
        scale_a: torch.Tensor,
        *,
        residual: torch.Tensor,
        swiglu_out: torch.Tensor | None = None,
        swiglu_scale: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Gated MLP with true-INT8 activations.

        ``swiglu_out``/``swiglu_scale`` override the single-row staging buffers
        so multi-row callers can pass their own; they must hold ``rows *
        intermediate_size`` int8 elements and ``rows`` float32 scales.
        """

        mlp = layer.mlp
        fused = self._fused_gate_up[index]
        if fused is not None:
            forward_w4a8 = getattr(fused, "forward_w4a8", None)
            if forward_w4a8 is not None:
                gate, up = forward_w4a8(inputs, scale_a)
            else:
                dequant = _dequant_activations(inputs, scale_a, torch.bfloat16)
                gate, up = fused(dequant)
        else:
            gate = self._linear_w4a8_or_fallback(mlp.gate_proj, inputs, scale_a)
            up = self._linear_w4a8_or_fallback(mlp.up_proj, inputs, scale_a)
        out_q = self._swiglu_int8_buf if swiglu_out is None else swiglu_out
        out_scale = self._swiglu_scale_buf if swiglu_scale is None else swiglu_scale
        self._swiglu_true_int8(gate, up, out_q=out_q, out_scale=out_scale)
        return self._residual_project_w4a8(mlp.down_proj, out_q, out_scale, residual)

    def _residual_project_w4a8(
        self,
        module: nn.Module,
        inputs: torch.Tensor,
        scale_a: torch.Tensor,
        residual: torch.Tensor,
    ) -> torch.Tensor:
        binder = getattr(module, "bind_residual_w4a8", None)
        if binder is None:
            out = self._linear_w4a8_or_fallback(module, inputs, scale_a)
            return residual + out
        key = (id(module), "w4a8", residual.dtype)
        runner = self._residual_bindings.get(key)
        if runner is None:
            features = int(getattr(module, "input_features"))
            flat = inputs.reshape(-1, features)
            runner = binder(rows=int(flat.shape[0]), dtype=residual.dtype)
            self._residual_bindings[key] = runner
        features = int(getattr(module, "input_features"))
        runner(
            inputs.reshape(-1, features),
            scale_a,
            residual.reshape(-1, self.hidden_size),
        )
        return residual

    def _norm(
        self, module: nn.Module, hidden: torch.Tensor, quantize: bool
    ) -> torch.Tensor:
        """Apply a normalization, optionally with an INT8 activation round-trip."""

        if not quantize:
            return _rms_norm(module, hidden, fused=self._fuse_norms)
        weight = getattr(module, "weight", None)
        eps = getattr(module, "variance_epsilon", None)
        if not isinstance(weight, torch.Tensor) or eps is None:
            raise XQTBackendError(
                "INT8 activation mode requires RMSNorm modules with weight and eps"
            )
        return self._rmsnorm_int8(hidden, weight, eps=float(eps))

    def _project_qkv(
        self,
        index: int,
        layer: nn.Module,
        inputs: torch.Tensor,
        tokens: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Project hidden states to q/k/v, fused into one GEMV when possible."""

        fused = self._fused_qkv[index]
        if fused is not None:
            q, k, v = fused(inputs)
        else:
            attention = layer.self_attn
            q = attention.q_proj(inputs)
            k = attention.k_proj(inputs)
            v = attention.v_proj(inputs)
        q = q.view(1, tokens, self.num_q_heads, self.head_dim).transpose(1, 2)
        k = k.view(1, tokens, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = v.view(1, tokens, self.num_kv_heads, self.head_dim).transpose(1, 2)
        return q, k, v

    def _residual_project(
        self, module: nn.Module, inputs: torch.Tensor, residual: torch.Tensor
    ) -> torch.Tensor:
        """Fold ``residual + module(inputs)`` into the projection epilogue.

        AWQ decode modules expose :meth:`bind_residual`, whose output-dtype
        epilogue add matches the unfused expression exactly; anything else keeps
        the separate elementwise add. The residual row is updated in place, so
        the returned tensor is ``residual`` itself.
        """

        binder = getattr(module, "bind_residual", None)
        if binder is None:
            return residual + module(inputs)
        key = (id(module), inputs.dtype)
        runner = self._residual_bindings.get(key)
        if runner is None:
            features = int(getattr(module, "input_features"))
            flat = inputs.reshape(-1, features)
            runner = binder(rows=int(flat.shape[0]), dtype=flat.dtype)
            self._residual_bindings[key] = runner
        features = int(getattr(module, "input_features"))
        runner(inputs.reshape(-1, features), residual.reshape(-1, self.hidden_size))
        return residual

    def _mlp_forward(
        self,
        index: int,
        layer: nn.Module,
        inputs: torch.Tensor,
        *,
        fused_ops: bool,
        quantize: bool = False,
        residual: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Run the gated MLP, fusing gate/up and the SwiGLU when possible."""

        mlp = layer.mlp
        fused = self._fused_gate_up[index]
        if fused is not None:
            gate, up = fused(inputs)
        else:
            gate = mlp.gate_proj(inputs)
            up = mlp.up_proj(inputs)
        if fused_ops:
            if quantize:
                activation = self._swiglu_int8(gate, up)
            else:
                activation = self._swiglu(gate, up)
            if residual is None:
                return mlp.down_proj(activation)
            return self._residual_project(mlp.down_proj, activation, residual)
        return mlp.down_proj(mlp.act_fn(gate) * up)

    def _flush_hyquant_staging(self) -> None:
        """Append full-precision evicted-window tokens to the INT4 prefix."""

        count = self._hyquant_staging_len
        if count < self.hyquant_staging_size:
            return
        start = self._hyquant_quant_len
        end = start + count
        if end > self.max_cache_len:
            raise ValueError("HyQuant quantized prefix exceeds max_cache_len")
        half = self.head_dim // 2
        for index in range(self.num_layers):
            k_fp = self.k_staging[index][0, :, :count, :].to(torch.float32)
            v_fp = self.v_staging[index][0, :, :count, :].to(torch.float32)
            k_scale = (k_fp.abs().amax(dim=-1) / 7.0).clamp_min(1e-8)
            v_scale = (v_fp.abs().amax(dim=-1) / 7.0).clamp_min(1e-8)
            q_k = (k_fp / k_scale.unsqueeze(-1)).round().clamp(-8, 7).to(torch.int8)
            q_v = (v_fp / v_scale.unsqueeze(-1)).round().clamp(-8, 7).to(torch.int8)
            k_packed = (q_k[..., :half] & 0x0F) | ((q_k[..., half:] & 0x0F) << 4)
            v_packed = (q_v[..., :half] & 0x0F) | ((q_v[..., half:] & 0x0F) << 4)
            self.k_cache[index][0, :, start:end, :].copy_(k_packed)
            self.v_cache[index][0, :, start:end, :].copy_(v_packed)
            self.k_scale[index][0, :, start:end].copy_(k_scale)
            self.v_scale[index][0, :, start:end].copy_(v_scale)
        self._hyquant_quant_len = end
        self._hyquant_staging_len = 0

    def _fill_step_state(self, length: int) -> None:
        self.position.fill_(length - 1)
        self.valid_len.fill_(length)

    def _warm(self) -> None:
        """Run one eager decode step so the first capture sees bound kernels.

        Quantized runtime modules build their kernels/runners on first use, and
        that setup is not always capture-safe. The eager step is a real decode
        step, so it overwrites one KV-cache slot; that slot is snapshotted and
        restored because a caller may capture after a prefill.
        """

        if self._warmed:
            return
        saved_token = self.token.clone()
        slot = min(max(self.length, 1), self.max_cache_len) - 1
        saved_k = [cache[:, :, slot].clone() for cache in self.k_cache]
        saved_v = [cache[:, :, slot].clone() for cache in self.v_cache]
        saved_ks = (
            [scale[:, :, slot].clone() for scale in self.k_scale]
            if self._kv_quant in {"int8", "int4", "oscar", "hyquant", "hyquant_oscar"}
            else []
        )
        saved_vs = (
            [scale[:, :, slot].clone() for scale in self.v_scale]
            if self._kv_quant in {"int8", "int4", "oscar", "hyquant", "hyquant_oscar"}
            else []
        )
        saved_staging_len = (
            self._hyquant_staging_len
            if self._kv_quant in {"hyquant", "hyquant_oscar"}
            else 0
        )
        self._fill_step_state(slot + 1)
        with torch.inference_mode():
            self._decode_body()
            torch.cuda.synchronize()
        for index in range(self.num_layers):
            self.k_cache[index][:, :, slot] = saved_k[index]
            self.v_cache[index][:, :, slot] = saved_v[index]
            if self._kv_quant in {"int8", "int4", "oscar", "hyquant", "hyquant_oscar"}:
                self.k_scale[index][:, :, slot] = saved_ks[index]
                self.v_scale[index][:, :, slot] = saved_vs[index]
        if self._kv_quant in {"hyquant", "hyquant_oscar"}:
            self._hyquant_staging_len = saved_staging_len
        self.token.copy_(saved_token)
        self._warmed = True

    def capture(self) -> None:
        """Capture (or reuse) the single decode graph."""

        if self._graphs:
            return
        if self._kv_quant in {"hyquant", "hyquant_oscar"}:
            # Anchor lengths change token by token; this path needs a dynamic
            # valid-length kernel contract before it can use one static graph.
            return
        self._warm()
        saved_token = self.token.clone()
        saved_staging_len = (
            self._hyquant_staging_len
            if self._kv_quant in {"hyquant", "hyquant_oscar"}
            else 0
        )
        graph = torch.cuda.CUDAGraph()
        try:
            with torch.inference_mode():
                with torch.cuda.graph(graph):
                    self._decode_body()
                torch.cuda.synchronize()
        finally:
            # Capture advanced the token buffer once; restore it so the first
            # replay starts from the same token.
            self.token.copy_(saved_token)
            if self._kv_quant in {"hyquant", "hyquant_oscar"}:
                self._hyquant_staging_len = saved_staging_len
        self._graphs.append(graph)

    def capture_until(self, max_length: int) -> int:
        """Pre-capture the decode graph; the parameter is a compatibility bound."""

        if int(max_length) > self.max_cache_len:
            raise ValueError(
                f"max_length {max_length} exceeds max_cache_len {self.max_cache_len}"
            )
        self.capture()
        return self.captured_graphs

    @torch.inference_mode()
    def decode_batch(self, steps: int) -> torch.Tensor:
        """Advance ``steps`` tokens and return them as one device tensor.

        Greedy decoding needs each sampled token to pick the next input, but
        that input only has to reach the *device*: the graph already writes it
        in place. Replaying a batch and reading the tokens back once therefore
        removes one device-to-host synchronization per token at the cost of a
        small readback overrun past EOS. Callers that stop on EOS truncate the
        returned tokens; ``decode_steps`` still counts every replay.
        """

        if steps < 1:
            raise ValueError("decode_batch steps must be positive")
        if self.length + steps > self.max_cache_len:
            raise ValueError(f"decode exceeds max_cache_len {self.max_cache_len}")
        if self._kv_quant in {"hyquant", "hyquant_oscar"}:
            tokens = torch.empty(steps, dtype=torch.long, device=self.token.device)
            for index in range(steps):
                self._flush_hyquant_staging()
                length = self.length + 1
                self._fill_step_state(length)
                self._decode_body()
                self.length = length
                self.decode_steps += 1
                tokens[index].copy_(self.token.reshape(()))
            return tokens
        if not self._graphs:
            self.capture()
        tokens = torch.empty(steps, dtype=torch.long, device=self.token.device)
        graph = self._graphs[0]
        for index in range(steps):
            length = self.length + 1
            self._fill_step_state(length)
            graph.replay()
            self.length = length
            self.decode_steps += 1
            tokens[index].copy_(self.token.reshape(()))
        return tokens

    @torch.inference_mode()
    def decode_step(self) -> int:
        """Advance exactly one token and return it."""

        return int(self.decode_batch(1)[0].item())

    # --------------------------------------------------------------- generate
    @torch.inference_mode()
    def generate(
        self,
        input_ids: torch.Tensor,
        *,
        max_new_tokens: int,
        eos_token_ids: Iterable[int] = (),
        warm_buckets: bool = False,
    ) -> GraphDecodeResult:
        """Greedy decode; ``token_ids`` excludes the prompt tokens."""

        if max_new_tokens < 1:
            raise ValueError("max_new_tokens must be positive")
        eos = {int(token) for token in eos_token_ids}
        prompt_tokens = int(input_ids.shape[1])
        if prompt_tokens + max_new_tokens > self.max_cache_len:
            raise ValueError(
                "prompt plus max_new_tokens exceeds max_cache_len "
                f"({prompt_tokens} + {max_new_tokens} > {self.max_cache_len})"
            )
        if warm_buckets or not self._graphs:
            self.capture()
        steps_before = self.decode_steps
        first = self.prefill(input_ids)
        tokens: list[int] = [first]
        hit_eos = first in eos
        while len(tokens) < max_new_tokens and not hit_eos:
            take = min(self._readback_chunk, max_new_tokens - len(tokens))
            for token in self.decode_batch(take).tolist():
                tokens.append(token)
                if token in eos:
                    hit_eos = True
                    break
        return GraphDecodeResult(
            token_ids=tokens,
            prefill_tokens=prompt_tokens,
            decode_steps=self.decode_steps - steps_before,
            captured_graphs=self.captured_graphs,
            hit_eos=hit_eos,
        )


__all__ = ["CudaGraphDecodeSession", "GraphDecodeResult"]
