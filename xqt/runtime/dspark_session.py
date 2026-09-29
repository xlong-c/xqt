"""Speculative decoding driven by the official MiniCPM5-2B DSpark draft.

This wires :class:`xqt.model.dspark_draft.DSparkDraftModel` -- the released
``openbmb/MiniCPM5-2B-DSpark`` checkpoint -- into the existing CUDA-graph
verification path. Verification, acceptance and rollback are inherited from
:class:`SpecDecodeSession`; only proposal and cross-round draft state are new,
because re-implementing the accept rule would risk diverging from the gate that
proves the verified stream matches single-step greedy decoding.

What makes the official draft different from the training-free drafters: it does
not read one hidden vector, it *attends over the target's own representations*.
Each round the target model's outputs from layers ``[1, 10, 20, 30, 39]`` are
projected through the draft's ``fc`` and turned into K/V, so the draft's
attention sees the whole context the way the target does.

Per-round shape chain::

    target verify rows [rows, 5*2048]        (captured by the decode session)
      -> project_target_hidden -> ctx_kv     (draft KV cache, positions base+1..)
    block [anchor, mask x 6] at base..base+6
      -> 5 draft layers over (ctx KV ++ block) -> hidden [7, 2048]
      -> target lm_head -> base logits
      -> rank-256 Markov chain -> 7 draft tokens
      -> 8-row verify (inherited)

Cache validity invariant: before a round, the draft KV cache holds valid
entries for ``[0, base)`` where ``base`` is the position of ``tokens[-1]``; the
block itself supplies the K/V for ``base``. After the round, the accepted rows
are committed into ``base+1 .. base+accepted``, which restores the invariant for
the next round's ``base``.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F

from xqt.core.errors import XQTBackendError
from xqt.model.dspark_draft import DSparkDraftModel, _rope_cache
from xqt.kernels.ops._impl.triton.spec_decode_kernels import (
    decode_attention_rows_forward_triton,
    rope_write_qkv_rows_triton,
)
from xqt.runtime.graph_decode import CudaGraphDecodeSession
from xqt.runtime.spec_decode import SpecDecodeSession


class DSparkSpecDecodeSession(SpecDecodeSession):
    """Greedy speculative decoding with the official DSpark draft."""

    def __init__(
        self,
        session: CudaGraphDecodeSession,
        drafter: DSparkDraftModel,
        *,
        draft_tokens: int | None = None,
    ) -> None:
        config = drafter.config
        k = int(config.block_size if draft_tokens is None else draft_tokens)
        if not 1 <= k <= config.block_size:
            raise XQTBackendError(
                f"draft_tokens must be in [1, {config.block_size}] for the "
                f"released DSpark draft; got {k}"
            )
        if session.captured_prefill is None or session.captured_rows is None:
            raise XQTBackendError(
                "DSparkSpecDecodeSession needs the target session to capture its "
                "layer outputs; build it with "
                f"capture_layer_ids={list(config.target_layer_ids)}"
            )
        super().__init__(session, draft_tokens=k, drafter=None)
        self._dspark = drafter
        self._block = k
        self._mask_token_id = int(config.mask_token_id)
        self._config = config
        features = len(config.target_layer_ids) * session.hidden_size
        if int(session.captured_prefill.shape[1]) != features:
            raise XQTBackendError(
                f"the target session captures {session.captured_prefill.shape[1]} "
                f"features per position but the draft expects {features} "
                f"(layers {list(config.target_layer_ids)})"
            )
        # The draft's own KV cache. Its K/V come from projected *target* hidden
        # states for context positions, and from the draft's own block for the
        # positions currently under speculation.
        shape = (
            1,
            config.num_key_value_heads,
            session.max_cache_len,
            config.head_dim,
        )
        self._draft_k = [
            torch.zeros(shape, dtype=torch.bfloat16, device=self._device)
            for _ in range(config.num_hidden_layers)
        ]
        self._draft_v = [
            torch.zeros(shape, dtype=torch.bfloat16, device=self._device)
            for _ in range(config.num_hidden_layers)
        ]
        self._ctx_valid = 0
        self._last_confidence: torch.Tensor | None = None
        self._primed = False

    # ------------------------------------------------------------- ctx build
    @torch.inference_mode()
    def _commit_context(self, source: torch.Tensor, low: int) -> None:
        """Project target hidden rows and write them at positions ``low..``.

        ``low`` is passed as a plain int rather than derived from a device
        tensor: reading it back would force a synchronization on every round,
        and the caller already knows it on the host.
        """

        count = int(source.shape[0])
        if count == 0:
            return
        positions = torch.arange(low, low + count, device=source.device)
        ctx_hidden = self._dspark.project_target_hidden(source)
        keys, values = self._dspark.ctx_kv(ctx_hidden, positions)
        for index in range(self._config.num_hidden_layers):
            self._draft_k[index][:, :, low : low + count] = keys[index].view(
                1, count, self._config.num_key_value_heads, self._config.head_dim
            ).transpose(1, 2)
            self._draft_v[index][:, :, low : low + count] = values[index].view(
                1, count, self._config.num_key_value_heads, self._config.head_dim
            ).transpose(1, 2)
        self._ctx_valid = max(self._ctx_valid, low + count)

    @torch.inference_mode()
    def _prime_context(self, prompt_tokens: int) -> None:
        """Build the draft KV cache for the whole prompt after prefill."""

        self._commit_context(self._session.captured_prefill[:prompt_tokens], 0)

    # ----------------------------------------------------------------- hooks
    @torch.inference_mode()
    def _propose_tokens(self, k: int, tokens: list[int]) -> list[int] | None:
        session = self._session
        if not self._primed:
            # ``super().generate`` runs prefill before the first proposal, so the
            # capture buffer is only valid now; priming here avoids paying for a
            # second prefill just to fill the draft context.
            self._prime_context(self._prompt_tokens)
            self._primed = True
        base = self._prompt_tokens + len(tokens) - 1
        anchor = tokens[-1]
        query = self._config.query_token_num

        block_ids = torch.full(
            (query,), int(self._mask_token_id), dtype=torch.long, device=self._device
        )
        block_ids[0] = anchor
        embeds = session.model.model.embed_tokens(block_ids)
        positions = torch.arange(base, base + query, device=self._device)

        head = session._lm_head_override
        if head is None:
            head = session.model.lm_head
        drafts, confidence = self._dspark.propose(
            embeds,
            positions,
            self._draft_k,
            self._draft_v,
            base,
            anchor,
            head,
        )
        self._last_confidence = confidence
        return drafts[:k]

    @torch.inference_mode()
    def _after_verify(self, *, base: int, accepted: int, rows: int) -> None:
        """Commit rows ``0 .. accepted`` of the verify window into the ctx cache.

        Row ``r`` holds the token at position ``base + r``, and its hidden state
        was produced with the correct prefix iff every draft before it survived.
        That is true for row ``0`` (the anchor, already confirmed) and for rows
        ``1 .. accepted`` (the accepted drafts), so those rows are exactly the
        ones whose target hidden states are trustworthy.

        Row ``accepted + 1`` and beyond are computed from *rejected* drafts and
        must be dropped. The next round's window starts at ``base + accepted + 1``
        and its block supplies that position, so the cache only ever has to cover
        ``[0, base + accepted + 1)`` -- which rows ``0 .. accepted`` complete.

        Note the anchor row is *not* optional: when ``accepted == 0`` it is the
        only valid row, and skipping it (as an ``accepted <= 0`` early return
        once did) leaves one position uncommitted per round, so the draft's
        context silently falls further and further behind the sequence.
        """

        self._commit_context(
            self._session.captured_rows[: accepted + 1], base
        )

    # ------------------------------------------------------------ public API
    @torch.inference_mode()
    def generate(
        self,
        input_ids: torch.Tensor,
        *,
        max_new_tokens: int,
        eos_token_ids: tuple[int, ...] = (),
        on_cache_full: str = "raise",
    ) -> tuple[list[int], dict[str, Any]]:
        """Greedy generation with the official DSpark draft."""

        self._primed = False
        self._ctx_valid = 0
        self._last_confidence = None
        self._prompt_tokens = int(input_ids.shape[1])
        tokens, stats = super().generate(
            input_ids,
            max_new_tokens=max_new_tokens,
            eos_token_ids=eos_token_ids,
            on_cache_full=on_cache_full,
        )
        stats["ctx_valid_positions"] = self._ctx_valid
        checks = getattr(self, "draft_adapter_checks", None)
        if checks:
            stats["draft_adapter_checks"] = list(checks)
        if self._last_confidence is not None:
            stats["last_draft_confidence"] = [
                float(value) for value in self._last_confidence.tolist()
            ]
        return tokens, stats


def _graph_attention_forward(
    self: Any,
    hidden: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    base: torch.Tensor,
) -> torch.Tensor:
    """Fixed-address block attention used by the causal draft graph.

    The eager implementation slices ``k_cache[:, :, :base + rows]``.  That is
    correct, but the changing slice makes the draft body unsuitable for one
    length-agnostic CUDA Graph.  Keeping the full cache address stable and
    expressing validity as a mask preserves the same bottom-right-aligned,
    bidirectional block semantics while making ``base`` a graph input.
    """

    rows = hidden.shape[0]
    q = self._norm_heads(
        self.q_proj(hidden).view(rows, self.num_heads, self.head_dim), self.q_norm
    ).view(1, rows, self.num_heads, self.head_dim).transpose(1, 2).contiguous()
    k = self._norm_heads(
        self.k_proj(hidden).view(rows, self.num_kv_heads, self.head_dim), self.k_norm
    ).view(1, rows, self.num_kv_heads, self.head_dim).transpose(1, 2).contiguous()
    v = self.v_proj(hidden).view(1, rows, self.num_kv_heads, self.head_dim).transpose(1, 2).contiguous()
    if self.v_scale is not None:
        v = v * self.v_scale
    q_out = torch.empty_like(q)
    rope_write_qkv_rows_triton(
        q,
        k,
        v,
        self._rope_cos,
        self._rope_sin,
        q_out,
        k_cache,
        v_cache,
        base,
    )
    # Triton's row kernel uses power-of-two compile-time row tiles.  The
    # released causal checkpoint has a seven-token block, so pad to eight and
    # discard the neutral query row after attention.
    padded_q = F.pad(q_out, (0, 0, 0, 8 - rows))
    valid_lens = torch.zeros(8, dtype=torch.int32, device=hidden.device)
    valid_lens.add_(base + rows)
    out = decode_attention_rows_forward_triton(
        padded_q,
        k_cache,
        v_cache,
        valid_lens,
        splits=4,
        implementation="simt",
    )
    return self.o_proj(out[:, :rows].permute(1, 0, 2).reshape(rows, self.q_size))


class GraphDSparkSpecDecodeSession(DSparkSpecDecodeSession):
    """Causal DSpark session with a graph-captured draft body.

    This adapter is for the causal checkpoints trained in XDL (their config has
    ``causal_draft=true``).  The released official checkpoint remains on
    :class:`DSparkSpecDecodeSession` until its eager context path is replaced by
    the same graph contract.  Verification and rollback are inherited unchanged.
    """

    def __init__(
        self,
        session: CudaGraphDecodeSession,
        drafter: DSparkDraftModel,
        *,
        draft_tokens: int | None = None,
    ) -> None:
        if not bool(getattr(drafter.config, "causal_draft", False)):
            raise XQTBackendError(
                "GraphDSparkSpecDecodeSession requires a causal_draft checkpoint"
            )
        super().__init__(session, drafter, draft_tokens=draft_tokens)
        self._draft_graph: torch.cuda.CUDAGraph | None = None
        self._commit_graphs: dict[int, torch.cuda.CUDAGraph] = {}
        self._graph_base = torch.zeros(1, device=self._device, dtype=torch.long)
        self._graph_anchor = torch.zeros(1, device=self._device, dtype=torch.long)
        self._commit_pos = torch.zeros(1, device=self._device, dtype=torch.long)
        self._commit_source = torch.zeros(
            (self._rows, self._config.num_target_features),
            device=self._device,
            dtype=torch.bfloat16,
        )
        self.draft_adapter_checks: list[dict[str, Any]] = []
        rope_tables = _rope_cache(self._config, self._device)
        for layer in self._dspark.layers:
            attention = layer.self_attn
            if not hasattr(attention, "_eager_forward"):
                attention._eager_forward = attention.forward
            attention._rope_cos = rope_tables[0]
            attention._rope_sin = rope_tables[1]
            attention.forward = _graph_attention_forward.__get__(attention)

    @torch.inference_mode()
    def _commit_context(self, source: torch.Tensor, low: int) -> None:
        count = int(source.shape[0])
        if count == 0:
            return
        if count > self._rows:
            super()._commit_context(source, low)
            return
        self._commit_pos.fill_(low)
        self._commit_source[:count].copy_(source)

        def body() -> None:
            positions = self._commit_pos + torch.arange(count, device=self._device)
            hidden = self._dspark.project_target_hidden(self._commit_source[:count])
            keys, values = self._dspark.ctx_kv(hidden, positions)
            for index, (key, value) in enumerate(zip(keys, values)):
                self._draft_k[index].index_copy_(
                    2,
                    positions,
                    key.view(1, count, self._config.num_key_value_heads, self._config.head_dim).transpose(1, 2),
                )
                self._draft_v[index].index_copy_(
                    2,
                    positions,
                    value.view(1, count, self._config.num_key_value_heads, self._config.head_dim).transpose(1, 2),
                )

        graph = self._commit_graphs.get(count)
        if graph is None:
            for _ in range(3):
                body()
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                body()
            torch.cuda.synchronize()
            self._commit_graphs[count] = graph
        graph.replay()
        self._ctx_valid = max(self._ctx_valid, low + count)

    @torch.inference_mode()
    def _draft_body(self) -> None:
        # The causal checkpoint was trained as a sequential draft: token i is
        # embedded, written at base+i, and becomes the input anchor for token
        # i+1.  Calling DSpark's parallel ``propose`` here looks cheaper but
        # changes the model semantics and was the source of the early parity
        # failures in the first adapter.
        head = self._session._lm_head_override
        if head is None:
            head = self._session.model.lm_head
        previous = self._graph_anchor
        drafted: list[torch.Tensor] = []
        for offset in range(self._k):
            position = self._graph_base + offset
            hidden = self._dspark.block_forward(
                self._session.model.model.embed_tokens(previous),
                position,
                self._draft_k,
                self._draft_v,
                position,
            )
            logits = head(hidden)
            previous = self._dspark.markov_head.step_logits(logits, previous).argmax(
                dim=-1
            )
            drafted.append(previous)
        self._graph_tokens = torch.stack(drafted, dim=1)

    @torch.inference_mode()
    def _propose_tokens(self, k: int, tokens: list[int]) -> list[int] | None:
        if not self._primed:
            self._prime_context(self._prompt_tokens)
            self._primed = True
        base = self._prompt_tokens + len(tokens) - 1
        self._graph_base.fill_(base)
        self._graph_anchor.fill_(tokens[-1])
        if self._draft_graph is None:
            # One live-prefix comparison protects the eager-to-graph semantic
            # adapter.  Do this before capture, because graph capture cannot
            # contain host synchronization or Python-side token conversion.
            for layer in self._dspark.layers:
                layer.self_attn.forward = layer.self_attn._eager_forward
            # Run the same sequential body eagerly on the live prefix.  This is
            # the semantic control for the graph adapter; the inherited DSpark
            # proposal path is intentionally parallel and does not apply here.
            self._draft_body()
            expected = self._graph_tokens[0].tolist()
            for layer in self._dspark.layers:
                layer.self_attn._rope_cos = _rope_cache(self._config, self._device)[0]
                layer.self_attn._rope_sin = _rope_cache(self._config, self._device)[1]
                layer.self_attn.forward = _graph_attention_forward.__get__(
                    layer.self_attn
                )
            for _ in range(3):
                self._draft_body()
            torch.cuda.synchronize()
            self._draft_graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self._draft_graph):
                self._draft_body()
            self._draft_graph.replay()
            torch.cuda.synchronize()
            actual = self._graph_tokens[0].tolist()
            check = {"base": base, "eager": expected, "graph": actual, "equal": actual == expected}
            self.draft_adapter_checks.append(check)
            if not check["equal"]:
                raise XQTBackendError(
                    "causal DSpark graph draft disagrees with eager draft: "
                    f"{check}"
                )
        else:
            self._draft_graph.replay()
        return self._graph_tokens[0].tolist()[:k]


__all__ = ["DSparkSpecDecodeSession", "GraphDSparkSpecDecodeSession"]
