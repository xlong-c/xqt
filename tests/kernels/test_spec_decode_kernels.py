"""Spec-decode kernel tests: multi-row verify attention and RoPE/KV scatter."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from xqt.core.errors import XQTBackendError
from xqt.kernels.ops._impl.triton.spec_decode_kernels import (
    decode_attention_rows_forward_triton,
    rope_write_qkv_rows_int8_triton,
    rope_write_qkv_rows_triton,
    rows_attention_tile,
)

requires_cuda = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="spec decode kernels require CUDA"
)

HEADS = 8
KV_HEADS = 2
HEAD_DIM = 64
MAX_LEN = 256


@requires_cuda
def test_swiglu_true_int8_handles_fused_projection_row_stride() -> None:
    from xqt.kernels.ops._impl.triton.decode_kernels import (
        swiglu_true_int8_triton,
    )

    torch.manual_seed(31)
    rows, cols = 2, 256
    fused = torch.randn(rows, 2 * cols, device="cuda", dtype=torch.bfloat16)
    gate, up = fused.split(cols, dim=-1)
    assert gate.stride(0) == 2 * cols
    assert up.stride(0) == 2 * cols

    got_q, got_scale = swiglu_true_int8_triton(gate, up)
    for row in range(rows):
        expected_q, expected_scale = swiglu_true_int8_triton(
            gate[row : row + 1], up[row : row + 1]
        )
        torch.testing.assert_close(got_q[row], expected_q[0], rtol=0, atol=0)
        torch.testing.assert_close(got_scale[row], expected_scale[0], rtol=0, atol=0)


@requires_cuda
@pytest.mark.parametrize("rows", [1, 4, 8, 16])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_rows_simt_matches_single_step_exactly(rows: int, dtype: torch.dtype) -> None:
    from xqt.kernels.ops._impl.triton.decode_kernels import (
        decode_attention_forward_triton,
    )

    torch.manual_seed(42)
    q = torch.randn(1, HEADS, rows, HEAD_DIM, device="cuda", dtype=dtype)
    k = torch.randn(1, KV_HEADS, MAX_LEN, HEAD_DIM, device="cuda", dtype=dtype)
    v = torch.randn_like(k)
    # Different, non-aligned split boundaries expose the former shared-row-max
    # partition and BF16-probability discrepancy in the TC verifier.
    lengths = torch.arange(rows, device="cuda", dtype=torch.int32) * 13 + 1
    got = decode_attention_rows_forward_triton(
        q, k, v, lengths, splits=16, implementation="simt"
    )
    for row in range(rows):
        expected = decode_attention_forward_triton(
            q[:, :, row : row + 1], k, v, lengths[row : row + 1], splits=16
        )
        torch.testing.assert_close(got[:, row], expected[0, :, 0], rtol=0, atol=0)


@requires_cuda
def test_rows_simt_tile_choice_is_length_invariant_and_exact() -> None:
    """The verifier tile must stay interchangeable with the AR tile.

    The split width is ``cdiv(valid_len, splits)``. A tile narrower than that
    regroups the reduction, which silently changes the target's greedy choice,
    so every split width up to the AR tile is compared elementwise.
    """
    from xqt.kernels.ops._impl.triton.decode_kernels import (
        decode_attention_forward_triton,
    )

    torch.manual_seed(7)
    heads, kv_heads, head_dim, max_len, rows = 8, 2, 64, 1024, 8
    q = torch.randn(1, heads, rows, head_dim, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(1, kv_heads, max_len, head_dim, device="cuda", dtype=torch.bfloat16)
    v = torch.randn_like(k)
    for base in [1, 14, 31, 32, 33, 63, 64, 65, 127, 200, 511, 512, 513, 700, 1016]:
        lengths = (base + torch.arange(rows, device="cuda")).to(torch.int32)
        if int(lengths.max()) > max_len:
            continue
        got = decode_attention_rows_forward_triton(
            q, k, v, lengths, splits=16, implementation="simt"
        )
        for row in range(rows):
            expected = decode_attention_forward_triton(
                q[:, :, row : row + 1], k, v, lengths[row : row + 1], splits=16
            )
            torch.testing.assert_close(
                got[:, row],
                expected[0, :, 0],
                rtol=0,
                atol=0,
                msg=f"row {row} with valid_len {int(lengths[row])}",
            )


@requires_cuda
@pytest.mark.parametrize("rows", [1, 2, 4, 8])
def test_rows_attention_matches_per_row_sdpa(rows: int) -> None:
    torch.manual_seed(0)
    valid = torch.tensor(
        [5, 17, 33, 129, 200, 64, 7, 256][:rows],
        dtype=torch.int32,
        device="cuda",
    )
    q = torch.randn(1, HEADS, rows, HEAD_DIM, dtype=torch.bfloat16, device="cuda")
    k = torch.randn(1, KV_HEADS, MAX_LEN, HEAD_DIM, dtype=torch.bfloat16, device="cuda")
    v = torch.randn(1, KV_HEADS, MAX_LEN, HEAD_DIM, dtype=torch.bfloat16, device="cuda")

    got = decode_attention_rows_forward_triton(q, k, v, valid, splits=4)
    for row in range(rows):
        length = int(valid[row])
        ref = F.scaled_dot_product_attention(
            q[:, :, row : row + 1],
            k[:, :, :length],
            v[:, :, :length],
            enable_gqa=True,
        )
        torch.testing.assert_close(
            got[:, row : row + 1].float(), ref[0].float(), atol=2e-2, rtol=2e-2
        )


@requires_cuda
def test_rows_int8_attention_matches_single_step_tc() -> None:
    from xqt.kernels.ops._impl.triton.decode_kernels import (
        decode_attention_forward_triton_tc,
    )

    torch.manual_seed(19)
    rows, max_len = 4, MAX_LEN
    q = torch.randn(1, HEADS, rows, HEAD_DIM, device="cuda", dtype=torch.bfloat16)
    k_fp = torch.randn(1, KV_HEADS, max_len, HEAD_DIM, device="cuda", dtype=torch.bfloat16)
    v_fp = torch.randn_like(k_fp)
    k_scale = k_fp.float().abs().amax(-1).clamp_min(1e-8) / 127.0
    v_scale = v_fp.float().abs().amax(-1).clamp_min(1e-8) / 127.0
    k = (k_fp.float() / k_scale.unsqueeze(-1)).round().clamp(-128, 127).to(torch.int8)
    v = (v_fp.float() / v_scale.unsqueeze(-1)).round().clamp(-128, 127).to(torch.int8)
    valid = torch.tensor([5, 17, 129, 200], dtype=torch.int32, device="cuda")

    got = decode_attention_rows_forward_triton(
        q,
        k,
        v,
        valid,
        splits=4,
        implementation="tc",
        k_scale=k_scale,
        v_scale=v_scale,
    )
    for row in range(rows):
        expected = decode_attention_forward_triton_tc(
            q[:, :, row : row + 1],
            k,
            v,
            valid[row : row + 1],
            k_scale=k_scale,
            v_scale=v_scale,
            splits=4,
        )
        torch.testing.assert_close(
            got[:, row].float(), expected[0, :, 0].float(), atol=1e-2, rtol=1e-2
        )


@requires_cuda
def test_rope_write_qkv_rows_matches_hf_rotation() -> None:
    torch.manual_seed(3)
    rows = 4
    start = 17
    qkv = torch.randn(1, HEADS + 2 * KV_HEADS, rows, HEAD_DIM, device="cuda")
    cos = torch.randn(MAX_LEN, HEAD_DIM, device="cuda", dtype=torch.bfloat16)
    sin = torch.randn(MAX_LEN, HEAD_DIM, device="cuda", dtype=torch.bfloat16)
    k_cache = torch.zeros(
        1, KV_HEADS, MAX_LEN, HEAD_DIM, dtype=torch.bfloat16, device="cuda"
    )
    v_cache = torch.zeros(
        1, KV_HEADS, MAX_LEN, HEAD_DIM, dtype=torch.bfloat16, device="cuda"
    )
    q_out = torch.empty_like(qkv[:, :HEADS])
    position = torch.tensor([start], dtype=torch.long, device="cuda")

    rope_write_qkv_rows_triton(
        qkv[:, :HEADS],
        qkv[:, HEADS : HEADS + KV_HEADS],
        qkv[:, HEADS + KV_HEADS :],
        cos,
        sin,
        q_out,
        k_cache,
        v_cache,
        position,
    )

    def rotate(x: torch.Tensor) -> torch.Tensor:
        half = x.shape[-1] // 2
        x1, x2 = x[..., :half], x[..., half:]
        return torch.cat((-x2, x1), dim=-1)

    for row in range(rows):
        pos = start + row
        for head in range(HEADS):
            ref = (
                qkv[0, head, row].float() * cos[pos].float()
                + rotate(qkv[0, head, row]).float() * sin[pos].float()
            )
            torch.testing.assert_close(
                q_out[0, head, row].float(), ref, rtol=2e-2, atol=2e-2
            )
        for head in range(KV_HEADS):
            ref_k = (
                qkv[0, HEADS + head, row].float() * cos[pos].float()
                + rotate(qkv[0, HEADS + head, row]).float() * sin[pos].float()
            )
            torch.testing.assert_close(
                k_cache[0, head, pos].float(), ref_k, rtol=2e-2, atol=2e-2
            )
            torch.testing.assert_close(
                v_cache[0, head, pos].float(),
                qkv[0, HEADS + KV_HEADS + head, row].float(),
                rtol=2e-2,
                atol=2e-2,
            )


@requires_cuda
def test_rope_write_qkv_rows_accepts_the_fused_projection_layout() -> None:
    """The projection's rows-major output must feed RoPE without a copy.

    ``_project_qkv_w4a8`` hands the verifier ``[1, ROWS, heads, head_dim]``, whose
    view as ``[1, heads, ROWS, head_dim]`` is strided: a ``reshape`` into the
    kernel's old flattening would silently materialise a copy of every q/k/v on
    every layer. The kernel now takes head and row strides, so both layouts must
    produce identical q_out and cache writes.
    """
    torch.manual_seed(5)
    rows, start = 4, 17
    q = torch.randn(1, rows, HEADS, HEAD_DIM, device="cuda")
    k = torch.randn(1, rows, KV_HEADS, HEAD_DIM, device="cuda")
    v = torch.randn(1, rows, KV_HEADS, HEAD_DIM, device="cuda")
    cos = torch.randn(MAX_LEN, HEAD_DIM, device="cuda", dtype=torch.bfloat16)
    sin = torch.randn(MAX_LEN, HEAD_DIM, device="cuda", dtype=torch.bfloat16)
    position = torch.tensor([start], dtype=torch.long, device="cuda")

    def run(q, k, v):
        k_cache = torch.zeros(
            1, KV_HEADS, MAX_LEN, HEAD_DIM, dtype=torch.bfloat16, device="cuda"
        )
        v_cache = torch.zeros_like(k_cache)
        q_out = torch.empty(1, HEADS, rows, HEAD_DIM, device="cuda", dtype=q.dtype)
        rope_write_qkv_rows_triton(
            q, k, v, cos, sin, q_out, k_cache, v_cache, position
        )
        return q_out, k_cache, v_cache

    strided = run(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2))
    contiguous = run(
        q.transpose(1, 2).contiguous(),
        k.transpose(1, 2).contiguous(),
        v.transpose(1, 2).contiguous(),
    )
    for got, expected in zip(strided, contiguous):
        torch.testing.assert_close(got, expected, rtol=0, atol=0)
    # The strided call must not have written into a temporary.
    assert strided[1].abs().sum() > 0 and strided[2].abs().sum() > 0


@requires_cuda
def test_rope_write_qkv_rows_int8_matches_tokenwise_quantization() -> None:
    torch.manual_seed(23)
    rows, start = 4, 17
    q = torch.randn(1, rows, HEADS, HEAD_DIM, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(1, rows, KV_HEADS, HEAD_DIM, device="cuda", dtype=torch.bfloat16)
    v = torch.randn_like(k)
    cos = torch.randn(MAX_LEN, HEAD_DIM, device="cuda", dtype=torch.bfloat16)
    sin = torch.randn_like(cos)
    k_cache = torch.zeros(1, KV_HEADS, MAX_LEN, HEAD_DIM, dtype=torch.int8, device="cuda")
    v_cache = torch.zeros_like(k_cache)
    k_scale = torch.zeros(1, KV_HEADS, MAX_LEN, dtype=torch.float32, device="cuda")
    v_scale = torch.zeros_like(k_scale)
    q_out = torch.empty(1, HEADS, rows, HEAD_DIM, device="cuda", dtype=q.dtype)
    position = torch.tensor([start], dtype=torch.long, device="cuda")

    rope_write_qkv_rows_int8_triton(
        q.transpose(1, 2),
        k.transpose(1, 2),
        v.transpose(1, 2),
        cos,
        sin,
        q_out,
        k_cache,
        v_cache,
        k_scale,
        v_scale,
        position,
    )
    half = HEAD_DIM // 2
    for row in range(rows):
        pos = start + row
        rotate = lambda x: torch.cat((-x[..., half:], x[..., :half]), dim=-1)
        q_ref = q[0, row].float() * cos[pos].float() + rotate(q[0, row].float()) * sin[pos].float()
        torch.testing.assert_close(q_out[0, :, row].float(), q_ref, atol=2e-2, rtol=2e-2)
        k_ref = (
            k[0, row] * cos[pos] + rotate(k[0, row]) * sin[pos]
        ).float()
        k_expected_scale = k_ref.abs().amax(-1).clamp_min(1e-8) / 127.0
        v_ref = v[0, row].float()
        v_expected_scale = v_ref.abs().amax(-1).clamp_min(1e-8) / 127.0
        torch.testing.assert_close(k_scale[0, :, pos], k_expected_scale, atol=3e-4, rtol=1e-2)
        torch.testing.assert_close(v_scale[0, :, pos], v_expected_scale, atol=3e-4, rtol=1e-2)
        torch.testing.assert_close(
            k_cache[0, :, pos].float() * k_scale[0, :, pos, None],
            k_ref,
            atol=5e-2,
            rtol=5e-2,
        )
        torch.testing.assert_close(
            v_cache[0, :, pos].float() * v_scale[0, :, pos, None],
            v_ref,
            atol=5e-2,
            rtol=5e-2,
        )


@requires_cuda
def test_rope_write_qkv_rows_rejects_a_strided_q_out() -> None:
    rows, start = 2, 3
    q = torch.randn(1, HEADS, rows, HEAD_DIM, device="cuda")
    k = torch.randn(1, KV_HEADS, rows, HEAD_DIM, device="cuda")
    v = torch.randn(1, KV_HEADS, rows, HEAD_DIM, device="cuda")
    cos = torch.randn(MAX_LEN, HEAD_DIM, device="cuda", dtype=torch.bfloat16)
    sin = torch.randn(MAX_LEN, HEAD_DIM, device="cuda", dtype=torch.bfloat16)
    k_cache = torch.zeros(
        1, KV_HEADS, MAX_LEN, HEAD_DIM, dtype=torch.bfloat16, device="cuda"
    )
    v_cache = torch.zeros_like(k_cache)
    q_out = torch.empty(1, rows, HEADS, HEAD_DIM, device="cuda").transpose(1, 2)
    position = torch.tensor([start], dtype=torch.long, device="cuda")
    with pytest.raises(XQTBackendError):
        rope_write_qkv_rows_triton(q, k, v, cos, sin, q_out, k_cache, v_cache, position)


@requires_cuda
def test_rows_simt_tile_follows_the_declared_valid_budget() -> None:
    """A declared valid-length ceiling lets the tile shrink without losing exactness.

    Lanes past a split are exact neutral elements, so any tile that covers
    ``cdiv(valid_len, splits)`` reduces exactly like AR's single pass. The budget
    replaces the cache capacity as the length the tile must cover; past the budget
    the reduction regroups, which is why the session raises on that case instead of
    trusting it.
    """
    from xqt.kernels.ops._impl.triton.decode_kernels import (
        decode_attention_forward_triton,
    )

    heads, kv_heads, head_dim, max_len, rows, splits = 8, 2, 64, 1024, 8, 16
    budget = 512
    assert rows_attention_tile(splits, max_len) == 64  # historical default
    assert rows_attention_tile(splits, max_len, budget) == 32
    assert rows_attention_tile(splits, max_len, 256) == 16
    assert rows_attention_tile(4, max_len) == 128  # coarse splits keep the AR tile

    torch.manual_seed(13)
    q = torch.randn(1, heads, rows, head_dim, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(1, kv_heads, max_len, head_dim, device="cuda", dtype=torch.bfloat16)
    v = torch.randn_like(k)
    bases = list(range(1, 64)) + list(range(64, budget + 1, 17))
    for base in bases:
        lengths = (base + torch.arange(rows, device="cuda")).to(torch.int32)
        if int(lengths.max()) > budget:
            continue
        got = decode_attention_rows_forward_triton(
            q, k, v, lengths, splits=splits, implementation="simt",
            valid_len_budget=budget,
        )
        for row in range(rows):
            expected = decode_attention_forward_triton(
                q[:, :, row : row + 1], k, v, lengths[row : row + 1], splits=splits
            )
            torch.testing.assert_close(
                got[:, row],
                expected[0, :, 0],
                rtol=0,
                atol=0,
                msg=f"budget {budget}: row {row} with valid_len {int(lengths[row])}",
            )
