from pathlib import Path

import pytest
import torch
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from xqt.core.errors import XQTBackendError
from xqt.kernels.ops.attention import build_vc_attention_library, vc_attention


@pytest.fixture(scope="module")
def library(tmp_path_factory: pytest.TempPathFactory) -> Path:
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (8, 9):
        pytest.skip("requires SM89 CUDA")
    pytest.importorskip("tvm_ffi")
    path = tmp_path_factory.mktemp("vc_attention") / "vc_attention.so"
    assert build_vc_attention_library(path) == path
    assert path.read_bytes()[:4] == b"\x7fELF"
    return path


@pytest.mark.parametrize(
    "dtype,q_len,kv_len,causal,smooth_v",
    [
        (torch.bfloat16, 65, 97, False, False),
        (torch.bfloat16, 65, 96, False, False),
        (torch.float16, 19, 64, False, False),
        (torch.float16, 67, 31, False, True),
        (torch.bfloat16, 35, 97, True, True),
        (torch.float16, 129, 69, True, False),
    ],
)
def test_vc_attention_sdpa(library, dtype, q_len, kv_len, causal, smooth_v):
    generator = torch.Generator("cuda").manual_seed(1729)

    def inputs(heads, length):
        return torch.randn(2, length, heads, 128, dtype=dtype, device="cuda", generator=generator).transpose(1, 2)

    q = inputs(4, q_len)
    k = inputs(2, kv_len)
    v = inputs(2, kv_len)
    result = vc_attention(q, k, v, is_causal=causal, smooth_v=smooth_v, library=library)
    with sdpa_kernel(SDPBackend.MATH):
        expected = F.scaled_dot_product_attention(
            q.float(), k.float(), v.float(), is_causal=causal, enable_gqa=True
        )
    assert result.shape == q.shape and result.dtype == dtype
    assert (result.float() - expected).norm() / expected.norm() < 0.075


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("kv_len", [4096, 4097, 4127])
def test_vc_attention_long_interleaved_qk(library, dtype, kv_len):
    generator = torch.Generator("cuda").manual_seed(8675309)
    q, k, v = [
        torch.randn((1, 1, length, 128), dtype=dtype, device="cuda", generator=generator)
        for length in (4097, kv_len, kv_len)
    ]
    output = vc_attention(q, k, v, library=library)
    # Check the last partial query CTA as well as full query tiles.
    index = torch.arange(0, q.shape[2], 64, device=q.device)
    with sdpa_kernel(SDPBackend.MATH):
        reference = F.scaled_dot_product_attention(q[:, :, index].float(), k.float(), v.float())
    assert (output[:, :, index].float() - reference).norm() / reference.norm() < 0.075


def test_vc_attention_long_tail_does_not_enter_denominator(library):
    q = torch.zeros((1, 1, 4096, 128), device="cuda", dtype=torch.bfloat16)
    k = torch.zeros((1, 1, 4097, 128), device=q.device, dtype=q.dtype)
    v = torch.ones_like(k)
    result = vc_attention(q, k, v, library=library)
    # With equal scores and V=1, the output is 1 only when numerator and
    # denominator see the same valid keys. Zero-padded V cannot hide a mask bug.
    torch.testing.assert_close(result, torch.ones_like(q), rtol=0, atol=0)


@pytest.mark.parametrize(
    "dtype,length",
    [(torch.bfloat16, 4097), (torch.float16, 4097), (torch.bfloat16, 32769)],
)
def test_vc_attention_long_pv_fragment_order(library, dtype, length):
    # Distinct token weights and channels expose a permutation of either
    # operand, including the long BF16 matrix-load path and the masked tail.
    device = "cuda"
    q = torch.zeros((1, 2, length, 128), device=device, dtype=dtype)
    q[0, 0, :, 0] = 2
    q[0, 1, :, 0] = -2
    positions = torch.arange(length, device=device)
    tokens = positions % 32
    pattern = (tokens.float() - 16) * 3
    channel_group = positions // 32 % 4
    channels = channel_group * 32 + (tokens + channel_group) % 32
    channels[-1] = (channels[-1] + 1) % 128
    k = torch.zeros((1, 1, length, 128), device=device, dtype=dtype)
    k[0, 0, :, 0] = pattern
    v = torch.zeros_like(k)
    v[0, 0, positions, channels] = 1
    out = vc_attention(q, k, v, library=library)

    ks = 48 / 448
    quantized = (pattern / ks).to(torch.float8_e4m3fn).float() * ks
    scores = torch.tensor([2, -2], device=device)[:, None] * quantized / (128**0.5)
    bits = (11.541560327 * (scores - scores.amax(dim=-1, keepdim=True)) + 119.65).round().clamp(0, 120)
    weights = bits.to(torch.uint8).view(torch.float8_e4m3fn).float()
    reference = torch.zeros((2, 128), device=device)
    reference.scatter_add_(1, channels.expand(2, -1), weights)
    reference /= reference.sum(dim=-1, keepdim=True)
    torch.testing.assert_close(
        out[0, :, [0, length // 2, length - 1], :], reference[:, None, :].expand(-1, 3, -1).to(dtype),
        rtol=0.008, atol=1e-5,
    )


def test_exact_expcast_encoding_and_running_max(library):
    q = torch.zeros(1, 1, 1, 128, dtype=torch.float16, device="cuda")
    q[..., 0] = 1
    k = torch.zeros(1, 1, 69, 128, dtype=q.dtype, device=q.device)
    k[0, 0, :, 0] = torch.linspace(-110, 60, 69, device=q.device)
    gen = torch.Generator("cuda").manual_seed(123)
    v = torch.randn(k.shape, dtype=k.dtype, device=k.device, generator=gen)

    def quantize(t):
        scale = (t.abs().max() / 448).clamp_min(1e-30)
        codes = (t * scale.reciprocal()).clamp(-448, 448).to(torch.float8_e4m3fn)
        return codes.float(), scale

    q_codes, qs = quantize(q.reshape(1, 128).float())
    result = torch.zeros_like(q_codes)
    total, maximum = 0.0, float("-inf")
    for k_tile, v_tile in zip(k.reshape(-1, 128).split(32), v.reshape(-1, 128).split(32)):
        k_codes, ks = quantize(k_tile.float())
        v_codes, vs = quantize(v_tile.float())
        scores = (q_codes * k_codes).sum(dim=-1) * (qs * ks * (128 ** -0.5))
        next_max = max(maximum, scores.max().item())
        factor = torch.exp(torch.tensor(maximum - next_max)).item()
        maximum = next_max
        # Bitcast the probability codes and use exactly those values for the denominator.
        bits = ((scores - maximum) * 11.541560327 + 119.65).round().clamp(0, 120).to(torch.uint8)
        weight = bits.view(torch.float8_e4m3fn).float()
        total = total * factor + weight.sum()
        result = result * factor + (weight[:, None] * v_codes).sum(dim=0) * vs
    actual = vc_attention(q, k, v, library=library)
    torch.testing.assert_close(actual.reshape_as(result), (result / total).half(), rtol=0.002, atol=0.001)


def test_graph_replay_recomputes_value_means(library):
    q = torch.zeros(1, 1, 65, 128, dtype=torch.bfloat16, device="cuda")
    v = torch.full_like(q, 9)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        vc_attention(q, q, v, library=library, smooth_v=True)
    torch.cuda.current_stream().wait_stream(stream)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        result = vc_attention(q, q, v, library=library, smooth_v=True)
    for low, high in ((3, 68), (-7, 123)):
        v[:, :, :64].fill_(low)
        v[:, :, 64:].fill_(high)
        graph.replay()
        expected = torch.full_like(result, (64 * low + high) / 65)
        torch.testing.assert_close(result, expected, rtol=0, atol=0)


def test_unsupported_inputs_fail_before_loading_library():
    cpu = torch.empty(1, 1, 8, 128, dtype=torch.float16)
    with pytest.raises(XQTBackendError, match="SM89 CUDA"):
        vc_attention(cpu, cpu, cpu)
    with pytest.raises(ValueError, match="128"):
        vc_attention(cpu[..., :64], cpu, cpu)
    with pytest.raises(ValueError, match="inference only"):
        vc_attention(cpu.requires_grad_(), cpu, cpu)
