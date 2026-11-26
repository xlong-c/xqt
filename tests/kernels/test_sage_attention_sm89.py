import pytest
import torch
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from xqt.kernels.ops.attention import sage_attention_sm89 as sage_attention_forward_cuda

requires_sm89 = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (8, 9),
    reason="requires Ada SM89",
)


@requires_sm89
@pytest.mark.parametrize(
    "dtype,dim,queries,keys,causal,smooth,scale",
    [
        (torch.bfloat16, 128, 137, 193, False, True, None),
        (torch.float16, 64, 65, 17, True, False, None),
        (torch.bfloat16, 64, 121, 89, True, True, 0.075),
        (torch.float16, 128, 37, 129, False, False, None),
        (torch.bfloat16, 128, 1, 3, True, True, 0.0),
    ],
)
def test_sage_matches_fp32_sdpa(dtype, dim, queries, keys, causal, smooth, scale):
    generator = torch.Generator(device="cuda").manual_seed(1729)
    q = torch.randn((2, 4, queries, dim), device="cuda", dtype=dtype, generator=generator)
    k = torch.randn((2, 2, keys, dim), device="cuda", dtype=dtype, generator=generator)
    v = torch.randn(k.shape, device="cuda", dtype=dtype, generator=generator)
    if smooth:
        k += torch.linspace(-2, 2, dim, device="cuda").to(dtype)
    actual = sage_attention_forward_cuda(q, k, v, is_causal=causal, smooth_k=smooth, scale=scale)
    with sdpa_kernel(SDPBackend.MATH):
        expected = F.scaled_dot_product_attention(
            q.float(), k.float(), v.float(), is_causal=causal, enable_gqa=True, scale=scale,
        )
    assert actual.shape == q.shape and actual.dtype == dtype
    assert torch.isfinite(actual).all()
    assert (actual.float() - expected).norm() / expected.norm() < 0.055


@requires_sm89
def test_sage_cuda_stream_and_zero_input():
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        q, k, v = [torch.zeros((1, 2, 67, 64), device="cuda", dtype=torch.float16) for _ in range(3)]
        x = sage_attention_forward_cuda(q, k, v)
        v.fill_(2)
        y = sage_attention_forward_cuda(q, k, v)
    stream.synchronize()
    assert torch.count_nonzero(x) == 0
    torch.testing.assert_close(y, torch.full_like(y, 2), rtol=0, atol=0)


@requires_sm89
def test_sage_fp16_pv_with_equal_logits_and_large_values():
    q = torch.zeros((1, 1, 131, 128), device="cuda", dtype=torch.float16)
    k = torch.zeros((1, 1, 1025, 128), device="cuda", dtype=torch.float16)
    v = torch.full_like(k, 60000)
    out = sage_attention_forward_cuda(q, k, v)
    torch.testing.assert_close(out, torch.full_like(q, 60000), rtol=0.001, atol=0)


@requires_sm89
def test_sage_cuda_graph_replay():
    q, k, v = [torch.randn((1, 1, 65, 64), device="cuda", dtype=torch.bfloat16) for _ in range(3)]
    reference = sage_attention_forward_cuda(q, k, v)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = sage_attention_forward_cuda(q, k, v)
    graph.replay()
    torch.testing.assert_close(out, reference, rtol=0, atol=0)
    v.zero_()
    graph.replay()
    assert torch.count_nonzero(out) == 0


def test_sage_cpu_rejects_invalid_contract():
    valid = torch.empty((1, 2, 17, 64), dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="matching K/V"):
        sage_attention_forward_cuda(valid, valid, valid[..., :-1].contiguous())
    with pytest.raises(ValueError, match="contiguous"):
        sage_attention_forward_cuda(valid.transpose(1, 2), valid, valid)
    with pytest.raises(ValueError, match="inference only"):
        sage_attention_forward_cuda(valid.requires_grad_(), valid, valid)
