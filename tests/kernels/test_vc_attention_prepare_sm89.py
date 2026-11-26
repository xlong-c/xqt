"""Check the packed short-sequence VC preparation contract."""

import pytest
import torch


@pytest.mark.parametrize(
    ("length", "query_tile"), [(256, 128), (1025, 128), (2049, 64)]
)
def test_fused_short_vc_attention_preparation(length, query_tile):
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (8, 9):
        pytest.skip("requires SM89 CUDA")
    pytest.importorskip("triton")
    from xqt.kernels.ops._impl.triton.vc_attention_prepare_sm89 import (
        prepare_short_vc_attention,
    )

    generator = torch.Generator(device="cuda").manual_seed(314)
    shape = (2, 2, length, 128)
    query, key, value = [
        torch.randn(shape, device="cuda", dtype=torch.bfloat16, generator=generator)
        for _ in range(3)
    ]
    key[..., 0].add_(2)
    key[..., 1].fill_(-3)
    value[..., 0].zero_()
    packed = prepare_short_vc_attention(query, key, value, query_tile=query_tile)
    separate_mean = prepare_short_vc_attention(
        query, key, value, query_tile=query_tile, fuse_mean=False
    )
    torch.testing.assert_close(packed[-1], key.mean(2, keepdim=True), atol=0, rtol=0)
    for fused, baseline in zip(packed, separate_mean, strict=True):
        assert torch.equal(fused.view(torch.uint8), baseline.view(torch.uint8))

    q_int8, q_scale, k_int8, k_scale, v_fp8, v_scale, v_residual, _ = packed
    assert q_int8.shape == k_int8.shape == shape
    assert (
        q_scale.shape[-1] == ((length + query_tile - 1) // query_tile) * query_tile // 4
    )
    assert k_scale.shape[-1] == ((length + 63) // 64) * 4
    assert (k_int8[..., 1] == 0).all()

    # Check the value permutation against the BF16 input before recovering the residual.
    tile_order = torch.tensor(
        [0, 1, 8, 9, 2, 3, 10, 11, 4, 5, 12, 13, 6, 7, 14, 15], device="cuda"
    )
    padded = v_fp8.size(-1)
    source = torch.nn.functional.pad(
        value.float().transpose(2, 3), (0, padded - length)
    )
    source = source.reshape(2, 2, 128, -1, 16).index_select(-1, tile_order).flatten(-2)
    restored = v_fp8.float() * v_scale[..., None]
    torch.testing.assert_close(
        (source - restored).sum(-1) / length, v_residual, atol=1e-7, rtol=0
    )
    assert (v_fp8.float()[:, :, 0] == 0).all()
