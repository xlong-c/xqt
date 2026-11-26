"""BF16 preparation for the short, noncausal SM89 ExpCast probe."""

import torch
import triton
import triton.language as tl


@triton.jit
def _pack_value(
    v,
    k,
    fp8,
    scales,
    bias,
    mean,
    length: tl.constexpr,
    padded: tl.constexpr,
    rows: tl.constexpr,
    channels: tl.constexpr,
    fuse_mean: tl.constexpr,
):
    head = tl.program_id(1)
    channel = tl.program_id(0) * channels + tl.arange(0, channels)
    packed_row = tl.arange(0, rows)
    row = (
        packed_row // 16 * 16
        + packed_row % 2
        + packed_row // 2 % 2 * 8
        + packed_row // 4 % 4 * 2
    )
    src = (head * length + row[:, None]) * 128 + channel[None, :]
    values = tl.load(v + src, row[:, None] < length, 0).to(tl.float32)
    amax = tl.maximum(tl.max(tl.abs(values), 0), 1e-7)
    scale = amax / 2.25
    code = (values / scale[None, :]).to(tl.float8e4nv)
    dst = (head * 128 + channel[None, :]) * padded + packed_row[:, None]
    tl.store(fp8 + dst, code, packed_row[:, None] < padded)
    error = values - code.to(tl.float32) * scale[None, :]
    tl.store(scales + head * 128 + channel, scale)
    tl.store(bias + head * 128 + channel, tl.sum(error, 0) / length)
    if fuse_mean:
        key = tl.load(k + src, row[:, None] < length, 0).to(tl.float32)
        tl.store(mean + head * 128 + channel, tl.sum(key, 0) / length)


@triton.jit
def _quantize_int8(values, scale):
    scaled = values / scale
    return (scaled + 0.5 * tl.where(scaled >= 0, 1, -1)).to(tl.int8)


@triton.jit
def _pack_query_key(
    q,
    k,
    mean,
    qi,
    ki,
    qs,
    ks,
    length: tl.constexpr,
    q_groups: tl.constexpr,
    k_groups: tl.constexpr,
):
    block = tl.program_id(0)
    head = tl.program_id(1)
    column = tl.arange(0, 128)
    if block < q_groups:
        row = block // 8 * 32 + block % 8 + tl.arange(0, 4) * 8
        offset = (head * length + row[:, None]) * 128 + column[None, :]
        values = tl.load(q + offset, row[:, None] < length, 0).to(tl.float32)
        scale = tl.max(tl.abs(values)) / 127.0 + 1e-7
        tl.store(qi + offset, _quantize_int8(values, scale), row[:, None] < length)
        tl.store(qs + head * q_groups + block, scale)
    else:
        group = block - q_groups
        row0 = group // 4 * 64 + group % 4 * 2 + tl.arange(0, 8) * 8
        row1 = row0 + 1
        offset0 = (head * length + row0[:, None]) * 128 + column[None, :]
        offset1 = offset0 + 128
        center = tl.load(mean + head * 128 + column).to(tl.float32)
        x0 = tl.load(k + offset0, row0[:, None] < length, 0).to(tl.float32)
        x1 = tl.load(k + offset1, row1[:, None] < length, 0).to(tl.float32)
        x0 = (x0 - center[None, :]).to(tl.bfloat16).to(tl.float32)
        x1 = (x1 - center[None, :]).to(tl.bfloat16).to(tl.float32)
        x0 = tl.where(row0[:, None] < length, x0, 0.0)
        x1 = tl.where(row1[:, None] < length, x1, 0.0)
        scale = tl.maximum(tl.max(tl.abs(x0)), tl.max(tl.abs(x1))) / 127.0 + 1e-7
        tl.store(ki + offset0, _quantize_int8(x0, scale), row0[:, None] < length)
        tl.store(ki + offset1, _quantize_int8(x1, scale), row1[:, None] < length)
        tl.store(ks + head * k_groups + group, scale)


def _prepare_value(k, v, fuse_mean):
    batch, heads, length, dim = v.shape
    padded = triton.cdiv(length, 64) * 64
    rows = triton.next_power_of_2(padded)
    packed = torch.empty(
        (batch, heads, dim, padded), dtype=torch.float8_e4m3fn, device=v.device
    )
    scale = torch.empty((batch, heads, dim), dtype=torch.float32, device=v.device)
    residual = torch.empty_like(scale)
    mean = (
        torch.empty((batch, heads, 1, dim), dtype=k.dtype, device=k.device)
        if fuse_mean
        else k.mean(2, keepdim=True)
    )
    channels = 4
    _pack_value[(dim // channels, batch * heads)](
        v,
        k,
        packed,
        scale,
        residual,
        mean,
        length,
        padded,
        rows,
        channels,
        fuse_mean,
        num_warps=8,
    )
    return packed, scale, residual, mean


def _prepare_query_key(q, k, mean, q_tile, warps):
    batch, heads, length, _ = q.shape
    q_groups = triton.cdiv(length, q_tile) * (q_tile // 32) * 8
    k_groups = triton.cdiv(length, 64) * 4
    qi = torch.empty_like(q, dtype=torch.int8)
    ki = torch.empty_like(k, dtype=torch.int8)
    qs = torch.empty((batch, heads, q_groups), dtype=torch.float32, device=q.device)
    ks = torch.empty((batch, heads, k_groups), dtype=torch.float32, device=k.device)
    _pack_query_key[(q_groups + k_groups, batch * heads)](
        q,
        k,
        mean,
        qi,
        ki,
        qs,
        ks,
        length,
        q_groups,
        k_groups,
        num_warps=warps,
    )
    return qi, qs, ki, ks


def prepare_short_vc_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    query_tile: int,
    fuse_mean: bool = True,
    qk_warps: int = 4,
) -> tuple[torch.Tensor, ...]:
    """Pack matching contiguous SM89 BF16 BHSD inputs for the probe.

    Returns INT8 Q, Q scale, INT8 K, K scale, packed E4M3 V, V scale,
    V residual, and BF16 K mean. The caller selects the SM89 main kernel
    and a matching query tile with 32 query rows per warp.
    """
    shape = q.shape
    if (
        q.ndim != 4
        or shape[-1] != 128
        or not 128 <= shape[-2] <= 4096
        or not q.numel()
        or q.device.type != "cuda"
        or any(
            x.shape != shape
            or x.dtype != torch.bfloat16
            or x.device != q.device
            or not x.is_contiguous()
            for x in (q, k, v)
        )
    ):
        raise ValueError(
            "Short VC preparation requires matching CUDA BF16 [B,H,S,128] tensors with 128 <= S <= 4096"
        )
    if query_tile not in (64, 128) or qk_warps not in (4, 8):
        raise ValueError(
            "Short VC preparation requires a 64/128 query tile and 4/8 QK preparation warps"
        )
    packed_v, v_scale, residual, mean = _prepare_value(k, v, fuse_mean)
    quantized_qk = _prepare_query_key(q, k, mean, query_tile, qk_warps)
    return (*quantized_qk, packed_v, v_scale, residual, mean)
