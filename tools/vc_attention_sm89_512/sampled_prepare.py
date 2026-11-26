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
    key_tile: tl.constexpr,
    head,
    channel_block,
):
    channel = channel_block * channels + tl.arange(0, channels)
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
    scale = amax / (1.75 if key_tile == 128 else 2.25)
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
    block,
    head,
    warp_q: tl.constexpr,
    center_key: tl.constexpr,
    key_tile: tl.constexpr,
):
    column = tl.arange(0, 128)
    if block < q_groups:
        row = block // 8 * warp_q + block % 8 + tl.arange(0, warp_q // 8) * 8
        offset = (head * length + row[:, None]) * 128 + column[None, :]
        values = tl.load(q + offset, row[:, None] < length, 0).to(tl.float32)
        scale = tl.max(tl.abs(values)) / 127.0 + 1e-7
        tl.store(qi + offset, _quantize_int8(values, scale), row[:, None] < length)
        tl.store(qs + head * q_groups + block, scale)
    else:
        group = block - q_groups
        row0 = group // 4 * key_tile + group % 4 * 2 + tl.arange(0, key_tile // 8) * 8
        row1 = row0 + 1
        offset0 = (head * length + row0[:, None]) * 128 + column[None, :]
        offset1 = offset0 + 128
        x0 = tl.load(k + offset0, row0[:, None] < length, 0).to(tl.float32)
        x1 = tl.load(k + offset1, row1[:, None] < length, 0).to(tl.float32)
        if center_key:
            center = tl.load(mean + head * 128 + column).to(tl.float32)
            x0 = (x0 - center[None, :]).to(tl.bfloat16).to(tl.float32)
            x1 = (x1 - center[None, :]).to(tl.bfloat16).to(tl.float32)
            x0 = tl.where(row0[:, None] < length, x0, 0.0)
            x1 = tl.where(row1[:, None] < length, x1, 0.0)
        scale = tl.maximum(tl.max(tl.abs(x0)), tl.max(tl.abs(x1))) / 127.0 + 1e-7
        tl.store(ki + offset0, _quantize_int8(x0, scale), row0[:, None] < length)
        tl.store(ki + offset1, _quantize_int8(x1, scale), row1[:, None] < length)
        tl.store(ks + head * k_groups + group, scale)


@triton.jit
def _pack_one(q, k, v, qi, ki, qs, ks, packed, vs, residual, length: tl.constexpr,
              q_groups: tl.constexpr, k_groups: tl.constexpr, rows: tl.constexpr,
              padded: tl.constexpr, warp_q: tl.constexpr, channels: tl.constexpr, v_first: tl.constexpr, key_tile: tl.constexpr, q_per_cta: tl.constexpr, k_per_cta: tl.constexpr, center_samples: tl.constexpr):
    block = tl.program_id(0)
    head = tl.program_id(1)
    q_blocks = q_groups // q_per_cta
    k_blocks = k_groups // k_per_cta
    if v_first:
        block = (block + q_blocks + k_blocks) % (q_blocks + k_blocks + 128 // channels)
    if block < q_blocks:
        group = block * q_per_cta + tl.arange(0, q_per_cta)
        element = tl.arange(0, 128 * (warp_q // 8))
        row = group[:, None] // 8 * warp_q + group[:, None] % 8 + element[None, :] // 128 * 8
        column = element % 128
        offsets = (head * length + row) * 128 + column[None, :]
        values = tl.load(q + offsets, row < length, 0).to(tl.float32)
        scale = tl.max(tl.abs(values), 1) / 127. + 1e-7
        tl.store(qi + offsets, _quantize_int8(values, scale[:, None]), row < length)
        tl.store(qs + head * q_groups + group, scale)
    elif block < q_blocks + k_blocks:
        group = (block - q_blocks) * k_per_cta + tl.arange(0, k_per_cta)
        element = tl.arange(0, key_tile // 4 * 128)
        row = (group[:, None] // 4 * key_tile + group[:, None] % 4 * 2
               + element[None, :] // 256 * 8 + element[None, :] // 128 % 2)
        column = element % 128
        offsets = (head * length + row) * 128 + column[None, :]
        values = tl.load(k + offsets, row < length, 0).to(tl.float32)
        if center_samples:
            tl.static_assert(length == 512 and k_per_cta == 1)
            sample_column = tl.arange(0, 128)
            stride: tl.constexpr = length // center_samples
            estimate_sum = tl.full((128,), 0.0, tl.float32)
            for sample in tl.static_range(center_samples):
                sample_row = sample * stride + (sample * 13 + 7) % stride
                sample_offsets = (head * length + sample_row) * 128 + sample_column
                estimate_sum += tl.load(k + sample_offsets).to(tl.float32)
            estimate = estimate_sum / center_samples
            threshold: tl.constexpr = 0.75 if center_samples == 4 else 0.5
            center = tl.where(tl.abs(estimate) >= threshold, estimate, 0.0)
            values = tl.reshape(values, (key_tile // 4, 128)) - center[None, :]
            values = tl.reshape(values, (1, key_tile // 4 * 128))
        scale = tl.max(tl.abs(values), 1) / 127. + 1e-7
        tl.store(ki + offsets, _quantize_int8(values, scale[:, None]), row < length)
        tl.store(ks + head * k_groups + group, scale)
    else:
        _pack_value(v, k, packed, vs, residual, vs, length, padded, rows, channels,
                    False, key_tile, head, block - q_blocks - k_blocks)


def pack_one(q, k, v, tile, warp_q, channels=4, warps=4, v_first=False, key_tile=64, q_per_cta=1, k_per_cta=1, center_samples=0):
    b, h, length, d = q.shape
    q_groups = triton.cdiv(length, tile) * (tile // warp_q) * 8
    k_groups = triton.cdiv(length, key_tile) * 4
    padded = triton.cdiv(length, 64) * 64
    qi = torch.empty_like(q, dtype=torch.int8)
    ki = torch.empty_like(k, dtype=torch.int8)
    qs = torch.empty((b, h, q_groups), device=q.device, dtype=torch.float32)
    ks = torch.empty((b, h, k_groups), device=q.device, dtype=torch.float32)
    packed = torch.empty((b, h, d, padded), device=q.device, dtype=torch.float8_e4m3fn)
    vs = torch.empty((b, h, d), device=q.device, dtype=torch.float32)
    residual = torch.empty_like(vs)
    _pack_one[(q_groups // q_per_cta + k_groups // k_per_cta + d // channels, b * h)](
        q, k, v, qi, ki, qs, ks, packed, vs, residual, length, q_groups, k_groups,
        triton.next_power_of_2(padded), padded, warp_q, channels, v_first, key_tile, q_per_cta, k_per_cta, center_samples, num_warps=warps)
    return qi, ki, packed, torch.empty_like(q), qs, ks, vs, residual
