"""Build and pair an experimental INT8-QK/ExpCast-PV VC kernel against Sage and R-094."""

from __future__ import annotations

import argparse
import importlib
import json
import shutil
import subprocess
import sys
from pathlib import Path
from statistics import median

import torch
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from benchmark_sageattention_sm89 import (
    _PINNED,
    _ROUNDS,
    _SEED,
    _VC_R094_SHA256,
    _WARMUP,
    elapsed_ms,
    errors,
    parse_shape,
    profile_routes,
    rotated,
    sha256,
)
from xqt.kernels.jit.utils.compile import (
    CompileSpec,
    build_directory,
    csrc_path,
    load_extension,
)
from xqt.kernels.ops.attention import vc_attention


def build_probe(
    output: Path,
    chains: int = 2,
    *,
    channel_v: bool = False,
    pv_mode: int = 0,
    prob_mode: int = 0,
    attention_warps: int = 4,
    skip_pv_rescale: bool = False,
    pair_k: bool = False,
    token_q: bool = False,
    token_k: int = 0,
    online_k64: int = 0,
    pv_group: int = 8,
    attention_max_registers: int = 0,
    matrix_v: bool = False,
    log2_score: bool = False,
    clamped_rescale: bool = False,
    vector_k_scale: bool = False,
    stage_k_scale: bool = False,
    wide_pair_k: int = 0,
    kv_splits: int = 1,
    pv_small_prob: int = 0,
    cta_head_group: int = 0,
    steady_prefetch: bool = False,
    late_denominator: bool = False,
    denominator_tree: int = 0,
    pv_outer_rescale: bool = False,
    packed_score: bool = False,
    join_k64_pv: bool = False,
    k64_v_scale: int = 1,
    k64_pv_half: bool = False,
    grouped_k128_pv: bool = False,
    interleave_k64_loads: bool = False,
    matrix_k: bool = False,
    tensor_denominator: bool = False,
    warp_query_groups: int = 0,
    fused_qk_prepare: bool = False,
    defer_q_scale: bool = False,
    k64_fold_denominator: bool = False,
    register_pv_probability: bool = False,
    prepack_matrix_k: bool = False,
    expcast_pack4: bool = False,
    expcast_round_normal: bool = False,
    k64_peak_vote: bool = False,
) -> Path:
    name = (
        f"xqt_vc_attention_sm89_int8qk_probe_c{chains}_v{int(channel_v)}"
        f"_d{pv_mode}_p{prob_mode}_w{attention_warps}_s{int(skip_pv_rescale)}_k{int(pair_k)}_q{int(token_q)}_t{int(token_k)}_o{int(online_k64)}_g{pv_group}_r{attention_max_registers}_m{int(matrix_v)}_l{int(log2_score)}_c{int(clamped_rescale)}_z{int(vector_k_scale)}_j{int(stage_k_scale)}_x{int(wide_pair_k)}_y{kv_splits}_h{pv_small_prob}"
    )
    launch_header = csrc_path("attention", "vc_attention_sm89_launch.cuh")
    extra = {
        "experiment": "int8_qk_expcast_pv_v1",
        "qk_chains": chains,
        "channel_v": channel_v,
        "pv_mode": pv_mode,
        "prob_mode": prob_mode,
        "attention_warps": attention_warps,
        "skip_pv_rescale": skip_pv_rescale,
        "pair_k": pair_k,
        "token_q": token_q,
        "token_k": token_k,
        "online_k64": online_k64,
        "pv_group": pv_group,
        "attention_max_registers": attention_max_registers,
        "matrix_v": matrix_v,
        "log2_score": log2_score,
        "clamped_rescale": clamped_rescale,
        "vector_k_scale": vector_k_scale,
        "stage_k_scale": stage_k_scale,
        "wide_pair_k": wide_pair_k,
        "kv_splits": kv_splits,
        "pv_small_prob": pv_small_prob,
        "cta_head_group": cta_head_group,
        "steady_prefetch": steady_prefetch,
        "late_denominator": late_denominator,
        "denominator_tree": denominator_tree,
        "pv_outer_rescale": pv_outer_rescale,
        "packed_score": packed_score,
        "join_k64_pv": join_k64_pv,
        "k64_v_scale": k64_v_scale,
        "k64_pv_half": k64_pv_half,
        "grouped_k128_pv": grouped_k128_pv,
        "interleave_k64_loads": interleave_k64_loads,
        "matrix_k": matrix_k,
        "tensor_denominator": tensor_denominator,
        "warp_query_groups": warp_query_groups,
        "fused_qk_prepare": fused_qk_prepare,
        "defer_q_scale": defer_q_scale,
        "k64_fold_denominator": k64_fold_denominator,
        "register_pv_probability": register_pv_probability,
        "prepack_matrix_k": prepack_matrix_k,
        "expcast_pack4": expcast_pack4,
        "expcast_round_normal": expcast_round_normal,
        "launch_header_sha256": sha256(launch_header),
    }
    spec = CompileSpec(
        name=name,
        sources=(
            csrc_path("attention", "vc_attention_sm89_tvm_binding.cpp"),
            csrc_path("attention", "vc_attention_sm89_kernel.cu"),
        ),
        cuda_flags=(
            "-O3",
            "-std=c++20",
            "--generate-line-info",
            "-DXQT_VC_INT8_QK=1",
            f"-DXQT_VC_QK_CHAINS={chains}",
            f"-DXQT_VC_CHANNEL_V={int(channel_v)}",
            f"-DXQT_VC_DIRECT_PV={pv_mode}",
            f"-DXQT_VC_PROB_MODE={prob_mode}",
            f"-DXQT_VC_ATTN_WARPS={attention_warps}",
            f"-DXQT_VC_SKIP_PV_RESCALE={int(skip_pv_rescale)}",
            f"-DXQT_VC_PAIR_K={int(pair_k)}",
            f"-DXQT_VC_TOKEN_Q={int(token_q)}",
            f"-DXQT_VC_TOKEN_K={int(token_k)}",
            f"-DXQT_VC_ONLINE_K64={int(online_k64)}",
            f"-DXQT_VC_PV_GROUP={pv_group}",
            f"-DXQT_VC_KV_SPLITS={kv_splits}",
            f"-DXQT_VC_CTA_HEAD_GROUP={cta_head_group}",
            *(("-DXQT_VC_STEADY_PREFETCH",) if steady_prefetch else ()),
            *(("-DXQT_VC_LATE_DENOMINATOR",) if late_denominator else ()),
            *((f"-DXQT_VC_DEN_TREE={denominator_tree}",) if denominator_tree else ()),
            *(("-DXQT_VC_PV_OUTER_RESCALE",) if pv_outer_rescale else ()),
            *(("-DXQT_VC_PACKED_SCORE",) if packed_score else ()),
            *(("-DXQT_VC_JOIN_K64_PV",) if join_k64_pv else ()),
            *((f"-DXQT_VC_K64_V_SCALE={k64_v_scale}",) if k64_v_scale != 1 else ()),
            *(("-DXQT_VC_K64_PV_HALF",) if k64_pv_half else ()),
            *(("-DXQT_VC_GROUPED_K128_PV",) if grouped_k128_pv else ()),
            *(("-DXQT_VC_INTERLEAVE_K64_LOADS",) if interleave_k64_loads else ()),
            *(("-DXQT_VC_MATRIX_K",) if matrix_k else ()),
            *(("-DXQT_VC_TENSOR_DENOMINATOR",) if tensor_denominator else ()),
            *((f"-DXQT_VC_WARP_QUERY_GROUPS={warp_query_groups}",) if warp_query_groups else ()),
            *(("-DXQT_VC_FUSED_QK_PREPARE",) if fused_qk_prepare else ()),
            *(("-DXQT_VC_DEFER_Q_SCALE",) if defer_q_scale else ()),
            *(("-DXQT_VC_K64_FOLD_DENOMINATOR",) if k64_fold_denominator else ()),
            *(("-DXQT_VC_REGISTER_PV_PROBABILITY",) if register_pv_probability else ()),
            *(("-DXQT_VC_PREPACK_MATRIX_K",) if prepack_matrix_k else ()),
            *(("-DXQT_VC_EXPCAST_PACK4",) if expcast_pack4 else ()),
            *(("-DXQT_VC_EXPCAST_ROUND_NORMAL",) if expcast_round_normal else ()),
            *(("-DXQT_VC_K64_PEAK_VOTE",) if k64_peak_vote else ()),
            *(("-DXQT_VC_PV_SMALL_PROB",) if pv_small_prob else ()),
            *(("-DXQT_VC_PV_FP16",) if pv_small_prob == 2 else ()),
            *(("-DXQT_VC_LOG2_SCORE",) if log2_score else ()),
            *(("-DXQT_VC_CLAMPED_RESCALE",) if clamped_rescale else ()),
            *(("-DXQT_VC_VECTOR_K_SCALE",) if vector_k_scale else ()),
            *(("-DXQT_VC_STAGE_K_SCALE",) if stage_k_scale else ()),
            *(("-DXQT_VC_WIDE_PAIR_K",) if wide_pair_k else ()),
            *(("-DXQT_VC_WIDE_K_BANK_SWIZZLE",) if wide_pair_k == 2 else ()),
            *(("-DXQT_VC_MATRIX_V_MIN_LENGTH=1024",) if matrix_v else ()),
            *(
                (f"-DXQT_VC_ATTN_MAX_REGISTERS={attention_max_registers}",)
                if attention_max_registers
                else ()
            ),
        ),
        target_arch="sm_89",
    )
    load_extension(spec, backend="tvm_ffi", extra=extra, max_jobs=2)
    built = build_directory(spec, extra=extra) / f"{name}.so"
    output.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(built, output)
    return output


def compare(
    heads: int,
    length: int,
    sage,
    baseline: Path,
    candidate: Path,
    variants: dict[str, Path] | None = None,
    seed: int = _SEED,
    *,
    center_k: bool = False,
    key_offset: bool = False,
    trace_cuda: bool = False,
) -> dict[str, object]:
    shape = (1, heads, length, 128)
    generator = torch.Generator(device="cuda").manual_seed(seed)
    q, k, v = [
        torch.randn(shape, device="cuda", dtype=torch.bfloat16, generator=generator)
        for _ in range(3)
    ]
    if key_offset:
        offset = torch.linspace(-2, 2, 128, device=k.device, dtype=k.dtype)
        k.add_(offset)
    routes = [
        ("sage_default", lambda: sage.sageattn(q, k, v)),
        ("vc_r094", lambda: vc_attention(q, k, v, library=baseline)),
        ("vc_int8qk_expcast", lambda: vc_attention(q, k, v, library=candidate)),
    ]
    if center_k:

        def centered_call():
            centered = k - k.mean(dim=2, keepdim=True)
            return vc_attention(q, centered, v, library=candidate)

        routes.append(("vc_center_k", centered_call))
    routes.extend(
        (name, lambda library=library: vc_attention(q, k, v, library=library))
        for name, library in (variants or {}).items()
    )
    indices = torch.linspace(0, length - 1, min(length, 128), device="cuda").long()
    with sdpa_kernel(SDPBackend.MATH):
        reference = F.scaled_dot_product_attention(
            q.index_select(2, indices).float(), k.float(), v.float()
        )
    outputs = {name: call() for name, call in routes}
    accuracy = {name: errors(outputs[name], reference, indices) for name, _ in routes}
    pv_agreement = None
    if "vc_direct_pv" in outputs:
        pv_agreement = errors(
            outputs["vc_direct_pv"],
            outputs["vc_channel_v"].index_select(2, indices).float(),
            indices,
        )
    skip_rescale_bitwise = (
        torch.equal(
            outputs["vc_skip_rescale"].view(torch.int16),
            outputs["vc_int8qk_expcast"].view(torch.int16),
        )
        if "vc_skip_rescale" in outputs
        else None
    )
    pair_k_bitwise = (
        torch.equal(
            outputs["vc_pair_k"].view(torch.int16),
            outputs["vc_skip_rescale"].view(torch.int16),
        )
        if "vc_pair_k" in outputs
        else None
    )
    if pair_k_bitwise is False:
        raise RuntimeError(f"K pair layout changed output bits at {shape}")
    transport_bitwise = {
        name: torch.equal(
            out.view(torch.int16), outputs["vc_token_qk"].view(torch.int16)
        )
        for name, out in outputs.items()
        if name in ("vc_token_qk_skip", "vc_token_qk_pair", "vc_token_qk_skip_pair")
    }
    if not all(transport_bitwise.values()):
        raise RuntimeError(
            f"Transport ablation changed output bits at {shape}: {transport_bitwise}"
        )
    online_park_bitwise = (
        torch.equal(
            outputs["vc_online_k64_park"].view(torch.int16),
            outputs["vc_online_k64"].view(torch.int16),
        )
        if "vc_online_k64_park" in outputs
        else None
    )
    if online_park_bitwise is False:
        raise RuntimeError(f"K64 shared score storage changed output bits at {shape}")
    online_vector_bitwise = (
        torch.equal(
            outputs["vc_online_k64_vector"].view(torch.int16),
            outputs["vc_online_k64"].view(torch.int16),
        )
        if "vc_online_k64_vector" in outputs
        else None
    )
    if online_vector_bitwise is False:
        raise RuntimeError(f"K64 vector score storage changed output bits at {shape}")
    online_overlap_bitwise = (
        torch.equal(
            outputs["vc_online_k64_overlap"].view(torch.int16),
            outputs["vc_online_k64"].view(torch.int16),
        )
        if "vc_online_k64_overlap" in outputs
        else None
    )
    if online_overlap_bitwise is False:
        raise RuntimeError(f"K64 pipelined prefetch changed output bits at {shape}")
    half2_pack_bitwise = (
        torch.equal(
            outputs["vc_qk_expcast_half2_pack"].view(torch.int16),
            outputs["vc_qk_expcast_half2"].view(torch.int16),
        )
        if "vc_qk_expcast_half2_pack" in outputs
        else None
    )
    if half2_pack_bitwise is False:
        raise RuntimeError(f"Direct half2 encoding changed output bits at {shape}")
    pv_group_bitwise = {
        name: torch.equal(
            out.view(torch.int16), outputs["vc_pv_group_8"].view(torch.int16)
        )
        for name, out in outputs.items()
        if name.startswith("vc_pv_group_") and name != "vc_pv_group_8"
    }
    if not all(pv_group_bitwise.values()):
        raise RuntimeError(
            f"PV grouping changed output bits at {shape}: {pv_group_bitwise}"
        )
    register_cap_bitwise = {
        name: torch.equal(
            out.view(torch.int16), outputs["vc_register_cap_0"].view(torch.int16)
        )
        for name, out in outputs.items()
        if name.startswith("vc_register_cap_") and name != "vc_register_cap_0"
    }
    if not all(register_cap_bitwise.values()):
        raise RuntimeError(
            f"Attention register cap changed output bits at {shape}: {register_cap_bitwise}"
        )
    clamped_rescale_bitwise = (
        torch.equal(
            outputs["vc_rescale_standard"].view(torch.int16),
            outputs["vc_rescale_clamped"].view(torch.int16),
        )
        if "vc_rescale_clamped" in outputs
        else None
    )
    if clamped_rescale_bitwise is False:
        raise RuntimeError(f"Clamped rescale changed output bits at {shape}")
    vector_k_scale_bitwise = (
        torch.equal(
            outputs["vc_scale_scalar"].view(torch.int16),
            outputs["vc_scale_vector"].view(torch.int16),
        )
        if "vc_scale_vector" in outputs
        else None
    )
    if vector_k_scale_bitwise is False:
        raise RuntimeError(f"Vector K scale load changed output bits at {shape}")
    stage_k_scale_bitwise = (
        torch.equal(
            outputs["vc_scale_scalar"].view(torch.int16),
            outputs["vc_scale_staged"].view(torch.int16),
        )
        if "vc_scale_staged" in outputs
        else None
    )
    if stage_k_scale_bitwise is False:
        raise RuntimeError(f"Staged K scale load changed output bits at {shape}")
    wide_pair_k_bitwise = (
        torch.equal(
            outputs["vc_k_load_pair"].view(torch.int16),
            outputs["vc_k_load_quad"].view(torch.int16),
        )
        if "vc_k_load_quad" in outputs
        else None
    )
    if wide_pair_k_bitwise is False:
        raise RuntimeError(f"Wide K operand load changed output bits at {shape}")
    wide_swizzle_bitwise = (
        torch.equal(
            outputs["vc_k_load_pair"].view(torch.int16),
            outputs["vc_k_load_quad_swizzle"].view(torch.int16),
        )
        if "vc_k_load_quad_swizzle" in outputs
        else None
    )
    if wide_swizzle_bitwise is False:
        raise RuntimeError(f"Wide K bank swizzle changed output bits at {shape}")
    wide_chains_bitwise = {
        name: torch.equal(
            out.view(torch.int16), outputs["vc_wide_chains_2"].view(torch.int16)
        )
        for name, out in outputs.items()
        if name.startswith("vc_wide_chains_") and name != "vc_wide_chains_2"
    }
    if not all(wide_chains_bitwise.values()):
        raise RuntimeError(f"Wide K accumulation chain changed output bits at {shape}")
    horner_clip_bitwise = (
        torch.equal(
            outputs["vc_expcast_horner"].view(torch.int16),
            outputs["vc_expcast_horner_early_clip"].view(torch.int16),
        )
        if "vc_expcast_horner_early_clip" in outputs
        else None
    )
    if horner_clip_bitwise is False:
        raise RuntimeError(f"Early ExpCast clamp changed output bits at {shape}")
    cta_head_group_bitwise = {
        name: torch.equal(
            out.view(torch.int16), outputs["vc_cta_head_group_0"].view(torch.int16)
        )
        for name, out in outputs.items()
        if name.startswith("vc_cta_head_group_") and name != "vc_cta_head_group_0"
    }
    if not all(cta_head_group_bitwise.values()):
        raise RuntimeError(f"CTA head grouping changed output bits at {shape}")
    steady_prefetch_bitwise = None
    if "vc_prefetch_steady" in outputs:
        steady_prefetch_bitwise = torch.equal(
            outputs["vc_prefetch_steady"].view(torch.int16),
            outputs["vc_prefetch_dynamic"].view(torch.int16),
        )
        if not steady_prefetch_bitwise:
            raise RuntimeError(f"Steady prefetch changed output bits at {shape}")

    pv_rescale_bitwise = {
        name: torch.equal(
            out.view(torch.int16), outputs["vc_pv_branch_inner"].view(torch.int16)
        )
        for name, out in outputs.items()
        if name in ("vc_pv_branch_outer", "vc_pv_branch_fma")
    }
    if not all(pv_rescale_bitwise.values()):
        raise RuntimeError(f"PV rescale branch changed output bits at {shape}")

    pv_schedule_bitwise = {
        name: torch.equal(
            out.view(torch.int16), outputs["vc_pv_schedule_0_0"].view(torch.int16)
        )
        for name, out in outputs.items()
        if name.startswith("vc_pv_schedule_") and name != "vc_pv_schedule_0_0"
    }
    if not all(pv_schedule_bitwise.values()):
        raise RuntimeError(f"PV schedule changed output bits at {shape}")

    pv_warps_bitwise = {
        name: torch.equal(
            out.view(torch.int16), outputs["vc_pv_warps_4"].view(torch.int16)
        )
        for name, out in outputs.items()
        if name.startswith("vc_pv_warps_") and name != "vc_pv_warps_4"
    }
    if not all(pv_warps_bitwise.values()):
        raise RuntimeError(f"PV CTA size changed output bits at {shape}")

    online_warp_bitwise = {
        warps: torch.equal(
            outputs[f"vc_online_k64_w{warps}"].view(torch.int16),
            outputs[f"vc_online_k32_w{warps}"].view(torch.int16),
        )
        for warps in (2, 4, 8)
        if f"vc_online_k64_w{warps}" in outputs
    }
    pv_fma_register_bitwise = {
        name: torch.equal(
            out.view(torch.int16), outputs["vc_pv_fma_reg_0"].view(torch.int16)
        )
        for name, out in outputs.items()
        if name.startswith("vc_pv_fma_reg_") and name != "vc_pv_fma_reg_0"
    }

    pv_fma_chain_bitwise = {
        name: torch.equal(
            out.view(torch.int16), outputs["vc_pv_fma_chain_2"].view(torch.int16)
        )
        for name, out in outputs.items()
        if name.startswith("vc_pv_fma_chain_") and name != "vc_pv_fma_chain_2"
    }

    pv_fma_matrix_bitwise = (
        torch.equal(
            outputs["vc_pv_fma_matrix_0"].view(torch.int16),
            outputs["vc_pv_fma_matrix_1"].view(torch.int16),
        )
        if "vc_pv_fma_matrix_0" in outputs
        else None
    )

    pv_fma_split_bitwise = {
        name: torch.equal(
            out.view(torch.int16), outputs["vc_pv_fma_split_1"].view(torch.int16)
        )
        for name, out in outputs.items()
        if name.startswith("vc_pv_fma_split_") and name != "vc_pv_fma_split_1"
    }

    packed_score_bitwise = (
        torch.equal(
            outputs["vc_packed_score"].view(torch.int16),
            outputs["vc_fp32_score"].view(torch.int16),
        )
        if "vc_packed_score" in outputs
        else None
    )

    k64_joined_pv_bitwise = {
        cap: torch.equal(
            outputs[f"vc_k64_joined_pv_r{cap}"].view(torch.int16),
            outputs[f"vc_k64_separate_pv_r{cap}"].view(torch.int16),
        )
        for cap in (0, 160)
        if f"vc_k64_joined_pv_r{cap}" in outputs
    }

    k64_interleave_bitwise = {
        name: torch.equal(out.view(torch.int16), outputs["vc_k64_loads_together"].view(torch.int16))
        for name, out in outputs.items()
        if name == "vc_k64_loads_interleaved"
    }
    if not all(k64_interleave_bitwise.values()):
        raise RuntimeError(f"Interleaving K/V prefetch changed output bits at {shape}")
    matrix_k_bitwise = (
        torch.equal(
            outputs["vc_matrix_k"].view(torch.int16), outputs["vc_pair_load_k"].view(torch.int16)
        )
        if "vc_matrix_k" in outputs
        else None
    )
    if matrix_k_bitwise is False:
        raise RuntimeError(f"K LDMATRIX changed output bits at {shape}")
    tensor_denominator_bitwise = (
        torch.equal(
            outputs["vc_tensor_denominator"].view(torch.int16),
            outputs["vc_scalar_denominator"].view(torch.int16),
        )
        if "vc_tensor_denominator" in outputs
        else None
    )
    reuse_bitwise = {
        name: torch.equal(out.view(torch.int16), outputs["vc_warp_reuse_control"].view(torch.int16))
        for name, out in outputs.items()
        if name.startswith("vc_warp_reuse_q")
    }
    if not all(reuse_bitwise.values()):
        raise RuntimeError(f"Warp operand reuse changed output bits at {shape}: {reuse_bitwise}")
    fused_qk_bitwise = (
        torch.equal(
            outputs["vc_fused_qk_prepare"].view(torch.int16),
            outputs["vc_separate_qk_prepare"].view(torch.int16),
        )
        if "vc_fused_qk_prepare" in outputs
        else None
    )
    k64_fold_denominator_bitwise = (
        torch.equal(
            outputs["vc_folded_k64_denominator"].view(torch.int16),
            outputs["vc_separate_k32_denominator"].view(torch.int16),
        )
        if "vc_folded_k64_denominator" in outputs
        else None
    )
    k64_late_denominator_bitwise = (
        torch.equal(
            outputs["vc_late_k64_denominator"].view(torch.int16),
            outputs["vc_folded_k64_denominator"].view(torch.int16),
        )
        if "vc_late_k64_denominator" in outputs
        else None
    )
    register_probability_bitwise = (
        torch.equal(
            outputs["vc_register_pv_probability"].view(torch.int16),
            outputs["vc_folded_k64_denominator"].view(torch.int16),
        )
        if {"vc_register_pv_probability", "vc_folded_k64_denominator"} <= outputs.keys()
        else None
    )
    prepack_matrix_k_bitwise = (
        torch.equal(
            outputs["vc_prepack_matrix_k"].view(torch.int16),
            outputs["vc_register_pv_probability"].view(torch.int16),
        )
        if "vc_prepack_matrix_k" in outputs
        else None
    )
    if prepack_matrix_k_bitwise is False:
        raise RuntimeError(f"Prepacking matrix K changed output bits at {shape}")
    half2_denominator_bitwise = (
        torch.equal(
            outputs["vc_register_half2_denominator"].view(torch.int16),
            outputs["vc_register_pv_probability"].view(torch.int16),
        )
        if "vc_register_half2_denominator" in outputs
        else None
    )
    pack4_bitwise = (
        torch.equal(
            outputs["vc_expcast_pack4"].view(torch.int16),
            outputs["vc_register_half2_denominator"].view(torch.int16),
        )
        if "vc_expcast_pack4" in outputs
        else None
    )
    if pack4_bitwise is False:
        raise RuntimeError(f"Packing four ExpCast codes changed output bits at {shape}")
    register_expcast_clip_bitwise = {
        name: torch.equal(
            outputs[name].view(torch.int16),
            outputs["vc_register_half2_denominator"].view(torch.int16),
        )
        for name in (
            "vc_register_expcast_clip",
            "vc_register_expcast_clip_pack4",
            "vc_register_expcast_round_normal",
        )
        if name in outputs
    }
    if not all(register_expcast_clip_bitwise.values()):
        raise RuntimeError(f"Early zero clipping changed output bits at {shape}")
    peak_vote_bitwise = (
        torch.equal(
            outputs["vc_register_peak_vote"].view(torch.int16),
            outputs["vc_register_half2_denominator"].view(torch.int16),
        )
        if "vc_register_peak_vote" in outputs
        else None
    )
    if peak_vote_bitwise is False:
        raise RuntimeError(f"The K64 peak vote changed output bits at {shape}")
    grouped_k_transport_bitwise = (
        torch.equal(
            outputs["vc_register_group4_global"].view(torch.int16),
            outputs["vc_register_group4_staged"].view(torch.int16),
        )
        if "vc_register_group4_staged" in outputs
        else None
    )
    if grouped_k_transport_bitwise is False:
        raise RuntimeError(f"Staging grouped K scales changed output bits at {shape}")
    if fused_qk_bitwise is False:
        raise RuntimeError(f"Fusing Q/K preparation changed output bits at {shape}")

    online_k64_register_bitwise = {
        name: torch.equal(
            out.view(torch.int16), outputs["vc_online_k64_reg_0"].view(torch.int16)
        )
        for name, out in outputs.items()
        if name.startswith("vc_online_k64_reg_") and name != "vc_online_k64_reg_0"
    }

    pv_fma_group_tile_bitwise = (
        {
            name: torch.equal(
                out.view(torch.int16), outputs["vc_pv_fma_k32_g8"].view(torch.int16)
            )
            for name, out in outputs.items()
            if name.startswith("vc_pv_fma_")
            and name
            in {
                "vc_pv_fma_k32_g4",
                "vc_pv_fma_k32_g16",
                "vc_pv_fma_k64r160_g4",
                "vc_pv_fma_k64r160_g8",
                "vc_pv_fma_k64r160_g16",
            }
        }
        if "vc_pv_fma_k32_g8" in outputs
        else {}
    )

    del outputs
    for turn in range(_WARMUP):
        for _, call in rotated(routes, turn):
            call()
    torch.cuda.synchronize()
    timings = {name: [] for name, _ in routes}
    repetitions = 8 if length >= 16384 else 30
    for turn in range(_ROUNDS):
        for name, call in rotated(routes, turn):
            timings[name].append(elapsed_ms(call, repetitions))
    medians = {name: median(times) for name, times in timings.items()}
    return {
        "shape": shape,
        "error_vs_fp32_sdpa": accuracy,
        "direct_vs_channel_v_on_sample": pv_agreement,
        "skip_rescale_bitwise": skip_rescale_bitwise,
        "pair_k_bitwise": pair_k_bitwise,
        "transport_bitwise": transport_bitwise,
        "online_park_bitwise": online_park_bitwise,
        "online_vector_bitwise": online_vector_bitwise,
        "online_overlap_bitwise": online_overlap_bitwise,
        "half2_pack_bitwise": half2_pack_bitwise,
        "pv_group_bitwise": pv_group_bitwise,
        "register_cap_bitwise": register_cap_bitwise,
        "clamped_rescale_bitwise": clamped_rescale_bitwise,
        "vector_k_scale_bitwise": vector_k_scale_bitwise,
        "stage_k_scale_bitwise": stage_k_scale_bitwise,
        "wide_pair_k_bitwise": wide_pair_k_bitwise,
        "wide_swizzle_bitwise": wide_swizzle_bitwise,
        "wide_chains_bitwise": wide_chains_bitwise,
        "horner_clip_bitwise": horner_clip_bitwise,
        "steady_prefetch_bitwise": steady_prefetch_bitwise,
        "pv_rescale_bitwise": pv_rescale_bitwise,
        "pv_schedule_bitwise": pv_schedule_bitwise,
        "pv_warps_bitwise": pv_warps_bitwise,
        "online_warp_bitwise": online_warp_bitwise,
        "pv_fma_register_bitwise": pv_fma_register_bitwise,
        "pv_fma_chain_bitwise": pv_fma_chain_bitwise,
        "pv_fma_matrix_bitwise": pv_fma_matrix_bitwise,
        "pv_fma_split_bitwise": pv_fma_split_bitwise,
        "packed_score_bitwise": packed_score_bitwise,
        "k64_joined_pv_bitwise": k64_joined_pv_bitwise,
        "k64_interleave_bitwise": k64_interleave_bitwise,
        "matrix_k_bitwise": matrix_k_bitwise,
        "tensor_denominator_bitwise": tensor_denominator_bitwise,
        "reuse_bitwise": reuse_bitwise,
        "fused_qk_bitwise": fused_qk_bitwise,
        "k64_fold_denominator_bitwise": k64_fold_denominator_bitwise,
        "k64_late_denominator_bitwise": k64_late_denominator_bitwise,
        "register_probability_bitwise": register_probability_bitwise,
        "prepack_matrix_k_bitwise": prepack_matrix_k_bitwise,
        "half2_denominator_bitwise": half2_denominator_bitwise,
        "expcast_pack4_bitwise": pack4_bitwise,
        "register_expcast_clip_bitwise": register_expcast_clip_bitwise,
        "peak_vote_bitwise": peak_vote_bitwise,
        "grouped_k_transport_bitwise": grouped_k_transport_bitwise,
        "online_k64_register_bitwise": online_k64_register_bitwise,
        "pv_fma_group_tile_bitwise": pv_fma_group_tile_bitwise,
        "cta_head_group_bitwise": cta_head_group_bitwise,
        "median_ms": medians,
        "rounds_ms": timings,
        "vc_r094_over_candidate_speedup": medians["vc_r094"]
        / medians["vc_int8qk_expcast"],
        "cuda_profile": profile_routes(routes)
        if trace_cuda or length >= 32768
        else None,
        "candidate_to_sage_latency_ratio": medians["vc_int8qk_expcast"]
        / medians["sage_default"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("upstream", type=Path)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--pv-ablation", action="store_true")
    parser.add_argument("--q128-ablation", action="store_true")
    parser.add_argument("--skip-pv-rescale-ablation", action="store_true")
    parser.add_argument("--pair-k-ablation", action="store_true")
    parser.add_argument("--prob-ablation", action="store_true")
    parser.add_argument("--half2-expcast-ablation", action="store_true")
    parser.add_argument("--k-scale-pair-ablation", action="store_true")
    parser.add_argument("--direct-pv-precision-ablation", action="store_true")
    parser.add_argument("--pv-group-ablation", action="store_true")
    parser.add_argument("--register-cap-ablation", action="store_true")
    parser.add_argument("--matrix-v-dispatch-ablation", action="store_true")
    parser.add_argument("--log2-score-ablation", action="store_true")
    parser.add_argument("--tile-sum-ablation", action="store_true")
    parser.add_argument("--clamped-rescale-ablation", action="store_true")
    parser.add_argument("--vector-k-scale-ablation", action="store_true")
    parser.add_argument("--wide-k-ablation", action="store_true")
    parser.add_argument("--wide-k-chains-ablation", action="store_true")
    parser.add_argument("--split-kv-ablation", action="store_true")
    parser.add_argument("--fp16-pv-ablation", action="store_true")
    parser.add_argument("--horner-expcast-ablation", action="store_true")
    parser.add_argument("--steady-prefetch-ablation", action="store_true")
    parser.add_argument("--late-denominator-ablation", action="store_true")
    parser.add_argument("--pv-rescale-branch-ablation", action="store_true")
    parser.add_argument("--pv-fma-schedule-ablation", action="store_true")
    parser.add_argument("--pv-fma-warps-ablation", action="store_true")
    parser.add_argument("--pv-fma-group-ablation", action="store_true")
    parser.add_argument("--denominator-tree-ablation", action="store_true")
    parser.add_argument("--cta-head-group-ablation", action="store_true")
    parser.add_argument("--online-k64-ablation", action="store_true")
    parser.add_argument("--online-k64-fma-ablation", action="store_true")
    parser.add_argument("--online-k64-warp-ablation", action="store_true")
    parser.add_argument("--online-k64-register-ablation", action="store_true")
    parser.add_argument("--pv-fma-group-tile-ablation", action="store_true")
    parser.add_argument("--pv-fma-register-ablation", action="store_true")
    parser.add_argument("--pv-fma-chain-ablation", action="store_true")
    parser.add_argument("--pv-fma-matrix-ablation", action="store_true")
    parser.add_argument(
        "--pv-fma-split-ablation",
        type=int,
        nargs="*",
        choices=(1, 2, 4, 8, 16, 32),
        metavar="SPLITS",
        help="Pair each selected split count with one segment; omit counts to run all",
    )
    parser.add_argument("--packed-score-ablation", action="store_true")
    parser.add_argument("--k64-joined-pv-ablation", action="store_true")
    parser.add_argument("--k64-half-pv-ablation", action="store_true")
    parser.add_argument("--k64-half-warp-ablation", action="store_true")
    parser.add_argument("--k128-grouped-pv-ablation", action="store_true")
    parser.add_argument("--k64-load-schedule-ablation", action="store_true")
    parser.add_argument("--k64-matrix-k-ablation", action="store_true")
    parser.add_argument("--k64-tensor-denominator-ablation", action="store_true")
    parser.add_argument("--k64-warp-operand-reuse-ablation", action="store_true")
    parser.add_argument("--fused-qk-prepare-ablation", action="store_true")
    parser.add_argument("--defer-q-scale-ablation", action="store_true")
    parser.add_argument("--k64-fold-denominator-ablation", action="store_true")
    parser.add_argument("--k64-late-denominator-ablation", action="store_true")
    parser.add_argument("--k64-register-probability-ablation", action="store_true")
    parser.add_argument("--k64-prepack-matrix-k-ablation", action="store_true")
    parser.add_argument("--k64-register-half2-denominator-ablation", action="store_true")
    parser.add_argument("--k64-expcast-pack4-ablation", action="store_true")
    parser.add_argument("--k64-register-expcast-clip-ablation", action="store_true")
    parser.add_argument("--k64-register-expcast-round-ablation", action="store_true")
    parser.add_argument("--k64-register-peak-vote-ablation", action="store_true")
    parser.add_argument("--k64-register-k-scale-ablation", action="store_true")
    parser.add_argument("--k64-register-k-group-ablation", action="store_true")
    parser.add_argument("--k64-stage-k-group-ablation", action="store_true")
    parser.add_argument("--piecewise-v-ablation", action="store_true")
    parser.add_argument("--token-q-ablation", action="store_true")
    parser.add_argument("--token-k-ablation", action="store_true")
    parser.add_argument("--token-qk-transport-ablation", action="store_true")
    parser.add_argument("--center-k-ablation", action="store_true")
    parser.add_argument("--key-offset", action="store_true")
    parser.add_argument("--seed", type=int, default=_SEED)
    parser.add_argument(
        "--trace-cuda",
        action="store_true",
        help="Trace CUDA kernels at every selected length",
    )
    parser.add_argument("--chains", type=int, choices=(2, 4), default=2)
    parser.add_argument("--shape", type=parse_shape, action="append")
    args = parser.parse_args()
    root, baseline = (
        args.upstream.resolve(strict=True),
        args.baseline.resolve(strict=True),
    )
    revision = subprocess.check_output(
        ["git", "-C", str(root), "rev-parse", "HEAD"], text=True
    ).strip()
    if revision != _PINNED or sha256(baseline) != _VC_R094_SHA256:
        raise RuntimeError("Expected pinned Sage v2.2.0 and frozen VC R-094 artifacts")
    subprocess.run(
        ["git", "-C", str(root), "diff", "--quiet", "HEAD", "--"], check=True
    )
    if torch.cuda.current_stream() != torch.cuda.default_stream():
        raise RuntimeError("Pinned SageAttention requires the default stream")
    if torch.cuda.get_device_capability() != (8, 9):
        raise RuntimeError("This experimental build only targets SM89")
    candidate = build_probe(args.output.resolve(), args.chains)
    variants = {}
    if args.pv_ablation:
        for name, mode in (("vc_channel_v", 0), ("vc_direct_pv", 1), ("vc_hoist_v", 2)):
            path = candidate.with_name(f"{candidate.stem}_{name}.so")
            variants[name] = build_probe(
                path, args.chains, channel_v=True, pv_mode=mode
            )
    if args.prob_ablation:
        for name, mode in (
            ("vc_exp_e4m3", 1),
            ("vc_expcast_half_pair", 2),
            ("vc_expcast_piecewise", 3),
        ):
            path = candidate.with_name(f"{candidate.stem}_{name}.so")
            variants[name] = build_probe(path, args.chains, prob_mode=mode)
    if args.piecewise_v_ablation or args.token_q_ablation or args.token_k_ablation:
        for name, channel, pv, prob in (
            ("vc_channel_v", True, 0, 0),
            ("vc_hoist_v", True, 2, 0),
            ("vc_expcast_piecewise", False, 0, 3),
            ("vc_piecewise_channel_v", True, 0, 3),
            ("vc_piecewise_hoist_v", True, 2, 3),
        ):
            if name not in variants:
                path = candidate.with_name(f"{candidate.stem}_{name}.so")
                variants[name] = build_probe(
                    path, args.chains, channel_v=channel, pv_mode=pv, prob_mode=prob
                )
    if args.token_q_ablation or args.token_k_ablation:
        path = candidate.with_name(f"{candidate.stem}_vc_token_q.so")
        variants["vc_token_q"] = build_probe(
            path, args.chains, channel_v=True, pv_mode=2, prob_mode=3, token_q=True
        )
    if args.token_k_ablation:
        for name, token_q in (("vc_token_k", False), ("vc_token_qk", True)):
            path = candidate.with_name(f"{candidate.stem}_{name}.so")
            variants[name] = build_probe(
                path,
                args.chains,
                channel_v=True,
                pv_mode=2,
                prob_mode=3,
                token_q=token_q,
                token_k=True,
            )
    if args.token_qk_transport_ablation:
        for name, skip, pair in (
            ("vc_token_qk", False, False),
            ("vc_token_qk_skip", True, False),
            ("vc_token_qk_pair", False, True),
            ("vc_token_qk_skip_pair", True, True),
        ):
            if name not in variants:
                path = candidate.with_name(f"{candidate.stem}_{name}.so")
                variants[name] = build_probe(
                    path,
                    args.chains,
                    channel_v=True,
                    pv_mode=2,
                    prob_mode=3,
                    token_q=True,
                    token_k=True,
                    skip_pv_rescale=skip,
                    pair_k=pair,
                )
    if args.half2_expcast_ablation:
        for name, prob_mode in (
            ("vc_qk_exp2", 1),
            ("vc_qk_expcast_fp32", 3),
            ("vc_qk_expcast_half2", 4),
            ("vc_qk_expcast_half2_pack", 5),
            ("vc_qk_expcast_half2_sum", 6),
        ):
            path = candidate.with_name(f"{candidate.stem}_{name}.so")
            variants[name] = build_probe(
                path,
                args.chains,
                channel_v=True,
                pv_mode=2,
                prob_mode=prob_mode,
                token_q=True,
                token_k=True,
                skip_pv_rescale=True,
                pair_k=True,
            )
    if args.k_scale_pair_ablation:
        for name, token_k in (("vc_k_scale_token", 1), ("vc_k_scale_pair", 2)):
            path = candidate.with_name(f"{candidate.stem}_{name}.so")
            variants[name] = build_probe(
                path,
                args.chains,
                channel_v=True,
                pv_mode=2,
                prob_mode=5,
                token_q=True,
                token_k=token_k,
                skip_pv_rescale=True,
                pair_k=True,
            )
    if args.direct_pv_precision_ablation:
        for name, pv_mode in (
            ("vc_precise_hoist", 2),
            ("vc_precise_direct", 1),
            ("vc_precise_mixed_half", 3),
            ("vc_precise_mixed_quarter", 4),
        ):
            path = candidate.with_name(f"{candidate.stem}_{name}.so")
            variants[name] = build_probe(
                path,
                args.chains,
                channel_v=True,
                pv_mode=pv_mode,
                prob_mode=5,
                token_q=True,
                token_k=True,
                skip_pv_rescale=True,
                pair_k=True,
            )
    if args.pv_group_ablation or args.pv_fma_group_ablation:
        fma = args.pv_fma_group_ablation
        for width in (8, 2, 4, 16):
            name = f"vc_pv_group_{width}"
            path = candidate.with_name(f"{candidate.stem}_{name}.so")
            variants[name] = build_probe(
                path,
                args.chains,
                channel_v=True,
                pv_mode=2,
                prob_mode=8 if fma else 5,
                token_q=True,
                token_k=True,
                skip_pv_rescale=not fma,
                pair_k=True,
                pv_group=width,
                log2_score=fma,
                matrix_v=fma,
                stage_k_scale=fma,
            )
    if args.register_cap_ablation:
        for cap in (0, 152, 128):
            name = f"vc_register_cap_{cap}"
            path = candidate.with_name(f"{candidate.stem}_{name}.so")
            variants[name] = build_probe(
                path,
                args.chains,
                channel_v=True,
                pv_mode=2,
                prob_mode=5,
                token_q=True,
                token_k=True,
                skip_pv_rescale=True,
                pair_k=True,
                attention_max_registers=cap,
            )
    if args.matrix_v_dispatch_ablation:
        for name, matrix_v in (
            ("vc_matrix_v_standard", False),
            ("vc_matrix_v_extended", True),
        ):
            path = candidate.with_name(f"{candidate.stem}_{name}.so")
            variants[name] = build_probe(
                path,
                args.chains,
                channel_v=True,
                pv_mode=2,
                prob_mode=6,
                token_q=True,
                token_k=True,
                skip_pv_rescale=True,
                pair_k=True,
                matrix_v=matrix_v,
            )
    if args.log2_score_ablation:
        for name, log2_score in (("vc_score_natural", False), ("vc_score_log2", True)):
            path = candidate.with_name(f"{candidate.stem}_{name}.so")
            variants[name] = build_probe(
                path,
                args.chains,
                channel_v=True,
                pv_mode=2,
                prob_mode=5,
                token_q=True,
                token_k=True,
                skip_pv_rescale=True,
                pair_k=True,
                log2_score=log2_score,
            )
    if args.tile_sum_ablation:
        for name, prob_mode in (
            ("vc_sum_fp32", 5),
            ("vc_sum_pair", 6),
            ("vc_sum_tile", 7),
        ):
            path = candidate.with_name(f"{candidate.stem}_{name}.so")
            variants[name] = build_probe(
                path,
                args.chains,
                channel_v=True,
                pv_mode=2,
                prob_mode=prob_mode,
                token_q=True,
                token_k=True,
                skip_pv_rescale=True,
                pair_k=True,
                log2_score=True,
                matrix_v=True,
            )
    if args.clamped_rescale_ablation:
        for name, clamped_rescale in (
            ("vc_rescale_standard", False),
            ("vc_rescale_clamped", True),
        ):
            path = candidate.with_name(f"{candidate.stem}_{name}.so")
            variants[name] = build_probe(
                path,
                args.chains,
                channel_v=True,
                pv_mode=2,
                prob_mode=5,
                token_q=True,
                token_k=True,
                skip_pv_rescale=True,
                pair_k=True,
                log2_score=True,
                matrix_v=True,
                clamped_rescale=clamped_rescale,
            )
    if args.vector_k_scale_ablation:
        for name, vector_k_scale, stage_k_scale in (
            ("vc_scale_scalar", False, False),
            ("vc_scale_vector", True, False),
            ("vc_scale_staged", False, True),
        ):
            path = candidate.with_name(f"{candidate.stem}_{name}.so")
            variants[name] = build_probe(
                path,
                args.chains,
                channel_v=True,
                pv_mode=2,
                prob_mode=5,
                token_q=True,
                token_k=True,
                skip_pv_rescale=True,
                pair_k=True,
                log2_score=True,
                matrix_v=True,
                vector_k_scale=vector_k_scale,
                stage_k_scale=stage_k_scale,
            )
    if args.wide_k_ablation:
        for name, wide_pair_k in (
            ("vc_k_load_pair", 0),
            ("vc_k_load_quad", 1),
            ("vc_k_load_quad_swizzle", 2),
        ):
            path = candidate.with_name(f"{candidate.stem}_{name}.so")
            variants[name] = build_probe(
                path,
                args.chains,
                channel_v=True,
                pv_mode=2,
                prob_mode=5,
                token_q=True,
                token_k=True,
                skip_pv_rescale=True,
                pair_k=True,
                log2_score=True,
                matrix_v=True,
                stage_k_scale=True,
                wide_pair_k=wide_pair_k,
            )
    if args.wide_k_chains_ablation:
        for chains in (2, 1, 4):
            name = f"vc_wide_chains_{chains}"
            path = candidate.with_name(f"{candidate.stem}_{name}.so")
            variants[name] = build_probe(
                path,
                chains,
                channel_v=True,
                pv_mode=2,
                prob_mode=5,
                token_q=True,
                token_k=True,
                skip_pv_rescale=True,
                pair_k=True,
                log2_score=True,
                matrix_v=True,
                stage_k_scale=True,
                wide_pair_k=2,
            )
    if args.pv_rescale_branch_ablation:
        for name, skip, outer in (
            ("vc_pv_branch_inner", True, False),
            ("vc_pv_branch_outer", True, True),
            ("vc_pv_branch_fma", False, False),
        ):
            path = candidate.with_name(f"{candidate.stem}_{name}.so")
            variants[name] = build_probe(
                path,
                args.chains,
                channel_v=True,
                pv_mode=2,
                prob_mode=8,
                token_q=True,
                token_k=True,
                skip_pv_rescale=skip,
                pair_k=True,
                log2_score=True,
                matrix_v=True,
                stage_k_scale=True,
                pv_outer_rescale=outer,
            )

    if args.pv_fma_warps_ablation:
        for warps in (4, 2, 8):
            name = f"vc_pv_warps_{warps}"
            path = candidate.with_name(f"{candidate.stem}_{name}.so")
            variants[name] = build_probe(
                path,
                args.chains,
                channel_v=True,
                pv_mode=2,
                prob_mode=8,
                token_q=True,
                token_k=True,
                pair_k=True,
                log2_score=True,
                matrix_v=True,
                stage_k_scale=True,
                attention_warps=warps,
            )

    if args.pv_fma_schedule_ablation:
        for group, steady in ((0, False), (0, True), (1, False), (1, True)):
            name = f"vc_pv_schedule_{group}_{int(steady)}"
            path = candidate.with_name(f"{candidate.stem}_{name}.so")
            variants[name] = build_probe(
                path,
                args.chains,
                channel_v=True,
                pv_mode=2,
                prob_mode=8,
                token_q=True,
                token_k=True,
                pair_k=True,
                log2_score=True,
                matrix_v=True,
                stage_k_scale=True,
                cta_head_group=group,
                steady_prefetch=steady,
            )

    if args.denominator_tree_ablation:
        for mode in (0, 1, 2):
            name = f"vc_den_tree_{mode}"
            path = candidate.with_name(f"{candidate.stem}_{name}.so")
            variants[name] = build_probe(
                path,
                args.chains,
                channel_v=True,
                pv_mode=2,
                prob_mode=8,
                token_q=True,
                token_k=True,
                skip_pv_rescale=True,
                pair_k=True,
                log2_score=True,
                matrix_v=True,
                stage_k_scale=True,
                denominator_tree=mode,
            )
    if args.late_denominator_ablation:
        for name, late in (("vc_den_tile", False), ("vc_den_late", True)):
            path = candidate.with_name(f"{candidate.stem}_{name}.so")
            variants[name] = build_probe(
                path,
                args.chains,
                channel_v=True,
                pv_mode=2,
                prob_mode=8,
                token_q=True,
                token_k=True,
                skip_pv_rescale=True,
                pair_k=True,
                log2_score=True,
                matrix_v=True,
                stage_k_scale=True,
                late_denominator=late,
            )
    if args.steady_prefetch_ablation:
        for name, steady in (
            ("vc_prefetch_dynamic", False),
            ("vc_prefetch_steady", True),
        ):
            path = candidate.with_name(f"{candidate.stem}_{name}.so")
            variants[name] = build_probe(
                path,
                args.chains,
                channel_v=True,
                pv_mode=2,
                prob_mode=8,
                token_q=True,
                token_k=True,
                skip_pv_rescale=True,
                pair_k=True,
                log2_score=True,
                matrix_v=True,
                stage_k_scale=True,
                steady_prefetch=steady,
            )

    if args.cta_head_group_ablation:
        for group in (0, 1, 16):
            name = f"vc_cta_head_group_{group}"
            path = candidate.with_name(f"{candidate.stem}_{name}.so")
            variants[name] = build_probe(
                path,
                args.chains,
                channel_v=True,
                pv_mode=2,
                prob_mode=8,
                token_q=True,
                token_k=True,
                skip_pv_rescale=True,
                pair_k=True,
                log2_score=True,
                matrix_v=True,
                stage_k_scale=True,
                cta_head_group=group,
            )
    if args.horner_expcast_ablation:
        for name, mode in (
            ("vc_expcast_standard", 5),
            ("vc_expcast_horner", 8),
            ("vc_expcast_horner_early_clip", 9),
        ):
            path = candidate.with_name(f"{candidate.stem}_{name}.so")
            variants[name] = build_probe(
                path,
                args.chains,
                channel_v=True,
                pv_mode=2,
                prob_mode=mode,
                token_q=True,
                token_k=True,
                skip_pv_rescale=True,
                pair_k=True,
                log2_score=True,
                matrix_v=True,
                stage_k_scale=True,
            )
    if args.fp16_pv_ablation:
        for name, mode in (
            ("vc_pv_fp32", 0),
            ("vc_pv_fp32_small", 1),
            ("vc_pv_fp16_small", 2),
        ):
            path = candidate.with_name(f"{candidate.stem}_{name}.so")
            variants[name] = build_probe(
                path,
                args.chains,
                channel_v=True,
                pv_mode=2,
                prob_mode=5,
                token_q=True,
                token_k=True,
                skip_pv_rescale=True,
                pair_k=True,
                log2_score=True,
                matrix_v=True,
                stage_k_scale=True,
                pv_small_prob=mode,
            )
    if args.split_kv_ablation:
        for pv_mode, splits in ((2, 1), (2, 2), (2, 4), (1, 1), (1, 2), (1, 4)):
            prefix = "vc_split_kv" if pv_mode == 2 else "vc_direct_split_kv"
            name = f"{prefix}_{splits}"
            path = candidate.with_name(f"{candidate.stem}_{name}.so")
            variants[name] = build_probe(
                path,
                args.chains,
                channel_v=True,
                pv_mode=pv_mode,
                prob_mode=5,
                token_q=True,
                token_k=True,
                skip_pv_rescale=True,
                pair_k=True,
                log2_score=True,
                matrix_v=True,
                stage_k_scale=True,
                kv_splits=splits,
            )
    if args.k64_half_pv_ablation or args.k64_half_warp_ablation:
        half_pv_specs = [
            ("vc_k64_separate_pv_r160", False, 160, 1, False, 4),
            ("vc_k64_joined_scaled_fp16_r160", True, 160, 128, True, 4),
        ]
        if args.k64_half_pv_ablation:
            half_pv_specs.extend((
                ("vc_k64_joined_fp32", True, 0, 1, False, 4),
                ("vc_k64_joined_scaled_fp32", True, 0, 128, False, 4),
                ("vc_k64_joined_scaled_fp16", True, 0, 128, True, 4),
            ))
        if args.k64_half_warp_ablation:
            half_pv_specs.extend(
                (f"vc_k64_half_w{warps}_r{cap}", True, cap, 128, True, warps)
                for warps, cap in ((3, 160), (5, 160), (6, 160), (4, 128))
            )
        for name, joined, cap, scale, half, warps in half_pv_specs:
            path = candidate.with_name(f"{candidate.stem}_{name}.so")
            variants[name] = build_probe(
                path,
                args.chains,
                channel_v=True,
                pv_mode=2,
                prob_mode=8,
                token_q=True,
                token_k=True,
                pair_k=True,
                log2_score=True,
                matrix_v=True,
                stage_k_scale=True,
                online_k64=1,
                pv_group=16,
                attention_warps=warps,
                attention_max_registers=cap,
                join_k64_pv=joined,
                k64_v_scale=scale,
                k64_pv_half=half,
            )
    if args.k64_joined_pv_ablation:
        for name, online_k64, cap, joined in (
            ("vc_k32_control", 0, 0, False),
            ("vc_k64_separate_pv_r0", 1, 0, False),
            ("vc_k64_joined_pv_r0", 1, 0, True),
            ("vc_k64_separate_pv_r160", 1, 160, False),
            ("vc_k64_joined_pv_r160", 1, 160, True),
        ):
            path = candidate.with_name(f"{candidate.stem}_{name}.so")
            variants[name] = build_probe(
                path,
                args.chains,
                channel_v=True,
                pv_mode=2,
                prob_mode=8,
                token_q=True,
                token_k=True,
                pair_k=True,
                log2_score=True,
                matrix_v=True,
                stage_k_scale=True,
                online_k64=online_k64,
                pv_group=16 if online_k64 else 8,
                attention_max_registers=cap,
                join_k64_pv=joined,
            )
    if args.k64_load_schedule_ablation:
        for name, interleaved in (("vc_k64_loads_together", False), ("vc_k64_loads_interleaved", True)):
            path = candidate.with_name(f"{candidate.stem}_{name}.so")
            variants[name] = build_probe(
                path,
                args.chains,
                channel_v=True,
                pv_mode=2,
                prob_mode=8,
                token_q=True,
                token_k=True,
                pair_k=True,
                log2_score=True,
                matrix_v=True,
                stage_k_scale=True,
                online_k64=1,
                pv_group=16,
                attention_max_registers=160,
                join_k64_pv=True,
                k64_v_scale=128,
                k64_pv_half=True,
                interleave_k64_loads=interleaved,
            )
    if args.k128_grouped_pv_ablation:
        for name, scale, cap, grouped in (
            ("vc_k64_v128_r160", 128, 160, False),
            ("vc_k64_v256_r160", 256, 160, False),
            ("vc_k128_v256_r160", 256, 160, True),
            ("vc_k128_v256_r168", 256, 168, True),
        ):
            path = candidate.with_name(f"{candidate.stem}_{name}.so")
            variants[name] = build_probe(
                path,
                args.chains,
                channel_v=True,
                pv_mode=2,
                prob_mode=8,
                token_q=True,
                token_k=True,
                pair_k=True,
                log2_score=True,
                matrix_v=True,
                stage_k_scale=True,
                online_k64=1,
                pv_group=16,
                attention_max_registers=cap,
                join_k64_pv=True,
                k64_v_scale=scale,
                k64_pv_half=True,
                grouped_k128_pv=grouped,
            )
    if (
        args.k64_fold_denominator_ablation
        or args.k64_late_denominator_ablation
        or args.k64_register_probability_ablation
        or args.k64_prepack_matrix_k_ablation
    ):
        denominator_variants = [
            ("vc_separate_k32_denominator", False, False, False, False),
            ("vc_folded_k64_denominator", True, False, False, False),
        ]
        if args.k64_late_denominator_ablation:
            denominator_variants.append(("vc_late_k64_denominator", True, True, False, False))
        if args.k64_register_probability_ablation or args.k64_prepack_matrix_k_ablation:
            denominator_variants.append(("vc_register_pv_probability", True, False, True, False))
        if args.k64_prepack_matrix_k_ablation:
            denominator_variants.append(("vc_prepack_matrix_k", True, False, True, True))
        for name, fold, late, register, prepack in denominator_variants:
            path = candidate.with_name(f"{candidate.stem}_{name}.so")
            variants[name] = build_probe(
                path,
                args.chains,
                channel_v=True,
                pv_mode=2,
                prob_mode=8,
                token_q=True,
                token_k=True,
                log2_score=True,
                matrix_v=True,
                stage_k_scale=True,
                online_k64=1,
                pv_group=16,
                attention_max_registers=160,
                join_k64_pv=True,
                k64_v_scale=128,
                k64_pv_half=True,
                matrix_k=True,
                k64_fold_denominator=fold,
                late_denominator=late,
                register_pv_probability=register,
                prepack_matrix_k=prepack,
            )
    if (
        args.k64_register_half2_denominator_ablation
        or args.k64_expcast_pack4_ablation
        or args.k64_register_expcast_clip_ablation
        or args.k64_register_expcast_round_ablation
        or args.k64_register_peak_vote_ablation
        or args.k64_register_k_scale_ablation
        or args.k64_register_k_group_ablation
    ):
        if "vc_register_pv_probability" in variants:
            parser.error("Run the half2 denominator probe separately from other K64 probability probes")
        variants_to_build = [
            ("vc_register_pv_probability", 0, False, 1, 8),
            ("vc_register_half2_denominator", 2, False, 1, 8),
        ]
        if args.k64_expcast_pack4_ablation or args.k64_register_expcast_clip_ablation:
            variants_to_build.append(("vc_expcast_pack4", 2, True, 1, 8))
        if args.k64_register_expcast_clip_ablation or args.k64_register_expcast_round_ablation:
            variants_to_build.extend([
                ("vc_register_expcast_clip", 2, False, 1, 9),
                ("vc_register_expcast_clip_pack4", 2, True, 1, 9),
            ])
        if args.k64_register_expcast_round_ablation:
            variants_to_build.append(("vc_register_expcast_round_normal", 2, True, 1, 9))
        if args.k64_register_peak_vote_ablation:
            variants_to_build.append(("vc_register_peak_vote", 2, False, 1, 8))
        if args.k64_register_k_scale_ablation or args.k64_register_k_group_ablation:
            variants_to_build.append(("vc_register_tile_k_scale", 2, False, 0, 8))
        if args.k64_register_k_group_ablation:
            variants_to_build.extend(
                (f"vc_register_k_scale_group_{group}", 2, False, group, 8)
                for group in (8, 16)
            )
        for name, tree, pack4, token_k, prob_mode in variants_to_build:
            path = candidate.with_name(f"{candidate.stem}_{name}.so")
            variants[name] = build_probe(
                path,
                args.chains,
                channel_v=True,
                pv_mode=2,
                prob_mode=prob_mode,
                token_q=True,
                token_k=token_k,
                log2_score=True,
                matrix_v=True,
                stage_k_scale=token_k == 1,
                online_k64=1,
                pv_group=16,
                attention_max_registers=160,
                join_k64_pv=True,
                k64_v_scale=128,
                k64_pv_half=True,
                matrix_k=True,
                k64_fold_denominator=True,
                register_pv_probability=True,
                denominator_tree=tree,
                expcast_pack4=pack4,
                expcast_round_normal=name == "vc_register_expcast_round_normal",
                k64_peak_vote=name == "vc_register_peak_vote",
            )
    if args.k64_stage_k_group_ablation:
        for name, group, stage in (
            ("vc_register_token_k_control", 1, True),
            ("vc_register_group4_global", 4, False),
            ("vc_register_group4_staged", 4, True),
        ):
            path = candidate.with_name(f"{candidate.stem}_{name}.so")
            variants[name] = build_probe(
                path,
                args.chains,
                channel_v=True,
                pv_mode=2,
                prob_mode=8,
                token_q=True,
                token_k=group,
                log2_score=True,
                matrix_v=True,
                stage_k_scale=stage,
                online_k64=1,
                pv_group=16,
                attention_max_registers=160,
                join_k64_pv=True,
                k64_v_scale=128,
                k64_pv_half=True,
                matrix_k=True,
                k64_fold_denominator=True,
                register_pv_probability=True,
                denominator_tree=2,
            )
    if args.defer_q_scale_ablation:
        for name, deferred in (("vc_q_scale_in_score", False), ("vc_q_scale_in_expcast", True)):
            path = candidate.with_name(f"{candidate.stem}_{name}.so")
            variants[name] = build_probe(
                path, args.chains, channel_v=True, pv_mode=2, prob_mode=8,
                token_q=True, token_k=True, log2_score=True, matrix_v=True,
                stage_k_scale=True, online_k64=1, pv_group=16,
                attention_max_registers=160, join_k64_pv=True, k64_v_scale=128,
                k64_pv_half=True, matrix_k=True, defer_q_scale=deferred,
            )
    if args.fused_qk_prepare_ablation:
        for name, fused in (("vc_separate_qk_prepare", False), ("vc_fused_qk_prepare", True)):
            path = candidate.with_name(f"{candidate.stem}_{name}.so")
            variants[name] = build_probe(
                path, args.chains, channel_v=True, pv_mode=2, prob_mode=8,
                token_q=True, token_k=True, log2_score=True, matrix_v=True,
                stage_k_scale=True, online_k64=1, pv_group=16,
                attention_max_registers=160, join_k64_pv=True, k64_v_scale=128,
                k64_pv_half=True, matrix_k=True, fused_qk_prepare=fused,
            )
    if args.k64_warp_operand_reuse_ablation:
        for name, groups, cap in (("vc_warp_reuse_control", 0, 160), ("vc_warp_reuse_q64", 1, 160),
                                  ("vc_warp_reuse_q128", 2, 0), ("vc_warp_reuse_q128_r216", 2, 216)):
            path = candidate.with_name(f"{candidate.stem}_{name}.so")
            variants[name] = build_probe(
                path,
                args.chains,
                channel_v=True,
                pv_mode=2,
                prob_mode=8,
                token_q=True,
                token_k=True,
                log2_score=True,
                matrix_v=True,
                stage_k_scale=True,
                online_k64=1,
                pv_group=16,
                attention_max_registers=cap,
                join_k64_pv=True,
                k64_v_scale=128,
                k64_pv_half=True,
                matrix_k=True,
                warp_query_groups=groups,
            )
    if args.k64_tensor_denominator_ablation:
        for name, tensor_denominator in (("vc_scalar_denominator", False), ("vc_tensor_denominator", True)):
            path = candidate.with_name(f"{candidate.stem}_{name}.so")
            variants[name] = build_probe(
                path,
                args.chains,
                channel_v=True,
                pv_mode=2,
                prob_mode=8,
                token_q=True,
                token_k=True,
                log2_score=True,
                matrix_v=True,
                stage_k_scale=True,
                online_k64=1,
                pv_group=16,
                attention_max_registers=160,
                join_k64_pv=True,
                k64_v_scale=128,
                k64_pv_half=True,
                matrix_k=True,
                tensor_denominator=tensor_denominator,
            )
    if args.k64_matrix_k_ablation:
        for name, matrix_k in (("vc_pair_load_k", False), ("vc_matrix_k", True)):
            path = candidate.with_name(f"{candidate.stem}_{name}.so")
            variants[name] = build_probe(
                path,
                args.chains,
                channel_v=True,
                pv_mode=2,
                prob_mode=8,
                token_q=True,
                token_k=True,
                pair_k=not matrix_k,
                log2_score=True,
                matrix_v=True,
                stage_k_scale=True,
                online_k64=1,
                pv_group=16,
                attention_max_registers=160,
                join_k64_pv=True,
                k64_v_scale=128,
                k64_pv_half=True,
                matrix_k=matrix_k,
            )
    if args.packed_score_ablation:
        for name, packed in (("vc_fp32_score", False), ("vc_packed_score", True)):
            path = candidate.with_name(f"{candidate.stem}_{name}.so")
            variants[name] = build_probe(
                path,
                args.chains,
                channel_v=True,
                pv_mode=2,
                prob_mode=8,
                token_q=True,
                token_k=True,
                pair_k=True,
                log2_score=True,
                matrix_v=True,
                stage_k_scale=True,
                packed_score=packed,
            )
    if args.pv_fma_split_ablation is not None:
        split_counts = args.pv_fma_split_ablation or (2, 4, 8, 16, 32)
        for splits in sorted({1, *split_counts}):
            name = f"vc_pv_fma_split_{splits}"
            path = candidate.with_name(f"{candidate.stem}_{name}.so")
            variants[name] = build_probe(
                path,
                args.chains,
                channel_v=True,
                pv_mode=2,
                prob_mode=8,
                token_q=True,
                token_k=True,
                pair_k=True,
                log2_score=True,
                matrix_v=True,
                stage_k_scale=True,
                kv_splits=splits,
            )

    if args.pv_fma_matrix_ablation:
        for matrix in (False, True):
            name = f"vc_pv_fma_matrix_{int(matrix)}"
            path = candidate.with_name(f"{candidate.stem}_{name}.so")
            variants[name] = build_probe(
                path,
                args.chains,
                channel_v=True,
                pv_mode=2,
                prob_mode=8,
                token_q=True,
                token_k=True,
                pair_k=True,
                log2_score=True,
                matrix_v=matrix,
                stage_k_scale=matrix,
                attention_warps=4,
            )

    if args.pv_fma_chain_ablation:
        for chains in (1, 2, 4):
            name = f"vc_pv_fma_chain_{chains}"
            path = candidate.with_name(f"{candidate.stem}_{name}.so")
            variants[name] = build_probe(
                path,
                chains,
                channel_v=True,
                pv_mode=2,
                prob_mode=8,
                token_q=True,
                token_k=True,
                pair_k=True,
                log2_score=True,
                matrix_v=True,
                stage_k_scale=True,
                attention_warps=4,
            )

    if args.pv_fma_register_ablation:
        for cap in (0, 176, 160, 152):
            name = f"vc_pv_fma_reg_{cap}"
            path = candidate.with_name(f"{candidate.stem}_{name}.so")
            variants[name] = build_probe(
                path,
                args.chains,
                channel_v=True,
                pv_mode=2,
                prob_mode=8,
                token_q=True,
                token_k=True,
                pair_k=True,
                log2_score=True,
                matrix_v=True,
                stage_k_scale=True,
                attention_warps=4,
                attention_max_registers=cap,
            )

    if args.pv_fma_group_tile_ablation:
        for group in (4, 8, 16):
            for tile_name, online_k64, cap in (("k32", 0, 0), ("k64r160", 1, 160)):
                name = f"vc_pv_fma_{tile_name}_g{group}"
                path = candidate.with_name(f"{candidate.stem}_{name}.so")
                variants[name] = build_probe(
                    path,
                    args.chains,
                    channel_v=True,
                    pv_mode=2,
                    prob_mode=8,
                    token_q=True,
                    token_k=True,
                    pair_k=True,
                    log2_score=True,
                    matrix_v=True,
                    stage_k_scale=True,
                    online_k64=online_k64,
                    attention_warps=4,
                    attention_max_registers=cap,
                    pv_group=group,
                )

    if args.online_k64_register_ablation:
        for cap in (0, 176, 160, 152):
            name = f"vc_online_k64_reg_{cap}"
            path = candidate.with_name(f"{candidate.stem}_{name}.so")
            variants[name] = build_probe(
                path,
                args.chains,
                channel_v=True,
                pv_mode=2,
                prob_mode=8,
                token_q=True,
                token_k=True,
                pair_k=True,
                log2_score=True,
                matrix_v=True,
                stage_k_scale=True,
                online_k64=1,
                attention_warps=4,
                attention_max_registers=cap,
            )

    if args.online_k64_warp_ablation:
        for warps in (2, 4, 8):
            for tile_name, online_k64 in (("k32", 0), ("k64", 1)):
                name = f"vc_online_{tile_name}_w{warps}"
                path = candidate.with_name(f"{candidate.stem}_{name}.so")
                variants[name] = build_probe(
                    path,
                    args.chains,
                    channel_v=True,
                    pv_mode=2,
                    prob_mode=8,
                    token_q=True,
                    token_k=True,
                    skip_pv_rescale=False,
                    pair_k=True,
                    log2_score=True,
                    matrix_v=True,
                    stage_k_scale=True,
                    online_k64=online_k64,
                    attention_warps=warps,
                )

    if args.online_k64_ablation or args.online_k64_fma_ablation:
        fma = args.online_k64_fma_ablation
        for name, online_k64 in (
            ("vc_online_k32", 0),
            ("vc_online_k64", 1),
            ("vc_online_k64_park", 2),
            ("vc_online_k64_vector", 3),
            ("vc_online_k64_overlap", 4),
        ):
            path = candidate.with_name(f"{candidate.stem}_{name}.so")
            variants[name] = build_probe(
                path,
                args.chains,
                channel_v=True,
                pv_mode=2,
                prob_mode=8 if fma else 4,
                token_q=True,
                token_k=True,
                skip_pv_rescale=not fma,
                log2_score=fma,
                matrix_v=fma,
                stage_k_scale=fma,
                pair_k=True,
                online_k64=online_k64,
            )
    if args.q128_ablation:
        path = candidate.with_name(f"{candidate.stem}_vc_q128.so")
        variants["vc_q128"] = build_probe(path, args.chains, attention_warps=8)
    if args.skip_pv_rescale_ablation or args.pair_k_ablation:
        path = candidate.with_name(f"{candidate.stem}_vc_skip_rescale.so")
        variants["vc_skip_rescale"] = build_probe(
            path, args.chains, skip_pv_rescale=True
        )
    if args.pair_k_ablation:
        path = candidate.with_name(f"{candidate.stem}_vc_pair_k.so")
        variants["vc_pair_k"] = build_probe(
            path, args.chains, skip_pv_rescale=True, pair_k=True
        )
    sys.path.insert(0, str(root))
    sage = importlib.import_module("sageattention")
    binaries = {}
    for suffix in ("_qattn_sm89", "_fused"):
        module = importlib.import_module(f"sageattention.{suffix}")
        binary = Path(module.__file__).resolve(strict=True)
        if not binary.is_relative_to(root):
            raise RuntimeError(f"Unexpected SageAttention binary: {binary}")
        binaries[suffix] = {"file": binary.name, "sha256": sha256(binary)}
    torch.set_float32_matmul_precision("highest")
    shapes = args.shape or [(7, 73397)]
    with torch.inference_mode():
        cases = [
            compare(
                h,
                s,
                sage,
                baseline,
                candidate,
                variants,
                args.seed,
                center_k=args.center_k_ablation,
                key_offset=args.key_offset,
                trace_cuda=args.trace_cuda,
            )
            for h, s in shapes
        ]
    print(
        json.dumps(
            {
                "device": torch.cuda.get_device_name(),
                "compute_capability": torch.cuda.get_device_capability(),
                "torch": torch.__version__,
                "sage_revision": revision,
                "sageattention_binaries": binaries,
                "seed": args.seed,
                "center_k_ablation": args.center_k_ablation,
                "key_offset": "BF16 linear ramp [-2, 2]" if args.key_offset else None,
                "kernel_source_sha256": sha256(
                    csrc_path("attention", "vc_attention_sm89_kernel.cu")
                ),
                "baseline_sha256": sha256(baseline),
                "qk_chains": args.chains,
                "ablation_sha256": {
                    name: sha256(path) for name, path in variants.items()
                },
                "candidate_sha256": sha256(candidate),
                "candidate": "INT8 symmetric per-32-token Q/K quantization + INT8 MMA; FP8 PV and ExpCast unchanged",
                "timing": "default-stream eager CUDA events; all preparation included; 10 warmups, 5 rotated rounds",
                "cases": cases,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
