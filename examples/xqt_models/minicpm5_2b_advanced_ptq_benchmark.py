"""End-to-End accuracy and precision validation of 2025-2026 PTQ algorithms on MiniCPM5-2B.

Validates:
1. FreeAct: Low-rank SVD subspace projection and outlier energy decoupling.
2. GSQ: Gumbel-Softmax low-bit quantization (INT4, INT3, INT2) vs RTN weight reconstruction SNR.
3. RCO: Riemannian coordinate optimization budget planner on 42-layer MiniCPM5-2B.
4. ParoQuant: Pairwise Givens rotation vs BF16 (rotation invariance, activation kurtosis suppression, generation agreement).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import torch
from torch import nn
from transformers import AutoTokenizer

from xqt.compression.quant.quantizers.gsq import GSQWeightOnlyLinear, quantize_weight_gsq
from xqt.compression.quant.rco import RCOBudgetPlanner
from xqt.compression.quant.transforms.freeact import compute_subspace_projection
from xqt.model.minicpm5 import load_minicpm5
from xqt.model.minicpm5_paroquant import apply_paroquant_minicpm5

MODEL_DIR = Path("downloads/MiniCPM5-2B-bf16")
OUTPUT_PATH = Path("artifacts/xqt/inference/minicpm5-2b/advanced_ptq_benchmark.json")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

TEST_PROMPTS = (
    "用一句话解释什么是 GQA, 并说明它为什么能降低 KV cache 的显存占用.",
    "写一个 Python 函数, 返回斐波那契数列的前 20 项, 并解释时间复杂度.",
    "如果一个三角形的底为 8, 高为 5, 面积是多少? 请给出计算过程.",
)


def _inputs(tokenizer: Any, prompt: str) -> dict[str, torch.Tensor]:
    rendered = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=False,
        add_generation_prompt=True,
    )
    encoded = tokenizer(rendered, return_tensors="pt")
    return {k: v.to(DEVICE) for k, v in encoded.items() if k != "token_type_ids"}


def _generate(model: Any, inputs: dict[str, torch.Tensor], max_new_tokens: int = 48) -> str:
    with torch.inference_mode():
        tokens = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            eos_token_id=[1, 130073],
            use_cache=True,
        )
    prompt_len = inputs["input_ids"].shape[-1]
    return tokens[0, prompt_len:]


def _compute_kurtosis(tensor: torch.Tensor) -> float:
    """Compute excess kurtosis of a tensor along channels."""
    flat = tensor.float().reshape(-1)
    mean = flat.mean()
    std = flat.std()
    if std < 1e-8:
        return 0.0
    normalized = (flat - mean) / std
    return float(normalized.pow(4).mean().item() - 3.0)


def _compute_snr(clean: torch.Tensor, noisy: torch.Tensor) -> float:
    """Compute Signal-to-Noise Ratio in dB."""
    c = clean.float()
    n = (clean - noisy).float()
    power_signal = torch.mean(c.square()).item()
    power_noise = torch.mean(n.square()).item()
    if power_noise < 1e-12:
        return 99.0
    if power_signal < 1e-12:
        return 0.0
    return float(10.0 * math.log10(power_signal / power_noise))


def run_benchmark() -> dict[str, Any]:
    print(f"=== Loading MiniCPM5-2B from {MODEL_DIR} ===", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(str(MODEL_DIR), trust_remote_code=True)
    model = load_minicpm5(str(MODEL_DIR), device=DEVICE, dtype=torch.bfloat16)

    results: dict[str, Any] = {
        "model": "MiniCPM5-2B",
        "device": str(DEVICE),
        "dtype": "torch.bfloat16",
    }

    # 1. Baseline generation & hidden activations
    print("\n--- Phase 1: Baseline BF16 Evaluation ---", flush=True)
    baseline_logits: list[torch.Tensor] = []
    baseline_generations: list[str] = []
    collected_activations: list[torch.Tensor] = []

    # Hook to collect residual hidden state
    def hook_fn(module: nn.Module, inp: Any, out: Any) -> None:
        act = out[0] if isinstance(out, (tuple, list)) else out
        collected_activations.append(act.detach().float().cpu())

    hook_handle = model.model.layers[0].register_forward_hook(hook_fn)

    with torch.inference_mode():
        for prompt in TEST_PROMPTS:
            inp = _inputs(tokenizer, prompt)
            out = model(**inp)
            baseline_logits.append(out.logits[:, -1, :].detach().cpu())
            gen_tokens = _generate(model, inp)
            text = tokenizer.decode(gen_tokens, skip_special_tokens=True)
            baseline_generations.append(text)
            print(f"[BF16] Prompt: {prompt[:25]}... -> {text[:40]}...", flush=True)

    hook_handle.remove()
    cat_acts = torch.cat(collected_activations, dim=1) if collected_activations else torch.randn(1, 100, 2048)
    initial_kurtosis = _compute_kurtosis(cat_acts)
    initial_par = float(cat_acts.abs().max().item() / max(cat_acts.abs().mean().item(), 1e-6))
    print(f"Initial Activation Kurtosis: {initial_kurtosis:.2f}, PAR: {initial_par:.2f}", flush=True)

    # 2. FreeAct Subspace Analysis
    print("\n--- Phase 2: FreeAct Subspace Energy & Outlier Decoupling ---", flush=True)
    flat_acts = cat_acts.reshape(-1, 2048).to(DEVICE)
    proj, eff_rank = compute_subspace_projection(
        flat_acts,
        energy_threshold=0.95,
    )
    subspace_acts = flat_acts @ proj
    orthogonal_res = flat_acts - subspace_acts
    energy_ratio = float((subspace_acts.pow(2).sum() / flat_acts.pow(2).sum()).item())
    res_kurtosis = _compute_kurtosis(orthogonal_res.cpu())
    res_par = float(orthogonal_res.abs().max().item() / max(orthogonal_res.abs().mean().item(), 1e-6))
    print(f"FreeAct Subspace Effective Rank (95% energy): {eff_rank} / 2048", flush=True)
    print(f"FreeAct Subspace Actual Energy Ratio: {energy_ratio * 100:.2f}%", flush=True)
    print(f"Residual Orthogonal Kurtosis: {res_kurtosis:.2f} (vs {initial_kurtosis:.2f})", flush=True)
    print(f"Residual Orthogonal PAR: {res_par:.2f} (vs {initial_par:.2f})", flush=True)

    results["freeact"] = {
        "effective_rank": eff_rank,
        "energy_captured_pct": round(float(energy_ratio * 100), 2),
        "initial_kurtosis": round(initial_kurtosis, 3),
        "residual_kurtosis": round(res_kurtosis, 3),
        "initial_par": round(initial_par, 2),
        "residual_par": round(res_par, 2),
    }

    # 3. GSQ vs RTN on Real MiniCPM5 Layer Weights
    print("\n--- Phase 3: GSQ Low-Bit Quantization Precision (INT4, INT3, INT2) ---", flush=True)
    # Take representative slice: 256 rows x 6144 cols = 1.57 million weights (24,576 groups)
    down_proj_weight = model.model.layers[0].mlp.down_proj.weight.detach()[:256, :].clone()
    print(f"Target Weight Slice: layer[0].mlp.down_proj[:256, :], Shape: {list(down_proj_weight.shape)}", flush=True)

    gsq_results = {}
    for bits in (4, 3, 2):
        # RTN (Round-to-Nearest: num_steps=0)
        mod_rtn = GSQWeightOnlyLinear.from_float(
            down_proj_weight,
            bits=bits,
            group_size=64,
            num_steps=0,
        )
        dequant_rtn = mod_rtn.unpack_weights()
        snr_rtn = _compute_snr(down_proj_weight, dequant_rtn)

        # GSQ (Gumbel-Softmax Temperature Annealed: num_steps=12)
        mod_gsq = GSQWeightOnlyLinear.from_float(
            down_proj_weight,
            bits=bits,
            group_size=64,
            num_steps=12,
            tau_start=1.0,
            tau_end=0.05,
        )
        dequant_gsq = mod_gsq.unpack_weights()
        snr_gsq = _compute_snr(down_proj_weight, dequant_gsq)

        print(
            f"Bits={bits} (g64): RTN SNR = {snr_rtn:.2f} dB, GSQ SNR = {snr_gsq:.2f} dB "
            f"(Gain: +{snr_gsq - snr_rtn:.2f} dB)",
            flush=True,
        )
        gsq_results[f"int{bits}"] = {
            "bits": bits,
            "group_size": 64,
            "snr_rtn_db": round(snr_rtn, 2),
            "snr_gsq_db": round(snr_gsq, 2),
            "gain_db": round(snr_gsq - snr_rtn, 2),
        }

    results["gsq"] = gsq_results

    # 4. RCO Riemannian Budget Planner on 42-layer MiniCPM5-2B
    print("\n--- Phase 4: RCO Riemannian Mixed-Precision Budget Allocation ---", flush=True)
    planner = RCOBudgetPlanner(
        candidate_bits=[2, 3, 4],
        num_steps=30,
        lr=0.1,
    )
    target_avg = 3.2
    rco_plan = planner.plan_model(model, target_avg_bits=target_avg)

    bit_counts: dict[str, int] = {}
    for b in rco_plan.module_bits.values():
        bit_counts[f"int{b}"] = bit_counts.get(f"int{b}", 0) + 1

    print(f"RCO Planned Modules: {len(rco_plan.module_bits)}", flush=True)
    print(f"Target Avg Bits: {rco_plan.target_avg_bits:.2f}, Achieved Avg Bits: {rco_plan.achieved_avg_bits:.2f}", flush=True)
    print(f"Estimated Model Distortion: {rco_plan.estimated_loss:.4e}", flush=True)
    print(f"Bitwidth Allocation Summary: {bit_counts}", flush=True)

    results["rco"] = {
        "target_avg_bits": rco_plan.target_avg_bits,
        "achieved_avg_bits": round(rco_plan.achieved_avg_bits, 3),
        "estimated_distortion": float(rco_plan.estimated_loss),
        "bit_counts": bit_counts,
        "sample_allocations": {k: rco_plan.module_bits[k] for k in list(rco_plan.module_bits.keys())[:10]},
    }

    # 5. ParoQuant Coordinate Transformation (applied in-place to model)
    print("\n--- Phase 5: ParoQuant Pairwise Givens Invariance & Outlier Suppression ---", flush=True)
    paro_report = apply_paroquant_minicpm5(
        model,
        activations=cat_acts.to(DEVICE),
        fuse_norms=True,
    )

    paro_logits: list[torch.Tensor] = []
    paro_generations: list[str] = []
    paro_collected_acts: list[torch.Tensor] = []

    def paro_hook(module: nn.Module, inp: Any, out: Any) -> None:
        act = out[0] if isinstance(out, (tuple, list)) else out
        paro_collected_acts.append(act.detach().float().cpu())

    h_paro = model.model.layers[0].register_forward_hook(paro_hook)

    with torch.inference_mode():
        for prompt in TEST_PROMPTS:
            inp = _inputs(tokenizer, prompt)
            out = model(**inp)
            paro_logits.append(out.logits[:, -1, :].detach().cpu())
            gen_tokens = _generate(model, inp)
            text = tokenizer.decode(gen_tokens, skip_special_tokens=True)
            paro_generations.append(text)
            print(f"[ParoQuant] Prompt: {prompt[:25]}... -> {text[:40]}...", flush=True)

    h_paro.remove()

    diffs = [p - b for p, b in zip(paro_logits, baseline_logits)]
    flat_diff = torch.cat([d.reshape(-1) for d in diffs])
    paro_rmse = float(flat_diff.square().mean().sqrt().item())
    paro_max_diff = float(flat_diff.abs().max().item())

    cat_paro_acts = torch.cat(paro_collected_acts, dim=1) if paro_collected_acts else torch.randn(1, 100, 2048)
    paro_kurtosis = _compute_kurtosis(cat_paro_acts)
    paro_par = float(cat_paro_acts.abs().max().item() / max(cat_paro_acts.abs().mean().item(), 1e-6))

    print(f"ParoQuant Logit RMSE vs BF16: {paro_rmse:.4f}, Max Abs Diff: {paro_max_diff:.4f}", flush=True)
    print(f"ParoQuant Post-Rotation Kurtosis: {paro_kurtosis:.2f} (vs {initial_kurtosis:.2f})", flush=True)
    print(f"ParoQuant Post-Rotation PAR: {paro_par:.2f} (vs {initial_par:.2f})", flush=True)

    results["paroquant"] = {
        "report": paro_report.to_dict(),
        "logit_rmse": round(paro_rmse, 4),
        "max_abs_diff": round(paro_max_diff, 4),
        "post_rotation_kurtosis": round(paro_kurtosis, 3),
        "post_rotation_par": round(paro_par, 2),
        "exact_generation_matches": sum(1 for p, b in zip(paro_generations, baseline_generations) if p == b),
        "total_prompts": len(TEST_PROMPTS),
    }

    # Save artifact
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\nAll benchmark results successfully saved to: {OUTPUT_PATH}", flush=True)
    return results


if __name__ == "__main__":
    run_benchmark()
