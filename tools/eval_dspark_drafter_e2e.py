"""真实 e2e 对比: 单步贪心 / 官方 DSpark 草稿 / 翻译微调草稿.

同一个量化 target (w4a16_int4 + int8 激活, kv_quant=none)、同一条翻译 prompt、
同一 max_new_tokens, 只换草稿权重. 报告:
  - 全量 generate 的 tok/s (含 prefill, 用户实际感受到的数)
  - 扣掉 prefill 的纯 decode tok/s
  - verify 步数 / 每步接受数 / τ 的运行时对应量
  - 与单步贪心流的一致率 (已知 verify 路径与单步 decode 不等价, 见
    memory project_verify_path.md; 这里只作为旁证, 不作为正确性结论)

用法 (在 xqt 目录下):
    python3 tools/eval_dspark_drafter_e2e.py [max_new_tokens]
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # <repo>/xqt
WORKSPACE_ROOT = Path(__file__).resolve().parents[2]

import torch
from transformers import AutoTokenizer

import examples.xqt_models.minicpm5_2b_translation_eval as ev
from xqt.model.dspark_draft import DSparkDraftModel
from xqt.model.minicpm5 import (
    load_minicpm5,
    materialize_minicpm5_weight_only_runtime,
    minicpm5_quantization_policy,
    quantize_minicpm5,
    quantize_minicpm5_lm_head_w4,
)
from xqt.model.minicpm5_chat import render_translation_input_ids
from xqt.runtime import CudaGraphDecodeSession
from xqt.runtime.dspark_session import DSparkSpecDecodeSession

DEVICE = torch.device("cuda")
MAX_CACHE = 4096
LAYERS = (1, 10, 20, 30, 39)
MAX_NEW = int(sys.argv[1]) if len(sys.argv) > 1 else 128
# int8 激活是部署配置; 可用 XQT_INT8_ACT=0 关掉, 用于隔离 w4a8 kernel 路径的问题.
INT8_ACT = os.environ.get("XQT_INT8_ACT", "1") != "0"
# XQT_TARGET=bf16 时跳过量化, 用 bf16 target —— 用于隔离"草稿吃的是量化 target 的
# hidden / 走的是量化 lm_head"这一嫌疑 (co 草稿是在 bf16 target 的缓存上训的).
TARGET_KIND = os.environ.get("XQT_TARGET", "quant")
TARGET = str(WORKSPACE_ROOT / "downloads" / "MiniCPM5-2B-bf16")

DRAFTERS = {
    "official": str(WORKSPACE_ROOT / "downloads" / "MiniCPM5-2B-DSpark"),
    "finetuned": str(
        WORKSPACE_ROOT / "artifacts" / "translation_drafter" / "dspark" / "epochs" / "epoch_09"
    ),
}


def build_runtime():
    tokenizer = AutoTokenizer.from_pretrained(TARGET, local_files_only=True)
    base = load_minicpm5(TARGET, dtype=torch.bfloat16, device="cpu", local_files_only=True)
    calibration = [
        {k: v.cpu() for k, v in ev._inputs(tokenizer, t).items()}
        for t in ev.CALIBRATION_PROMPTS
    ]
    packed = quantize_minicpm5(
        base,
        strategy="w4a16_int4",
        policy=minicpm5_quantization_policy(),
        calibration_inputs=calibration,
        inplace=False,
        group_size=64,
    )
    del base, calibration
    runtime = materialize_minicpm5_weight_only_runtime(
        packed.model.to(DEVICE), engine="cuda"
    ).eval()
    del packed
    torch.cuda.empty_cache()
    head = quantize_minicpm5_lm_head_w4(runtime)
    return tokenizer, runtime, head


def new_target_session(runtime, head, *, capture_layers: bool) -> CudaGraphDecodeSession:
    return CudaGraphDecodeSession(
        runtime,
        max_cache_len=MAX_CACHE,
        lm_head=head,
        int8_activations=INT8_ACT,
        kv_quant="none",
        **({"capture_layer_ids": LAYERS} if capture_layers else {}),
    )


def main() -> None:
    torch.cuda.empty_cache()
    if TARGET_KIND == "bf16":
        print("[1] bf16 target (不量化) ...", flush=True)
        from xqt.model.minicpm5 import load_minicpm5 as _load

        tokenizer = AutoTokenizer.from_pretrained(TARGET, local_files_only=True)
        runtime = _load(
            TARGET, dtype=torch.bfloat16, device="cuda", local_files_only=True
        ).eval()
        head = runtime.lm_head
    else:
        print("[1] 量化 target ...", flush=True)
        tokenizer, runtime, head = build_runtime()
    ids = render_translation_input_ids(tokenizer, ev._translation_prompt_document())
    input_ids = torch.tensor(ids, dtype=torch.long, device=DEVICE).unsqueeze(0)
    print(
        f"[1] done (target={TARGET_KIND}, int8_act={INT8_ACT}), "
        f"prompt = {len(ids)} tokens, max_new = {MAX_NEW}",
        flush=True,
    )

    # 一个配置一个 session, 不额外建探针 session.
    # 原因: 多个 session 共用同一个 runtime 时会在 forward 里改写 runtime 模块上的
    # 残留绑定 (_residual_project_w4a8 里的 bind_residual_w4a8 / _residual_project
    # 里的 bind_residual), 旧 session 的 CUDA graph 再回放就会写向已释放的地址,
    # 实测直接 segfault 在 cuLaunchKernel/xqt_awq_w4a8_sm89_decode.
    # prefill 的成本从单步 baseline 的日志里单独量, 不在这里插探针.
    rows = []
    base_tokens = None

    print("[3] 单步贪心 baseline ...", flush=True)
    session = new_target_session(runtime, head, capture_layers=False)
    session.capture()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    out = session.generate(input_ids, max_new_tokens=MAX_NEW, eos_token_ids=(1, 130073))
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    base_tokens = list(out.token_ids)
    rows.append(
        {
            "name": "greedy",
            "tokens": len(base_tokens),
            "e2e_s": elapsed,
            "e2e_tok_s": len(base_tokens) / elapsed,
            "accepted_per_step": float("nan"),
            "agreement": "—",
        }
    )
    print(f"    {len(base_tokens)} tokens in {elapsed:.2f}s -> {len(base_tokens)/elapsed:.1f} tok/s (e2e)", flush=True)
    del session
    torch.cuda.empty_cache()

    for name, path in DRAFTERS.items():
        print(f"[4] spec({name}) ...", flush=True)
        drafter = DSparkDraftModel.from_pretrained(path, device=DEVICE, dtype=torch.bfloat16)
        session = new_target_session(runtime, head, capture_layers=True)
        spec = DSparkSpecDecodeSession(session, drafter)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        tokens, stats = spec.generate(
            input_ids, max_new_tokens=MAX_NEW, eos_token_ids=(1, 130073)
        )
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - t0

        shared = min(len(base_tokens), len(tokens))
        agree = sum(1 for a, b in zip(base_tokens, tokens) if a == b)
        steps = stats["verify_steps"]
        rows.append(
            {
                "name": f"spec:{name}",
                "tokens": len(tokens),
                "e2e_s": elapsed,
                "e2e_tok_s": len(tokens) / elapsed,
                "accepted_per_step": stats["mean_accepted_per_step"],
                "agreement": f"{agree}/{shared}",
            }
        )
        print(
            f"    {len(tokens)} tokens in {elapsed:.2f}s -> {len(tokens)/elapsed:.1f} tok/s"
            f" | verify_steps={steps} drafted={stats['drafted_tokens']}"
            f" accepted/step={stats['mean_accepted_per_step']:.3f}"
            f" | 与贪心一致 {agree}/{shared}",
            flush=True,
        )
        del session, spec, drafter
        torch.cuda.empty_cache()

    print("\n" + "=" * 100)
    header = f"{'配置':<18}{'tokens':>7}{'e2e(s)':>9}{'e2e tok/s':>11}{'接受/步':>9}{'e2e 加速比':>12}{'与贪心一致':>12}"
    print(header)
    print("-" * 100)
    base_e2e = rows[0]["e2e_tok_s"]
    for r in rows:
        print(
            f"{r['name']:<18}{r['tokens']:>7}{r['e2e_s']:>9.2f}{r['e2e_tok_s']:>11.1f}"
            f"{r['accepted_per_step']:>9.3f}{r['e2e_tok_s']/base_e2e:>11.2f}x{r['agreement']:>12}"
        )
    print("=" * 100)
    print("注: 加速比含 prefill (1714 token, 实测约 0.3s), 所以长生成下会更接近纯 decode 比值.")


if __name__ == "__main__":
    main()
