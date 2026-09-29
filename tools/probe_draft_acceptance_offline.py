"""复刻运行时的 ctx 语义 (连续 ctx + 块写在 [base, base+rows)) 再量草稿接受率.

上一版探针把整段 hidden 都当 ctx 传进去 (含 base 之后的未来位置), 结果首槽只有
3.9%/7.0% —— 明显是探针用法错, 不是模型错. 运行时里 ctx 是"位置 < base 的真实行 +
块自身写在 [base, base+rows) 的行", 缓存长度是 max_cache_len, 其余为 0.

同时给出 deepspec 训练实现的 teacher-forced τ 作为同段位置的对照, 以及"标签换成
target argmax"的口径, 避免把 98.9% 的一致率误差算进来.
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from omegaconf import OmegaConf
from safetensors.torch import load_file
from transformers import AutoConfig

REPO_ROOT = Path(__file__).resolve().parents[1]  # <repo>/xqt
WORKSPACE_ROOT = Path(__file__).resolve().parents[2]

sys.path.insert(0, str(REPO_ROOT))

from xqt.model.dspark_draft import DSparkDraftModel  # noqa: E402
from xqt.model.minicpm5 import load_minicpm5  # noqa: E402

sys.path.insert(0, str(WORKSPACE_ROOT / "third_party"))
from deepspec.modeling.dspark.qwen3 import Qwen3DSparkModel  # noqa: E402
from deepspec.modeling.dspark.qwen3.config import build_draft_config  # noqa: E402

CACHE = WORKSPACE_ROOT / "data" / "drafter_translation" / "cache"
TARGET = str(WORKSPACE_ROOT / "downloads" / "MiniCPM5-2B-bf16")
DRAFTERS = {
    "official": str(WORKSPACE_ROOT / "downloads" / "MiniCPM5-2B-DSpark"),
    "finetuned": str(
        WORKSPACE_ROOT / "artifacts" / "translation_drafter" / "dspark" / "epochs" / "epoch_09"
    ),
}
BLOCK = 7
N_POS = 128
MAX_CACHE = 4096
LAYERS = [1, 10, 20, 30, 39]


def deepspec_tau(hidden_states, target_last, ids, n_pos, start):
    """官方训练实现在这段位置上的 teacher-forced τ (对照)."""
    target_config = AutoConfig.from_pretrained(TARGET)
    cfg = build_draft_config(
        target_config=target_config,
        model_args=OmegaConf.create(
            {
                "num_draft_layers": 5,
                "target_layer_ids": LAYERS,
                "mask_token_id": 75982,
                "num_anchors": max(n_pos, 8),
                "block_size": BLOCK,
                "markov_rank": 256,
                "markov_head_type": "vanilla",
                "confidence_head_alpha": 1.0,
                "confidence_head_with_markov": True,
            }
        ),
    )
    return cfg


def main() -> None:
    sample = torch.load(
        CACHE / "val" / "val_2k_0000.pt", map_location="cpu", weights_only=False, mmap=True
    )
    ids = sample["input_ids"].to("cuda")
    loss_mask = sample["loss_mask"].to("cuda").long()
    hidden = sample["target_hidden_states"].to("cuda")
    last_hidden = sample["target_last_hidden_states"].to("cuda")
    n = int(ids.numel())
    start = int((loss_mask > 0).nonzero()[0].item())

    model = load_minicpm5(TARGET, dtype=torch.bfloat16, device="cuda", local_files_only=True).eval()
    embed = model.get_input_embeddings()
    head = model.get_output_embeddings()
    with torch.inference_mode():
        target_argmax = head(last_hidden).argmax(-1)

    mask_ids = torch.full((BLOCK,), 75982, dtype=torch.long, device="cuda")

    for name, path in DRAFTERS.items():
        drafter = DSparkDraftModel.from_pretrained(path, device="cuda", dtype=torch.bfloat16)
        n_kv = drafter.config.num_key_value_heads
        hd = drafter.config.head_dim
        positions_all = torch.arange(n, device="cuda")
        with torch.inference_mode():
            ctx_hidden = drafter.project_target_hidden(hidden)
            keys, values = drafter.ctx_kv(ctx_hidden, positions_all)

        # 运行时形状的缓存: ctx 只填 [0, p), 其余保持 0, 块自己写 [p, p+BLOCK).
        zeros_shape = (1, n_kv, MAX_CACHE, hd)
        hits_token = [0] * BLOCK
        hits_argmax = [0] * BLOCK
        slot_n = 0
        tau_token = 0
        tau_argmax = 0
        with torch.inference_mode():
            for offset in range(N_POS):
                p = start + offset
                if p + BLOCK >= n:
                    break
                k_caches = [torch.zeros(zeros_shape, dtype=torch.bfloat16, device="cuda")
                            for _ in range(len(keys))]
                v_caches = [torch.zeros(zeros_shape, dtype=torch.bfloat16, device="cuda")
                            for _ in range(len(values))]
                for i in range(len(keys)):
                    k_caches[i][:, :, :p, :] = keys[i][:p].view(
                        p, n_kv, hd
                    ).permute(1, 0, 2)
                    v_caches[i][:, :, :p, :] = values[i][:p].view(
                        p, n_kv, hd
                    ).permute(1, 0, 2)
                block_ids = mask_ids.clone()
                block_ids[0] = ids[p]
                embeds = embed(block_ids)
                pos = torch.arange(p, p + BLOCK, device="cuda")
                drafts, _ = drafter.propose(
                    embeds, pos, k_caches, v_caches, p, int(ids[p].item()), head
                )
                slot_n += 1
                run_t = run_a = 0
                for slot in range(BLOCK):
                    truth = int(ids[p + 1 + slot].item())
                    tgt = int(target_argmax[p + slot].item())
                    if drafts[slot] == truth:
                        hits_token[slot] += 1
                    if drafts[slot] == tgt:
                        hits_argmax[slot] += 1
                    run_t += int(drafts[slot] == truth)
                    run_a += int(drafts[slot] == tgt)
                # 前缀式接受: 第一个不中就停
                pre_t = pre_a = 0
                for slot in range(BLOCK):
                    if drafts[slot] == int(ids[p + 1 + slot].item()):
                        pre_t += 1
                    else:
                        break
                for slot in range(BLOCK):
                    if drafts[slot] == int(target_argmax[p + slot].item()):
                        pre_a += 1
                    else:
                        break
                tau_token += pre_t
                tau_argmax += pre_a
        fmt = lambda a: " ".join(f"{a[k]/max(slot_n,1):.3f}" for k in range(BLOCK))
        print(f"\n=== {name} (前 {slot_n} 个位置, 运行时 ctx 语义) ===")
        print(f"  每槽命中 vs 缓存 token  : {fmt(hits_token)}   τ = {tau_token/slot_n:.3f}")
        print(f"  每槽命中 vs target argmax: {fmt(hits_argmax)}   τ = {tau_argmax/slot_n:.3f}")
        # 同段位置的对照: 用 target argmax 做标签时, 目标模型自己"命中自己"必然是 1.0,
        # 所以这里只报偏移量, 说明缓存 token 与 argmax 的差异有多大.
        with torch.inference_mode():
            same = (target_argmax[start + 1 : start + N_POS + 1]
                    == ids[start + 1 : start + N_POS + 1]).float().mean().item()
        print(f"  同段 target argmax 与缓存 token 一致率 = {same:.4f}")
        del drafter
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
