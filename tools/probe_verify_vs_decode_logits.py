"""verify 路径 row 0 与单步 decode 的 logits 对照 (bf16 target, 绕开 w4a8 段错误).

同一位置、同一 token:
  (A) CudaGraphDecodeSession._decode_body   —— 单步贪心路径
  (B) SpecDecodeSession._verify_body 行 0   —— spec 的验证路径
若 max|Δlogits| 是 1e-3 量级的归约顺序差, 那 spec 输出流分叉只是并列点上的翻转;
若是大值, 说明验证路径算的是另一个东西 —— 那它同时解释了:
  - 官方记录的最小复现里 2/32 的流一致率,
  - 运行时接受数 0.35 而离线同语义探针是 0.87/2.12 (草稿被错误的 argmax 判为不中),
  - 微调增益完全传不到 e2e.
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch
from transformers import AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parents[1]  # <repo>/xqt
WORKSPACE_ROOT = Path(__file__).resolve().parents[2]

sys.path.insert(0, str(REPO_ROOT))

import examples.xqt_models.minicpm5_2b_translation_eval as ev  # noqa: E402
from xqt.model.dspark_draft import DSparkDraftModel  # noqa: E402
from xqt.model.minicpm5 import load_minicpm5  # noqa: E402
from xqt.model.minicpm5_chat import render_translation_input_ids  # noqa: E402
from xqt.runtime import CudaGraphDecodeSession  # noqa: E402
from xqt.runtime.dspark_session import DSparkSpecDecodeSession  # noqa: E402

TARGET = str(WORKSPACE_ROOT / "downloads" / "MiniCPM5-2B-bf16")
DRAFTER = str(
    WORKSPACE_ROOT / "artifacts" / "translation_drafter" / "dspark" / "epochs" / "epoch_09"
)
LAYERS = (1, 10, 20, 30, 39)
MAX_CACHE = 4096
STEPS = 16


def main() -> None:
    tokenizer = AutoTokenizer.from_pretrained(TARGET, local_files_only=True)
    model = load_minicpm5(TARGET, dtype=torch.bfloat16, device="cuda",
                          local_files_only=True).eval()
    ids = render_translation_input_ids(tokenizer, ev._translation_prompt_document())
    input_ids = torch.tensor(ids, dtype=torch.long, device="cuda").unsqueeze(0)
    P = len(ids)
    print(f"prompt = {P} tokens", flush=True)

    session = CudaGraphDecodeSession(
        model, max_cache_len=MAX_CACHE, lm_head=model.lm_head,
        int8_activations=False, kv_quant="none", capture_layer_ids=LAYERS,
    )
    first = session.prefill(input_ids)
    drafter = DSparkDraftModel.from_pretrained(DRAFTER, device="cuda", dtype=torch.bfloat16)
    spec = DSparkSpecDecodeSession(session, drafter)
    assert spec._rows == 8, spec._rows  # block_size=7 -> 1 anchor + 7 drafts

    captured: dict[str, torch.Tensor] = {}
    orig_logits = session._logits

    def spy(hidden: torch.Tensor) -> torch.Tensor:
        out = orig_logits(hidden)
        captured["a"] = out.detach().clone()
        captured["a_hidden"] = hidden.detach().clone()
        return out

    session._logits = spy  # type: ignore[method-assign]

    token = int(first)
    print(f"\n{'step':>4} {'A:argmax':>9} {'B:argmax':>9} {'max|Δlogit|':>12} "
          f"{'max|Δhidden|':>13} {'Δ/|logit|':>11} {'A margin':>9} {'B margin':>9}")
    flips = 0
    for step in range(STEPS):
        pos = P + step
        session.token.fill_(token)
        session._fill_step_state(pos + 1)
        with torch.inference_mode():
            session._decode_body()
        la = captured["a"].reshape(-1).float()
        ha = captured["a_hidden"].reshape(-1).float()


        # verify: 只让 row 0 有效 (其余行填同一个 token, 其 logits 不参与判断)
        spec._window_cpu[:, 0] = token  # 行 0 = 确认 token, 其余为块内草稿
        spec._window.copy_(spec._window_cpu)
        spec._pos.fill_(pos)
        spec._valid_lens.copy_(spec._lens_offsets)
        spec._valid_lens.add_(pos)
        with torch.inference_mode():
            spec._verify_body()
        lb = spec._logits_out[0].reshape(-1).float()
        hb = spec._final_hidden[0].reshape(-1).float()
        if step == 0:
            print(f"    [debug] decode logits {tuple(captured['a'].shape)}, "
                  f"hidden {tuple(captured['a_hidden'].shape)}, "
                  f"verify logits {tuple(spec._logits_out.shape)}, "
                  f"verify hidden {tuple(spec._final_hidden.shape)}, "
                  f"lb {tuple(lb.shape)}, hb {tuple(hb.shape)}")

        d_logit = float((la - lb).abs().max().item())
        d_hidden = float((ha - hb).abs().max().item())
        scale = float(la.abs().max().item())
        ta, tb = torch.topk(la, 2), torch.topk(lb, 2)
        aa, ab = int(la.argmax()), int(lb.argmax())
        flips += int(aa != ab)
        print(
            f"{step:>4} {aa:>9} {ab:>9} {d_logit:>12.4e} {d_hidden:>13.4e} "
            f"{d_logit/scale:>11.2e} {float(ta.values[0]-ta.values[1]):>9.4f} "
            f"{float(tb.values[0]-tb.values[1]):>9.4f}"
        )
        token = aa

    print(f"\nargmax 不一致步数: {flips}/{STEPS}")
    session._logits = orig_logits  # type: ignore[method-assign]


if __name__ == "__main__":
    main()
