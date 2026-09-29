"""Long-context English->Chinese spec-decode benchmark with full provenance.

Why this exists: every decode benchmark in this repo so far ran at a 1715-token
prompt with ``max_cache_len=4096``, and the one attempt to reach 4096 tokens
tiled a single 7976-character document. Neither says anything about 8k/16k
behaviour, and several numbers in the project roadmap were asserted rather than
measured. This script is the measurement base that closes that gap.

What it measures, per (document, route):

- ``ttft_ms``            device-synchronised ``session.prefill`` on a warmed
                         session; excludes tokenization and graph capture
- ``e2e_ms``             the full generation (prefill + decode), capture excluded
- ``generated_tokens``   includes the token prefill emits
- ``decode_tokens_per_second``  ``(generated_tokens - 1) / (decode_ms/1000)``
- ``steady_tokens_per_second``  ``32 / time(decode_batch(32))``, for continuity
                         with the recorded 347.5 tok/s baseline
- ``peak_vram_bytes`` / ``reserved_vram_bytes``
- spec-only: ``drafted``/``accepted``/``accept_rate``/``tau``/``round_ms``

It also records two things the roadmap got wrong, so they can be settled with
numbers instead of prose:

- ``round_profile``: the verify round cost as a function of cache position,
  measured from ONE captured graph (the graph is length-agnostic, so this is a
  measured curve rather than four re-captures).
- ``bandwidth``: weight and KV bytes per round from live tensors, divided by a
  peak-bandwidth figure measured in the same process. The roadmap's "87% of the
  physical wall" used 504 GB/s, which is the 192-bit RTX 4070 Ti figure; this
  board is 256-bit GDDR6X.

Microbenchmarks (``round_profile``, ``bandwidth``) are recorded for
*explanation only* and must never be reported as an end-to-end speedup.

Routes
------
``w4a8_kv8_graph``  the target baseline: true-INT8 activations + INT8 KV
``w4a8_kv0_graph``  true-INT8 activations + bf16 KV
``w4a8_spec_k5``    legacy lightweight DSpark speculative decode, 8-row verify

The ``--drafter official`` route uses the released MiniCPM5 DSpark checkpoint
and captures target layers ``[1, 10, 20, 30, 39]``. It is the correctness and
acceptance reference for the target-context + Markov architecture, but its
current PyTorch eager draft body is not a throughput route yet. Use
``--drafter causal`` for the XDL-trained causal checkpoint and its graphified
draft body. Use ``--drafter legacy`` only for comparison with the earlier one-hidden-state
experiment, or ``--drafter none`` for baseline-only measurements.

The verifier now supports both ``kv_quant="none"`` and token-wise
``kv_quant="int8"`` when true INT8 activations are enabled. Each speculative
route is therefore compared against the baseline with the same KV policy.

Results go to ``artifacts/xqt/inference/minicpm5-2b/longctx_benchmark.json``.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

import examples.xqt_models.minicpm5_2b_graph_decode as gd
from xqt.model.minicpm5 import (
    load_minicpm5,
    materialize_minicpm5_weight_only_runtime,
    minicpm5_quantization_policy,
    quantize_minicpm5,
    quantize_minicpm5_lm_head_w4,
)
from xqt.contracts.weight_only import AWQGPTQWeightOnlyLinear
from xqt.model.minicpm5_chat import render_translation_input_ids
from xqt.model.dspark_draft import DSparkDraftModel
from xqt.runtime import CudaGraphDecodeSession, DSparkDrafter, SpecDecodeSession
from xqt.runtime.dspark_session import (
    DSparkSpecDecodeSession,
    GraphDSparkSpecDecodeSession,
)

XQT_ROOT = Path(__file__).resolve().parents[2]
WORKSPACE_ROOT = XQT_ROOT.parent
XDL_ROOT = WORKSPACE_ROOT / "xdl"
MODEL_PATH = WORKSPACE_ROOT / "downloads" / "MiniCPM5-2B-bf16"
EVIDENCE_DIR = WORKSPACE_ROOT / "data" / "long_context_eval"
DSPARK_CKPT = WORKSPACE_ROOT / "artifacts" / "dspark_minicpm5_2b" / "dspark_drafter.pt"
OFFICIAL_DSPARK_CKPT = WORKSPACE_ROOT / "downloads" / "MiniCPM5-2B-DSpark"
CAUSAL_DSPARK_CKPT = (
    WORKSPACE_ROOT / "artifacts" / "dspark_restart" / "w4_causal5" / "epoch_05"
)
ARTIFACT_DIR = WORKSPACE_ROOT / "artifacts" / "xqt" / "inference" / "minicpm5-2b"
OUTPUT = ARTIFACT_DIR / "longctx_benchmark.json"

DEVICE = torch.device("cuda")
MAX_CACHE_LEN = 16384
# The manifest corpus was built so that ``prompt + 512 generated + 8 verify rows``
# lands exactly on each round context length (en_16k: 15864 + 512 + 8 = 16384).
# Raising this past 512 makes en_16k exceed max_cache_len and the loader refuses.
MAX_NEW_TOKENS = 512
EOS_TOKEN_IDS = (1, 130073)
SPLIT_K = 5
OFFICIAL_DSPARK_LAYERS = (1, 10, 20, 30, 39)
# Document names must match data/long_context_eval/manifest.json exactly; the
# builder records prompt targets so that prompt + 512 generated + 8 verify rows
# lands on the round context length. The bench measures the full manifest set.
DOCUMENTS = ("en_2k", "en_4k", "en_8k", "en_16k", "book_2k")
ROUND_CONTEXTS = (2048, 4096, 8192, 16384)
ROUND_REPEATS = 20
STEADY_BATCH = 32

NOTES = [
    "ttft_ms is device-synchronised prefill wall time on a warmed session; it "
    "excludes tokenization and CUDA-graph capture.",
    "e2e_ms is the whole generation including its own prefill, capture excluded.",
    "decode_tokens_per_second excludes the prefill-emitted token; "
    "steady_tokens_per_second is a 32-step replay with no sampling or readback "
    "and exists only for continuity with the recorded 347.5 tok/s figure.",
    "round_profile and bandwidth blocks are microbenchmarks kept for "
    "explanation; they are not end-to-end speedups.",
    "The INT8-KV speculative route is enabled only with true INT8 activations, "
    "the combination validated for greedy parity; packed INT4/HyQuant verifier "
    "routes remain out of scope.",
    "Prompts are rendered by xqt.model.minicpm5_chat, which fixes a double-BOS "
    "bug in the pre-2026-09-17 scripts (the ChatML template already emits BOS "
    "and the tokenizer added a second one). The legacy prompt is 1715 tokens "
    "for the short document; the canonical one is 1714.",
    "minicpm5_2b_prefill_ab.py reaches 4096 tokens by tiling one document and "
    "is not long-context evidence; the documents here use distinct sources and "
    "the builder asserts it.",
    "The official DSpark route is currently an eager correctness/acceptance "
    "reference: its draft context attention is not CUDA-graphed and must not be "
    "reported as a TPS improvement until a graphified draft benchmark exists.",
    "The causal DSpark route is an experimental graph adapter. Its adapter check "
    "must pass, but target-stream agreement is reported independently; a causal "
    "run with agreement below 1.0 is a negative result, not a speedup claim.",
]


def _free_cuda() -> None:
    gc.collect()
    torch.cuda.empty_cache()


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _git_commit(repo: Path) -> str | None:
    try:
        out = subprocess.run(
            ["git", "-C", str(repo), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        return out.stdout.strip() or None
    except Exception:
        return None


def _triton_version() -> str | None:
    try:
        import triton

        return str(triton.__version__)
    except Exception:
        return None


def _command_line() -> str:
    """Reproduce the documented invocation.

    ``examples`` is an implicit namespace package, so the script must be run as
    a module from the repo root for ``examples.*`` imports to resolve. Recording
    the runnable form matters: a command that cannot be replayed is not evidence.
    """

    relative = Path(__file__).resolve().relative_to(XQT_ROOT).with_suffix("")
    module = ".".join(relative.parts)
    parts = [sys.executable, "-m", module] + sys.argv[1:]
    return " ".join(parts)


def _load_document(name: str) -> tuple[str, dict[str, Any]]:
    manifest = json.loads((EVIDENCE_DIR / "manifest.json").read_text("utf-8"))
    entries = {entry["name"]: entry for entry in manifest["documents"]}
    if name not in entries:
        raise SystemExit(f"{name} not in {EVIDENCE_DIR / 'manifest.json'}")
    entry = entries[name]
    text = (WORKSPACE_ROOT / entry["path"]).read_text("utf-8")
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    if digest != entry["sha256"]:
        raise SystemExit(
            f"{name}: sha256 mismatch (file {digest} vs manifest {entry['sha256']})"
        )
    if len(set(entry["source_ids"])) != len(entry["source_ids"]):
        raise SystemExit(f"{name}: duplicate source ids -- tiled document rejected")
    reference = ""
    if entry.get("reference_path"):
        reference = (WORKSPACE_ROOT / entry["reference_path"]).read_text("utf-8")
    return text, {**entry, "reference": reference}


def _build_model() -> tuple[Any, Any, Any]:
    """Build the W4A16 native runtime exactly as the recorded baseline did.

    The quantization calibration is copied verbatim from
    ``minicpm5_2b_spec_decode_bench.py`` so the weights are bit-identical to the
    ones behind the recorded 347.5 tok/s figure; any difference here would put
    the two artifacts on different models.
    """

    import examples.xqt_models.minicpm5_2b_translation_eval as ev

    tokenizer = AutoTokenizer.from_pretrained(str(MODEL_PATH), local_files_only=True)
    base = load_minicpm5(
        str(MODEL_PATH), dtype=torch.bfloat16, device="cpu", local_files_only=True
    )
    calibration = [
        {key: value.cpu() for key, value in ev._inputs(tokenizer, text).items()}
        for text in ev.CALIBRATION_PROMPTS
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
    quantized = materialize_minicpm5_weight_only_runtime(
        packed.model.to(DEVICE), engine="cuda"
    ).eval()
    del packed
    _free_cuda()
    head = quantize_minicpm5_lm_head_w4(quantized)
    return tokenizer, quantized, head


def _load_cached_model(cache_path: Path) -> tuple[Any, Any, Any]:
    """Hydrate a previously serialized W4 model without recalibration.

    The cache is an explicit benchmark input, never an implicit fallback.  It
    stores canonical AWQ storage and the quantized lm head on CPU; rebuilding
    the model shell keeps non-persistent rotary buffers and runtime wrappers
    out of the serialized format.
    """

    if not cache_path.is_file():
        raise SystemExit(f"model cache does not exist: {cache_path}")
    saved = torch.load(cache_path, map_location="cpu", weights_only=False, mmap=True)
    if not isinstance(saved, dict) or not isinstance(saved.get("model"), dict):
        raise SystemExit(f"invalid MiniCPM5 model cache: {cache_path}")
    config = AutoConfig.from_pretrained(MODEL_PATH, local_files_only=True)
    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(config, dtype=torch.bfloat16)
    # Rotary frequency buffers are non-persistent and absent from state_dict.
    model.model.rotary_emb = type(model.model.rotary_emb)(
        config=config, device=torch.device("cpu")
    )
    state = saved["model"]
    mapped = {
        key: value
        for key, value in state.items()
        if ".decode." not in key and ".storage." not in key
    }
    for key, qweight in state.items():
        if not key.endswith(".storage.quantized_weight"):
            continue
        name = key.removesuffix(".storage.quantized_weight")
        scale = state[name + ".storage.weight_scale"]
        bias = state.get(name + ".storage.bias")
        storage = AWQGPTQWeightOnlyLinear(
            qweight,
            scale,
            bias=bias,
            input_features=qweight.shape[1] * 2,
            output_features=qweight.shape[0],
            group_size=64,
            padded_input_features=qweight.shape[1] * 2,
            bits=4,
            method="awq",
        )
        parent, _, attribute = name.rpartition(".")
        setattr(model.get_submodule(parent), attribute, storage)
        mapped[name + ".quantized_weight"] = qweight
        mapped[name + ".weight_scale"] = scale
        if bias is not None:
            mapped[name + ".bias"] = bias
    model.load_state_dict(mapped, assign=True, strict=True)
    runtime = materialize_minicpm5_weight_only_runtime(model.cuda(), engine="cuda").eval()
    head = saved.get("head")
    if head is None:
        raise SystemExit(f"model cache has no quantized lm head: {cache_path}")
    head = head.cuda().eval()
    tokenizer = AutoTokenizer.from_pretrained(str(MODEL_PATH), local_files_only=True)
    return tokenizer, runtime, head


def _weight_bytes(model: torch.nn.Module) -> tuple[int, dict[str, int]]:
    total = 0
    parts: dict[str, int] = {}
    for name, module in model.named_modules():
        for attr in ("qweight", "weight_scale", "weight_zero_point", "qzeros", "scales"):
            tensor = getattr(module, attr, None)
            if isinstance(tensor, torch.Tensor):
                total += tensor.numel() * tensor.element_size()
                parts[attr] = parts.get(attr, 0) + tensor.numel() * tensor.element_size()
    return total, parts


def _measure_peak_bandwidth() -> float:
    """Measure device bandwidth in this process, so the denominator is not assumed."""

    size = 256 * 1024 * 1024
    src = torch.empty(size // 4, dtype=torch.float32, device=DEVICE)
    dst = torch.empty_like(src)
    for _ in range(3):
        dst.copy_(src)
    torch.cuda.synchronize()
    repeats = 20
    started = time.perf_counter()
    for _ in range(repeats):
        dst.copy_(src)
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - started
    # copy_ reads and writes, so the moved byte count is twice the buffer size.
    return (2 * src.numel() * src.element_size() * repeats) / elapsed / 1e9


def _timed_prefill(session: CudaGraphDecodeSession, input_ids: torch.Tensor) -> list[float]:
    times: list[float] = []
    for _ in range(3):
        torch.cuda.synchronize()
        started = time.perf_counter()
        session.prefill(input_ids)
        torch.cuda.synchronize()
        times.append((time.perf_counter() - started) * 1000.0)
    return times


def _run_baseline(
    session: CudaGraphDecodeSession,
    input_ids: torch.Tensor,
    *,
    max_new_tokens: int,
) -> dict[str, Any]:
    session.capture()
    session.generate(input_ids, max_new_tokens=max_new_tokens, eos_token_ids=EOS_TOKEN_IDS)

    ttft_ms = statistics.median(_timed_prefill(session, input_ids))

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats(DEVICE)
    started = time.perf_counter()
    first = session.prefill(input_ids)
    tokens: list[int] = [first]
    hit_eos = first in EOS_TOKEN_IDS
    while len(tokens) < max_new_tokens and not hit_eos:
        take = min(session._readback_chunk, max_new_tokens - len(tokens))
        for token in session.decode_batch(take).tolist():
            tokens.append(token)
            if token in EOS_TOKEN_IDS:
                hit_eos = True
                break
    torch.cuda.synchronize()
    e2e_ms = (time.perf_counter() - started) * 1000.0
    decode_seconds = max(e2e_ms - ttft_ms, 1e-9) / 1000.0

    steady_started = time.perf_counter()
    session.decode_batch(STEADY_BATCH)
    torch.cuda.synchronize()
    steady_ms = (time.perf_counter() - steady_started) * 1000.0

    return {
        "token_ids": tokens,
        "hit_eos": hit_eos,
        "ttft_ms": ttft_ms,
        "e2e_ms": e2e_ms,
        "generated_tokens": len(tokens),
        "decode_tokens_per_second": (len(tokens) - 1) / decode_seconds,
        "steady_tokens_per_second": STEADY_BATCH / (steady_ms / 1000.0),
        "steady_batch_ms": steady_ms,
        "peak_vram_bytes": torch.cuda.max_memory_allocated(DEVICE),
        "reserved_vram_bytes": torch.cuda.max_memory_reserved(DEVICE),
    }


def _run_spec(
    session: CudaGraphDecodeSession,
    input_ids: torch.Tensor,
    drafter: Any,
    *,
    k: int,
    max_new_tokens: int,
    official: bool = False,
    graphified: bool = False,
) -> dict[str, Any]:
    spec = (
        GraphDSparkSpecDecodeSession(session, drafter, draft_tokens=k)
        if graphified
        else DSparkSpecDecodeSession(session, drafter, draft_tokens=k)
        if official
        else SpecDecodeSession(session, draft_tokens=k, drafter=drafter)
    )
    spec.generate(input_ids, max_new_tokens=max_new_tokens, eos_token_ids=EOS_TOKEN_IDS)

    ttft_ms = statistics.median(_timed_prefill(session, input_ids))

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats(DEVICE)
    started = time.perf_counter()
    tokens, stats = spec.generate(
        input_ids, max_new_tokens=max_new_tokens, eos_token_ids=EOS_TOKEN_IDS
    )
    torch.cuda.synchronize()
    e2e_ms = (time.perf_counter() - started) * 1000.0
    decode_seconds = max(e2e_ms - ttft_ms, 1e-9) / 1000.0

    steps = max(int(stats["verify_steps"]), 1)
    verified_accepted = int(stats["accepted_draft_tokens"])
    accepted = int(stats.get("emitted_accepted_draft_tokens", verified_accepted))
    drafted = int(stats["drafted_tokens"])
    return {
        "token_ids": tokens,
        "hit_eos": EOS_TOKEN_IDS[-1] in tokens,
        "ttft_ms": ttft_ms,
        "e2e_ms": e2e_ms,
        "generated_tokens": len(tokens),
        "decode_tokens_per_second": (len(tokens) - 1) / decode_seconds,
        "round_ms": (e2e_ms - ttft_ms) / steps,
        "spec": {
            "k": k,
            "rows": spec._rows,
            "verify_steps": steps,
            "drafted_tokens": drafted,
            "accepted_draft_tokens": verified_accepted,
            "emitted_accepted_draft_tokens": accepted,
            "verified_accept_rate": verified_accepted / drafted if drafted else 0.0,
            "accept_rate": accepted / drafted if drafted else 0.0,
            "tau": 1.0 + accepted / steps,
            "mean_accepted_per_step": accepted / steps,
            "mean_verified_accepted_per_step": verified_accepted / steps,
        },
        "draft_adapter_checks": stats.get("draft_adapter_checks", []),
        "peak_vram_bytes": torch.cuda.max_memory_allocated(DEVICE),
        "reserved_vram_bytes": torch.cuda.max_memory_reserved(DEVICE),
    }


def _round_profile(
    spec: SpecDecodeSession, contexts: tuple[int, ...]
) -> dict[str, Any]:
    """Verify-round cost vs cache position, from the single captured graph.

    Microbenchmark for explanation only: it replays the verify graph at a given
    cache position with no sampling and no readback, which is exactly how the
    roadmap's round-time claims should be read.
    """

    graph = spec._graphs[0]
    rows = spec._rows
    out: dict[str, Any] = {}
    for ctx in contexts:
        base = ctx - rows
        if base < 0:
            continue
        spec._pos.fill_(base)
        spec._valid_lens.copy_(spec._lens_offsets)
        spec._valid_lens.add_(base)
        torch.cuda.synchronize()
        for _ in range(3):
            graph.replay()
        torch.cuda.synchronize()
        started = time.perf_counter()
        for _ in range(ROUND_REPEATS):
            graph.replay()
        torch.cuda.synchronize()
        replay_ms = (time.perf_counter() - started) / ROUND_REPEATS * 1000.0

        started = time.perf_counter()
        for _ in range(ROUND_REPEATS):
            graph.replay()
            spec._logits_out.argmax(-1).tolist()
        torch.cuda.synchronize()
        replay_readback_ms = (time.perf_counter() - started) / ROUND_REPEATS * 1000.0

        out[str(ctx)] = {
            "replay_ms": replay_ms,
            "replay_plus_readback_ms": replay_readback_ms,
            "kv_bytes": 2 * spec._layers * spec._kv_heads * ctx * spec._head_dim * 2,
        }
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--documents", default=",".join(DOCUMENTS))
    parser.add_argument("--max-new-tokens", type=int, default=MAX_NEW_TOKENS)
    parser.add_argument("--max-cache-len", type=int, default=MAX_CACHE_LEN)
    parser.add_argument(
        "--spec-k",
        type=int,
        default=SPLIT_K,
        help=f"number of draft tokens to verify (default: {SPLIT_K})",
    )
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument(
        "--model-cache",
        type=Path,
        default=None,
        help="hydrate a serialized W4 model and skip AWQ calibration",
    )
    parser.add_argument(
        "--drafter",
        choices=("official", "causal", "legacy", "none"),
        default="legacy",
        help="speculative drafter implementation; official is the released "
        "checkpoint, causal is the graphified XDL-trained checkpoint",
    )
    parser.add_argument(
        "--causal-checkpoint",
        type=Path,
        default=CAUSAL_DSPARK_CKPT,
        help="causal DSpark checkpoint directory used by --drafter causal",
    )
    parser.add_argument(
        "--causal-draft-mode",
        choices=("graph", "eager"),
        default="graph",
        help="causal draft execution mode; eager is a correctness control",
    )
    parser.add_argument(
        "--causal-activation",
        choices=("w4a8", "w4a16"),
        default="w4a8",
        help="activation path for --drafter causal; w4a16 isolates draft parity",
    )
    parser.add_argument(
        "--skip-spec",
        action="store_true",
        help="deprecated alias for --drafter none",
    )
    parser.add_argument(
        "--skip-round-profile",
        action="store_true",
        help="skip the T_round(ctx) microbenchmark",
    )
    args = parser.parse_args()
    if not 1 <= args.spec_k <= 7:
        raise SystemExit("--spec-k must be in [1, 7]")

    documents = [name for name in args.documents.split(",") if name]
    for name in documents:
        if name not in DOCUMENTS:
            raise SystemExit(f"unknown document {name!r}; known: {list(DOCUMENTS)}")
    if args.max_cache_len < args.max_new_tokens + 64:
        raise SystemExit("max_cache_len must leave room for the generation")

    cache_path = args.model_cache.resolve() if args.model_cache is not None else None
    provenance = {
        "schema": "xqt.bench.v2",
        "command": _command_line(),
        "cwd": str(Path.cwd()),
        "script": str(Path(__file__).resolve().relative_to(XQT_ROOT)),
        "script_sha256": _sha256_file(Path(__file__).resolve()),
        "xqt_commit": _git_commit(XQT_ROOT),
        "xdl_commit": _git_commit(XDL_ROOT),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "triton": _triton_version(),
        "gpu": torch.cuda.get_device_name(0),
        "device_count": torch.cuda.device_count(),
        "model_cache": str(cache_path) if cache_path is not None else None,
        "model_cache_sha256": _sha256_file(cache_path) if cache_path is not None else None,
        "drafter": "none" if args.skip_spec else args.drafter,
    }

    if cache_path is None:
        print(f"[longctx] building model from {MODEL_PATH} ...", flush=True)
        tokenizer, runtime, head = _build_model()
    else:
        print(f"[longctx] hydrating model cache {cache_path} ...", flush=True)
        tokenizer, runtime, head = _load_cached_model(cache_path)
    _free_cuda()

    cfg = runtime.config
    hidden = int(cfg.hidden_size)
    layers = int(cfg.num_hidden_layers)
    q_heads = int(cfg.num_attention_heads)
    kv_heads = int(cfg.num_key_value_heads)
    head_dim = int(getattr(cfg, "head_dim", hidden // q_heads))
    kv_bytes_per_token = 2 * layers * kv_heads * head_dim * 2
    weight_bytes, weight_parts = _weight_bytes(runtime)
    head_bytes, _ = _weight_bytes(head)
    bandwidth_peak = _measure_peak_bandwidth()
    print(
        f"[longctx] weights={weight_bytes / 1e9:.3f} GB "
        f"lm_head={head_bytes / 1e9:.3f} GB "
        f"measured_peak_bw={bandwidth_peak:.0f} GB/s",
        flush=True,
    )

    result: dict[str, Any] = {
        "provenance": provenance,
        "config": {
            "documents": documents,
            "max_cache_len": args.max_cache_len,
            "max_new_tokens": args.max_new_tokens,
            "spec_k": args.spec_k,
            "eos_token_ids": list(EOS_TOKEN_IDS),
            "steady_batch": STEADY_BATCH,
            "round_contexts": list(ROUND_CONTEXTS),
        },
        "model": {
            "weight_bytes": weight_bytes,
            "weight_bytes_by_tensor": weight_parts,
            "lm_head_bytes": head_bytes,
            "num_layers": layers,
            "num_q_heads": q_heads,
            "num_kv_heads": kv_heads,
            "head_dim": head_dim,
            "hidden_size": hidden,
        },
        "bandwidth": {
            "measured_peak_bytes_per_second": bandwidth_peak * 1e9,
            "kv_bytes_per_token": kv_bytes_per_token,
        },
        "documents": {},
        "runs": {},
        "round_profile": {},
        "notes": list(NOTES),
    }
    baselines: dict[str, list[int]] = {}

    drafter = None
    official_drafter = False
    causal_drafter = False
    drafter_name = "none" if args.skip_spec else args.drafter
    if drafter_name == "official":
        if not OFFICIAL_DSPARK_CKPT.is_dir():
            raise SystemExit(f"official DSpark checkpoint not found: {OFFICIAL_DSPARK_CKPT}")
        print(f"[longctx] loading official drafter {OFFICIAL_DSPARK_CKPT}", flush=True)
        drafter = DSparkDraftModel.from_pretrained(
            OFFICIAL_DSPARK_CKPT, device=DEVICE, dtype=torch.bfloat16
        )
        official_drafter = True
    elif drafter_name == "causal":
        causal_path = args.causal_checkpoint.resolve()
        if not causal_path.is_dir():
            raise SystemExit(f"causal DSpark checkpoint not found: {causal_path}")
        print(f"[longctx] loading causal DSpark {causal_path}", flush=True)
        drafter = DSparkDraftModel.from_pretrained(
            causal_path, device=DEVICE, dtype=torch.bfloat16, allow_causal=True
        )
        if not bool(getattr(drafter.config, "causal_draft", False)):
            raise SystemExit(f"checkpoint is not marked causal_draft: {causal_path}")
        causal_drafter = True
        provenance["drafter_checkpoint"] = str(causal_path)
        model_file = causal_path / "model.safetensors"
        provenance["drafter_checkpoint_sha256"] = (
            _sha256_file(model_file) if model_file.is_file() else None
        )
    elif drafter_name == "legacy":
        if DSPARK_CKPT.exists():
            print(f"[longctx] loading legacy drafter {DSPARK_CKPT}", flush=True)
            drafter = DSparkDrafter.from_checkpoint(
                DSPARK_CKPT, device=DEVICE, dtype=torch.bfloat16, conf_threshold=0.05
            )
        else:
            raise SystemExit(f"legacy drafter checkpoint not found: {DSPARK_CKPT}")

    input_ids_by_doc: dict[str, torch.Tensor] = {}
    for name in documents:
        document, entry = _load_document(name)
        ids = render_translation_input_ids(tokenizer, document)
        needed = len(ids) + args.max_new_tokens + 8
        if needed > args.max_cache_len:
            raise SystemExit(
                f"{name}: prompt {len(ids)} + {args.max_new_tokens} + rows 8 exceeds "
                f"max_cache_len {args.max_cache_len}"
            )
        input_ids_by_doc[name] = torch.tensor(
            ids, dtype=torch.long, device=DEVICE
        ).unsqueeze(0)
        result["documents"][name] = {
            key: entry[key]
            for key in (
                "sha256",
                "chars",
                "prompt_tokens",
                "source_kind",
                "source_count",
                "distinct_sources",
                "truncated_chars",
                "has_chinese_reference",
            )
        }
        result["documents"][name]["rendered_prompt_tokens"] = len(ids)
        print(f"[longctx] {name}: {len(ids)} prompt tokens", flush=True)

    for name in documents:
        input_ids = input_ids_by_doc[name]
        if causal_drafter and args.causal_activation == "w4a16":
            route_specs = (("w4a16_kv0_graph", "none", False),)
        else:
            route_specs = (
                ("w4a8_kv8_graph", "int8", True),
                ("w4a8_kv0_graph", "none", True),
            )
        for route, kv_quant, use_int8_activations in route_specs:
            print(f"[longctx] {name} :: {route} ...", flush=True)
            session = CudaGraphDecodeSession(
                runtime,
                max_cache_len=args.max_cache_len,
                lm_head=head,
                int8_activations=use_int8_activations,
                kv_quant=kv_quant,
                attention_splits=16,
                capture_layer_ids=(
                    OFFICIAL_DSPARK_LAYERS
                    if (official_drafter or causal_drafter)
                    else None
                ),
            )
            out = _run_baseline(
                session, input_ids, max_new_tokens=args.max_new_tokens
            )
            result["runs"][f"{name}::{route}"] = _finalize(out, baselines, name)
            if drafter is not None:
                drafter_label = (
                    "official"
                    if official_drafter
                    else "causal"
                    if causal_drafter
                    else "legacy"
                )
                spec_route = (
                    f"{route.replace('_graph', '')}_{drafter_label}_spec_k"
                    f"{args.spec_k}"
                )
                print(f"[longctx] {name} :: {spec_route} ...", flush=True)
                spec_out = _run_spec(
                    session,
                    input_ids,
                    drafter,
                    k=(
                        args.spec_k
                        if not (official_drafter or causal_drafter)
                        else min(args.spec_k, drafter.config.block_size)
                    ),
                    max_new_tokens=args.max_new_tokens,
                    official=official_drafter or causal_drafter,
                    graphified=causal_drafter and args.causal_draft_mode == "graph",
                )
                result["runs"][f"{name}::{spec_route}"] = _finalize(
                    spec_out, baselines, name
                )
                print(
                    f"[longctx]   spec_ttft={spec_out['ttft_ms']:.1f}ms "
                    f"e2e={spec_out['e2e_ms']:.0f}ms "
                    f"decode={spec_out['decode_tokens_per_second']:.1f} tok/s "
                    f"tau={spec_out['spec']['tau']:.3f} "
                    f"acc={spec_out['spec']['accept_rate']:.2%} "
                    f"round={spec_out['round_ms']:.3f}ms",
                    flush=True,
                )
            del session
            _free_cuda()
            print(
                f"[longctx]   ttft={out['ttft_ms']:.1f}ms e2e={out['e2e_ms']:.0f}ms "
                f"decode={out['decode_tokens_per_second']:.1f} tok/s "
                f"steady={out['steady_tokens_per_second']:.1f} tok/s "
                f"peak={out['peak_vram_bytes'] / 1e9:.2f}GB",
                flush=True,
            )

    if not args.skip_round_profile and drafter is not None:
        print("[longctx] round profile ...", flush=True)
        profile_doc = documents[0]
        session = CudaGraphDecodeSession(
            runtime,
            max_cache_len=args.max_cache_len,
            lm_head=head,
            int8_activations=True,
            kv_quant="none",
            attention_splits=16,
            capture_layer_ids=(
                OFFICIAL_DSPARK_LAYERS
                if (official_drafter or causal_drafter)
                else None
            ),
        )
        if causal_drafter and args.causal_draft_mode == "graph":
            probe = GraphDSparkSpecDecodeSession(
                session, drafter, draft_tokens=args.spec_k
            )
        elif official_drafter or causal_drafter:
            probe = DSparkSpecDecodeSession(
                session, drafter, draft_tokens=args.spec_k
            )
        else:
            probe = SpecDecodeSession(session, draft_tokens=args.spec_k, drafter=drafter)
        probe.generate(
            input_ids_by_doc[profile_doc],
            max_new_tokens=args.max_new_tokens,
            eos_token_ids=EOS_TOKEN_IDS,
        )
        result["round_profile"] = {
            "document": profile_doc,
            "rows": probe._rows,
            "repeats": ROUND_REPEATS,
            "contexts": _round_profile(probe, ROUND_CONTEXTS),
            "weight_bytes_per_round": weight_bytes + head_bytes,
        }
        for ctx, entry in result["round_profile"]["contexts"].items():
            total = weight_bytes + head_bytes + entry["kv_bytes"]
            entry["total_bytes"] = total
            entry["implied_gigabytes_per_second"] = (
                total / (entry["replay_ms"] / 1000.0) / 1e9
            )
    _free_cuda()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"[longctx] wrote {args.output}", flush=True)


def _finalize(
    out: dict[str, Any], baselines: dict[str, list[int]], name: str
) -> dict[str, Any]:
    """Attach token-level agreement against the first route run for this document."""

    record = {key: value for key, value in out.items() if key != "token_ids"}
    tokens = out["token_ids"]
    reference = baselines.get(name)
    if reference is None:
        baselines[name] = tokens
    else:
        record.update(gd._token_agreement(reference, tokens))
    record["output_sha256"] = hashlib.sha256(
        ",".join(str(token) for token in tokens).encode("ascii")
    ).hexdigest()
    return record


if __name__ == "__main__":
    main()
