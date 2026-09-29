---
name: torch-profiler-layer-track
description: Attribute model latency and memory to individual layers with torch.profiler in XQT. Use when asked which layers dominate runtime, how to track per-layer timing/memory during a model forward, where to target quant/prune/operator optimization, or how to produce layer-level profiling evidence for reports and manifests.
---

# torch.profiler layer tracking

## Purpose

This skill covers module-level (layer) time and memory attribution with `torch.profiler`. It is the layer-level counterpart of `$gpu-profiling` (kernel-level bottleneck attribution) and follows the same evidence discipline: never write "layer X is slow" or "quantize layer X" into docs, reports, or manifests without a re-runnable profiler artifact.

Relationship to other skills:

- `$gpu-profiling` — why a single kernel is slow (ncu, kernel counters).
- `$xqt-operator-runtime-integration` — kernel fast but operator/report slow (wrapper, CUDA Graph capture).
- `torch-profiler-layer-track` — which layers/modules dominate end-to-end latency and memory.
- `xqt/analysis` — which layers are numerically fragile (error/sensitivity), not timing.

## Quick start

1. Wrap the exact workload (same shapes, same tensors as the benchmark gate) in `torch.profiler.profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], profile_memory=True, record_shapes=True, with_modules=True)`.
2. Name every layer you care about with `torch.profiler.record_function("layer:<name>")` (or use `with_modules=True` module scopes) so `key_averages()` rows are attributable to modules.
3. Sort by `self_device_time_total` to find hot layers; always use `self_*` fields so nested parent/child scopes are not double counted.
4. Persist a text table + JSON summary into the run's artifact directory (e.g. `artifacts/xqt/...`) with the metadata block below.
5. Combine timing (this skill) with numerical layer analysis (`xqt/analysis`) before proposing quant/prune/operator targets.

## Layer naming

### 1. Explicit record_function ranges (preferred for blocks)

Wrap the layer/block call with a stable name:

```python
with torch.profiler.record_function("layer:model.layers.0.self_attn"):
    hidden = self_attn(hidden, ...)
```

Use the same names as `model.named_modules()` so timing rows can be joined with `xqt/analysis` output and avoid lists. Stable names are the join key between timing artifacts, layer-analysis payloads, and manifests.

### 2. Module hook wrapping (no model edits)

Attach a forward hook that enters `record_function` per module, mirroring `xqt/kernels/nn/fixtures/hooks.py::capture_module_outputs` (numerical capture) but for timing. This auto-names every submodule, but the hook + profiler overhead distorts tiny layers, so prefer explicit ranges for the layers you actually care about.

### 3. with_modules=True

`torch.profiler.profile(..., with_modules=True)` (available in this workspace's torch) attaches module hierarchy to events; requires `record_shapes=True`. Use it for coarse module scopes, but prefer explicit `record_function` names for blocks whose code paths branch (e.g. decode vs prefill).

## Workflow

### Steady measurement first

Follow the same-run discipline from `examples/xqt_models/minicpm5_2b_w4a8_profile.py::_profile_step`:

1. Warm up (`decode_batch(WARMUP_STEPS)` / N forward passes) and `torch.cuda.synchronize()`.
2. Profile only the steady-state workload with a profiler schedule (`warmup`/`active`/`repeat`) — `xqt/kernels/wrappers/bench/profiler.py::profile_callable` is the validated schedule shape.
3. Aggregate by name, normalize to per-step/per-call cost (`cuda_us_per_step = device_time_total / steps`).
4. Sort descending; report total + top rows.

### Attribution rules

- Use `self_device_time_total` for layer attribution (excludes children, avoids double counting when scopes nest).
- Watch for hidden device syncs: `isfinite()`, `.item()`, `.cpu()`, `nonzero()` appear as `Memcpy DtoH` and serialize the stream. Attribute that time to the adapter, not the layer, before blaming a kernel.
- CUDA graph sessions: profile the replayed steady-state path, not capture. Capture phase shows capture-time kernels and merged graph nodes; only a replay trace matches real runtime.
- Do not run `ncu` and `torch.profiler` in the same phase; they contend for CUPTI.
- Profiler overhead is additive and skews tiny layers; only compare layers within the same run, and prefer median-of-repeats over single readings.

### Operator-level summary (XQT helper)

For a stable, dict-serializable operator/kernel summary, reuse:

```python
from xqt.kernels.wrappers.bench.profiler import profile_callable

report = profile_callable(
    fn, warmup=1, active=1, repeat=1, device="cuda", top_k=50
)
report.to_dict()  # ProfilerReport -> JSON-friendly
```

`ProfilerReport` carries per-record CPU/CUDA self and total times, counts, and memory usage — the shape that maps cleanly to artifact manifests.

## Combining timing with layer analysis

Timing alone says what is hot; `xqt/analysis` says what breaks. Use both before touching compression:

- Hot + numerically robust → quantize / prune / operator-optimize candidate.
- Hot + sensitive (high layer error, `keep_fp32` recommendation) → keep precision, optimize the kernel instead.
- Cold + sensitive → avoid quantization; low optimization value.

Feed timing rows into `build_layer_analysis_payload` / `layer_error_rows` from `xqt.analysis` to get a single ranked view. The join key is the layer name.

## Reporting shape

When answering with layer-track evidence, use this structure:

1. target: model id, device, dtype, input shape, batch, warmup/repeat, profiler version
2. method: record_function names or with_modules, schedule, aggregation key
3. top layers: ranked self-CUDA-time table (per-step us, % of total, count)
4. attribution caveats: hidden syncs, graph replay, merged kernels, overhead
5. artifact: path to text + JSON in the artifact dir, referenced from the report/manifest
6. follow-up: which layers to inspect with `$gpu-profiling` (kernel-level) or `xqt/analysis` (numerics)

Persist profiler metadata (backend, device, target artifact, input shape, warmup, repeat, precision, batch size, profiler name, key parameters, environment versions) alongside the artifact per the repo profiling conventions.

## Reference files

- `xqt/kernels/wrappers/bench/profiler.py` — `profile_callable`, `ProfilerReport`, `ProfiledOperatorRecord`.
- `xqt/analysis/layer_analysis.py` — `build_layer_analysis_payload`, `layer_error_rows`, `layer_sensitivity_rows`.
- `xqt/kernels/nn/fixtures/hooks.py` — `capture_module_outputs` / `ModuleOutputCapture` (numerical per-layer capture).
- `examples/xqt_models/minicpm5_2b_w4a8_profile.py` — same-run A/B baseline + `_profile_step` kernel-budget pattern.
- `examples/xqt_models/minicpm5_2b_attn_ab.py`, `examples/xqt_models/minicpm5_2b_spec_verify_profile.py` — attention / speculative-verify profiling examples.
- Decode chain: `xqt/runtime/graph_decode.py`, `xqt/kernels/ops/_impl/triton/decode_kernels.py`, `xqt/runtime/modules/awq_w4a16_linear.py`, `xqt/model/minicpm5.py` — when layer-track shows decode hot, attribute per module and per kernel before changing anything.