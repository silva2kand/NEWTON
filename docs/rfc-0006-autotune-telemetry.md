# RFC 0006 — Autotune telemetry schema and benchmark protocol

- Status: Schema, metric contracts and synthetic tuning validation implemented; real measurements not wired
- Date: 2026-12-08
- Owners: Observability, Resource Scheduler

## 1. Summary

A scheduler without measurements is guessing. Newton records every chat run and
uses the data later to improve plans. In Phase 1 the data is recorded and shown;
it does not change placement automatically.

## 2. Recorded fields

Every chat completion writes one row to `inference_runs`:

| Field | Meaning |
|---|---|
| `model_id`, `profile_id` | Identity of the work |
| `backend` | Engine that ran it |
| `load_time_ms` | Model load time, when measured |
| `time_to_first_token_ms` | Request start to first token |
| `generation_ms` | First token to terminal event |
| `prompt_tokens`, `completion_tokens` | Token counts from the backend |
| `tokens_per_second` | Completion tokens / generation seconds |
| `finish_reason` | `stop`, `length`, `cancelled` or `error` |
| `predicted_vram_bytes`, `predicted_ram_bytes` | Scheduler claim at load |
| `plan_json` | Full `PlacementPlan` |
| `created_at` | Unix time |

`GET /v1/newton/runs` returns the last 100 rows. The old `benchmarks` table
stays for explicit offline benchmarks.

The schema is intentionally append-only. A later version can add peak utilization
and offload volume without changing existing rows.

## 3. What is not measured yet

- Peak VRAM and RAM during generation. The plan's claim is a prediction, not a
  measurement.
- GPU utilization and memory transfer overhead.
- Load time in the chat path.
- Prompt processing speed separately from generation speed.
- OOM events are recorded only as a failed run; there is no dedicated field.

These gaps are visible. The UI must label predicted bytes as predicted.

## 4. Measurement source and ledger drift

Every important measurement states where it came from:

```rust
pub struct Metric<T> {
    pub value: T,
    pub source: MetricSource,
    pub timestamp: u64,
}

pub enum MetricSource {
    Measured,
    Estimated,
    BackendReported,
    Synthetic,
}
```

`Measured` and `BackendReported` may train policy. `Estimated` and `Synthetic`
may not. Synthetic values must never enter production learning silently.

`RuntimeResourceDelta` compares the scheduler plan with the observed peak for a
model artifact, backend, hardware identity and workload:

```rust
pub struct RuntimeResourceDelta {
    pub model_id: ModelId,
    pub artifact_id: ArtifactId,
    pub backend: String,
    pub hardware_id: String,
    pub workload: String,
    pub planned_vram_bytes: u64,
    pub actual_peak_vram_bytes: Metric<u64>,
    pub planned_ram_bytes: u64,
    pub actual_peak_ram_bytes: Metric<u64>,
}
```

The deltas are signed. A backend that consistently underestimates a model can
raise future admission estimates. The type is frozen; no backend fills it yet.

## 5. Synthetic autotune validation

`newton-autotune` is statistics-driven, not AI-driven. It groups trials by
budget percentage and compares a fixed score:

- throughput and hit rate add to the score;
- upload bytes, CPU expert time, peak VRAM, latency and OOM events subtract;
- a minimum sample count is required;
- hysteresis prevents a change on a small improvement;
- a flat or noisy curve keeps the prior budget.

The tests cover concentrated traffic, distributed traffic, temporal locality,
a workload change, noisy measurements, a flat curve and one OOM event. The
target is a useful operating point, not the largest permitted cache. The
end-to-end mock loop, reason codes and evidence contract are in RFC 0009.

## 6. Benchmark protocol (next)

An explicit benchmark run must be reproducible:

1. Load a model with a fixed plan.
2. Warm up with the same prompt twice.
3. Run a fixed prompt set at fixed context sizes.
4. Record prompt tokens/s, generation tokens/s, time to first token, peak VRAM,
   peak RAM, load time and cancellation behavior.
5. Store the backend version, model hash and plan JSON with every result.
6. Repeat enough times to report a median; keep the raw rows.

Benchmarks must never run in the chat hot path. They are a separate operation
with a visible progress state.

## 7. Feedback loop (later)

Aggregate runs by machine, model, backend, quant, plan and context. Then:

- prefer a plan that achieved a higher median tokens/s without OOM;
- cap offload at a value that caused an OOM;
- warn when a new plan differs from the best measured plan;
- never apply a new plan silently. The user must see the change and be able to
  override it.

A minimum sample count is required before a result can influence a plan. One
lucky run is not evidence.

## 8. Privacy

All telemetry stays in the local SQLite database. It stores no prompt or
completion text by default, only counts, timings and the plan. Export is an
explicit user action.

## 9. Acceptance criteria

- [x] Run schema exists.
- [x] Chat records a row for JSON and SSE responses.
- [x] Run rows are readable through the API.
- [ ] Load time and peak memory are measured.
- [ ] Benchmark command with warmup and fixed prompts.
- [x] Metric source contract and runtime delta contract.
- [x] Synthetic autotune scenarios and hysteresis.
- [ ] Aggregation and plan feedback with a minimum sample count.
