# RFC 0008 — MoE Expert-Cache Policy Contracts

- Status: **planner wired into model load; enforceable plans are ledger-reserved, advisory plans reserve zero bytes; GGUF min/max expert sizes, cap telemetry and restore telemetry implemented; no real backend declares expert-cache control**
- Date: 2026-12-08
- Depends on: RFC 0003 (placement), RFC 0006 (telemetry), RFC 0007 (artifact identity)

## 1. Boundary

`newton-moe` plans and learns. The backend executes the cache.

- Newton owns policy, budgets, per-artifact history and telemetry.
- The backend owns expert tensors, cache residency, eviction mechanics,
  prefetch implementation and CPU/GPU expert execution.
- Newton never allocates VRAM for an expert cache and never touches an expert
  tensor.

## 2. Plan contract

`plan_expert_cache` takes the logical model, its verified artifact, MoE metadata,
scheduler-approved VRAM, history, budget policy and the current time. It returns
a declarative `ExpertCachePlan`:

```rust
pub struct ExpertCachePlan {
    pub mode: ExpertCacheMode,       // Disabled | GlobalHot | GlobalAndLocal | PredictivePrefetch
    pub budget: ExpertCacheBudget,   // requested VRAM/RAM and experts per layer
    pub cold_strategy: ColdExpertStrategy,
    pub eviction: ExpertEvictionPolicy,
    pub prefetch: PrefetchPolicy,
    pub budget_cap: ExpertCacheBudgetCap,
    pub enforcement: ExpertCacheEnforcement, // none | advisory | ledger_reserved
    pub reasons: Vec<String>,
}
```

`budget_cap` names the limit that stopped the budget growth: `policy_percent`,
`total_expert_bytes`, `scheduler_headroom`, `no_history`, `disabled`,
`backend_unsupported` or `unknown_expert_size`. It is telemetry. It does not
prove that the backend applied the cache.

The MoE plan is a typed request. It is ledger-reserved only when the backend
declares enforceable expert-cache accounting. Otherwise it is advisory and
capped at zero ledger bytes. A backend validates the plan and may return a
capability error. Newton records the plan that was requested, not a promise that
it was applied.

### Budget policy

```rust
pub struct ExpertCacheBudgetPolicy {
    pub default_percent: f32, // 15, overridable
    pub min_percent: f32,     // 5
    pub max_percent: f32,     // 40
    pub autotune_adjustable: bool,
}
```

The percentage applies to **scheduler-approved available VRAM**, not total
installed VRAM. At load time this is the headroom that remains after the model
reservation. For example, 16 GB installed, 6 GB held by the model reservation
and 90% of free VRAM in the budget give about 3 GB of headroom; 15% of that is
about 460 MB. Autotune may recommend a value inside the bounds, but the
scheduler can always reduce the approved bytes. These numbers are illustrative.

### Ledger contract

| Backend flags | Plan | Ledger |
|---|---|---|
| `moe_expert_cache = false` | `Disabled`, cap `backend_unsupported` | 0 bytes |
| `moe_expert_cache = true`, accounting false | active, `advisory` | 0 bytes |
| both true | active, `ledger_reserved` after admission | `expert_cache_bytes` |

An enforceable plan is added to the same load reservation through
`ResourceScheduler::reserve_expert_cache`. The check and the update happen under
the ledger lock. If the bytes no longer fit, the plan becomes `Disabled` with
`scheduler_headroom` and is not sent. An advisory plan gives the backend a cap
that it must not exceed, but another request may use the free headroom. The
advisory mode is explicit in the plan and in telemetry.

### Planner rules in v1

- No MoE routing, or `top_k >= expert_count`, disables the cache.
- No history for the artifact leaves the policy to the backend.
- Decayed history with no recent hot expert disables the cache.
- No approved VRAM selects the CPU cold path.
- The cache request uses the policy percentage of approved headroom, capped by
  the total expert bytes. The total uses the largest per-layer expert size.
- An unknown expert type or an incomplete expert layer produces
  `UnknownExpertSize`. The plan is disabled and the numeric budget is zero.
- `GlobalHot` uses the whole budget for a frequency-based global set.
- `GlobalAndLocal` splits the budget and requests locality-aware eviction.
- `PredictivePrefetch` is not returned in v1. Prefetch stays disabled until a
  backend declares a prediction hook. Prediction must not change model outputs.

## 3. Load path

`POST /v1/newton/load` plans the cache after it admits the model reservation:

1. Read the MoE counts from metadata first: `{arch}.expert_count` and
   `{arch}.expert_used_count`. Use the tensor table only for sizes.
2. Read the `ffn_gate_exps`, `ffn_up_exps` and `ffn_down_exps` tensors and
   compute the smallest and largest bytes for one expert in one layer.
3. Admit the base model, then ask the scheduler for the free headroom.
4. Plan with the routed-expert history for the exact artifact hash.
5. If the backend declares `moe_expert_cache_accounting`, add the plan budget
   to the same reservation. On failure, disable the plan.
6. Send the plan in `newton.moe_plan` inside `ModelLoadConfig.extra` only if
   both conditions hold: the backend declares `moe_expert_cache`, and the plan
   mode is not `Disabled`. A disabled plan is local telemetry and is never
   sent. Its `enforcement` field says `ledger_reserved` or `advisory`.
7. Record the plan, its cap, enforcement and ledger bytes. The record does not
   claim that the backend applied it.
8. Link run-level `plan_outcomes` to `moe_plan_id` and `moe_cap_reason`, so
   autotune can separate a bad MoE cap from a bad GPU-layer plan.

A backend that does not declare `moe_expert_cache` gets a local disabled plan
with `backend_unsupported`. Newton does not put `newton.moe_plan` in the load
config for that backend. Mainline llama.cpp does not declare the capability.
A disabled plan for a capable backend is also never sent.

GGUF expert size comes from the `ffn_gate_exps`, `ffn_up_exps` and
`ffn_down_exps` weight tensors. Sizes can differ by layer; Newton stores the
minimum and maximum and budgets with the maximum. An unknown tensor type or a
layer without all three tensors leaves the size unknown and disables the plan.
Unknown expert size produces `UnknownExpertSize` and disables numeric
budgeting; it is never treated as zero. Dense layers and shared experts are not
counted. A 3.7 MiB real Mixtral fixture (`tinymoe2m.F16.gguf`, 4 experts,
2 active, 3 layers) is in `newton-models/tests/fixtures` and parsed by a test.

`POST /v1/newton/moe/routes` supplies history for an artifact:

```json
{"model_id":1,"layer":0,"experts":[1,7]}
```

`layer` is the zero-based index among MoE layers. Add `variant_id` to key the
history to a variant artifact instead of the native one. Layer and expert
indices are checked against the model metadata. History is in memory for Phase
1. It drops entries older than 24 hours when a new route arrives and keeps at
most 100,000 entries per artifact. It resets on restart. No real backend reports
routes yet.

## 3.1 Restore

A failed swap restores by artifact ID and expected hash, not by path. Newton
verifies the bytes before scheduler admission. If verification fails, it records
`restore_failed` with `old_artifact_id`, `expected_sha256`, `actual_sha256` when
known, `ledger_state` and a reason. It leaves the ledger empty and does not load
unverified bytes. The failed load response adds `restore_failed: true`, the
reason and the event route to its error details. `GET
/v1/newton/restore-events` lists these events.

The time-of-check/time-of-use window remains. A backend that can hash must return
`artifact_sha256`; Newton rejects a mismatch. A backend that cannot hash leaves a
small window between Newton's hash and the backend's open. This must be closed
before untrusted local file paths are allowed.

## 4. Telemetry contract

```rust
pub struct MoeTelemetry {
    pub cache_hits: u64,
    pub cache_misses: u64,
    pub upload_bytes: u64,
    pub prefetch_requests: u64,
    pub prefetch_hits: u64,
    pub cpu_expert_executions: u64,
    pub gpu_expert_executions: u64,
    pub evictions: u64,
}
```

The counters are typed. Autotune must not parse strings. `hit_rate` is derived
from hits and misses; zero samples return `0.0`, not a guessed value.

`BudgetObservation` adds the cache percentage and per-metric `Metric<T>` values:
tokens per second, hit rate, upload bytes, CPU expert time, latency, peak VRAM
and OOM events. Each metric records `Measured`, `Estimated`, `BackendReported`
or `Synthetic`. Only measured and backend-reported values may train production
policy. Synthetic trials require `allow_synthetic = true` in tests.

Autotune also considers throughput, transfer volume, CPU overhead, VRAM
pressure, latency and OOM count. It does not optimise hit rate alone; a 99% hit
rate that starves the KV cache is not a good result. See RFC 0006.

## 5. History

`ExpertHistory` is keyed by `(artifact_sha256, layer, expert)`. A different
quantization or variant starts with its own history. The store is
process-local, uses exponential decay with a one-hour half-life by default,
applies a 24-hour TTL on write and caps entries per artifact.

Aggressive decay is required. A coding workload must not pin its hot experts
after the user switches to document analysis.

## 6. Guardrails

- `PredictedNextUse` eviction is not a v1 promise. It requires future-request
  information that most backends do not expose.
- Prefetch can be backend-managed without exposing prediction hooks to Newton.
- `newton-moe` stays backend-agnostic. It depends on `newton-core`, not on an
  inference engine.
- The backend reports cache metrics after execution. Newton does not infer hit
  rate from throughput.
- Research numbers are evidence, not guarantees for this hardware.

## 7. Acceptance criteria

| Criterion | State |
|---|---|
| Frozen plan and telemetry types | Done |
| Pure planner with no VRAM allocation | Done |
| Per-artifact, decayed mock history | Done |
| Disabled plan when history is absent or stale | Done; local telemetry only, never sent |
| Budget policy: configurable (15% default), 5–40% bounds, approved VRAM only | Done in tests |
| CPU cold path when approved VRAM is absent | Done in tests |
| GGUF expert metadata and tensor sizes | Done |
| Planner runs at load with headroom and history | Done |
| Cap-hit telemetry | Done (`moe_plans`, `GET /v1/newton/moe/plans`) |
| Enforceable plan added to the load reservation | Done |
| Advisory plan reserves zero ledger bytes | Done in tests |
| Per-layer expert sizes (min/max, no average) | Done |
| Real MoE GGUF fixture | Done (3.7 MiB Mixtral) |
| Plan outcomes link to `moe_plan_id` and cap reason | Done; peaks are null when no measured source exists |
| Run and load error kinds | `out_of_memory`, `cancelled`, `artifact_mismatch` and `restore_failed` written with a lifecycle stage; failed restore also has its own event |
| Failed restore emits `restore_failed` with ledger state | Done |
| Backend receives the plan only when it declares support and the plan is active | Done; disabled plans are local; no real backend declares it |
| Backend applies the plan and returns typed `MoeTelemetry` | Not wired on a real backend; mock only |
| Synthetic autotune scenarios and hysteresis | Done in `newton-autotune` |
| End-to-end mock loop | Done; see RFC 0009 |
| Autotune uses real runs | Not started |

## 8. Non-goals

- No custom expert kernel, sentinel slot or tensor copy in Newton.
- No claim that a cache is active until the backend reports it.
- No automatic model switch when a plan is rejected.
- No cross-session persistent expert history yet.
