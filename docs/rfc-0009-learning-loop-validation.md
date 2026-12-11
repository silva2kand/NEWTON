# RFC 0009 — End-to-End Learning Loop Validation

- Status: **implemented against the mock backend; real backend not wired**
- Date: 2026-12-08
- Depends on: RFC 0006 (telemetry), RFC 0007 (artifact identity), RFC 0008 (MoE policy)

## 1. Decision

Autotune is proven end to end with one mock backend, one observation builder and
one decision engine. The mock is scriptable. Tests use fixed data and a fixed
seed. No test depends on a real model or wall-clock timing.

The learning loop is:

```
PLAN -> ADMIT -> EXECUTE -> BUILD OBSERVATION -> DECIDE -> IMPROVE PLAN
```

## 2. Mock backend contract

`MockBackend` keeps the `InferenceBackend` contract for chat. It also exposes
`execute_moe`, which accepts an approved `ExpertCachePlan`.

`MockBackendConfig`:

```rust
pub struct MockBackendConfig {
    pub profile: MockPerformanceProfile,
    pub inject_noise: bool,
    pub noise_seed: u64,
    pub oom_on_observation: Option<u64>,
    pub telemetry_confidence: f32,
}
```

Profiles:

| Profile | Behaviour |
|---|---|
| `DiminishingReturns` | 4 GB -> 18 t/s, 6 GB -> 21 t/s, 8 GB -> 21.3 t/s |
| `LinearThenFlat` | Linear gain up to a ceiling |
| `Flat` | Cache size does not change throughput |
| `Degrading` | A larger cache is slower |

The mock:

- rejects a plan outside the 5%–40% policy or above approved VRAM;
- emits `MoeTelemetry` with `telemetry_source = BackendReported`;
- emits `RuntimeResourceDelta` with measured peak VRAM/RAM;
- applies bounded, seeded noise to throughput, hit rate and uploads;
- marks the configured Nth observation as OOM.

OOM is a run result, not a process crash. The observation carries
`oom_events = 1`, so the tuner can recover on the next decision.

## 3. Observation builder

`newton-moe::build_observation` is the only conversion from backend output to
`BudgetObservation`.

```rust
pub fn build_observation(
    plan: &ExpertCachePlan,
    telemetry: &MoeTelemetry,
    delta: &RuntimeResourceDelta,
    window: &ObservationWindow,
    policy: &ObservationPolicy,
) -> Result<BudgetObservation, ObservationError>
```

Rules enforced by the builder and tuner:

- `Synthetic` is rejected unless `allow_synthetic = true`.
- `Estimated` is rejected for tokens/sec, upload bytes and hit rate.
- `Estimated` peak memory is allowed as a preview value, but it cannot train a
  budget decision.
- Telemetry below `min_telemetry_confidence` is recorded but not consumed.
- The builder does not infer a budget percentage from total installed VRAM. It
  uses the approved VRAM supplied by the caller.

## 4. Decision contract

```rust
pub enum AutotuneReason {
    KeptPrior,
    SwitchedUp,
    SwitchedDown,
    InsufficientSamples,
    NoisyData,
    OomRecovery,
    BudgetCeilingHit,
}

pub struct BudgetDecision {
    pub previous_budget: ExpertCacheBudget,
    pub selected_budget: ExpertCacheBudget,
    pub reason: AutotuneReason,
    pub evidence: Vec<Evidence>,
    pub observations_consumed: u64,
}
```

Every decision has at least one `Evidence` item. `Evidence` carries the metric
name, signed percentage change, source, sample count and confidence. A
`SwitchedUp` decision must contain positive throughput evidence.

The decision order is:

1. Load a complete trial for the current budget.
2. If the current budget had an OOM, select a smaller no-OOM budget.
3. Apply cooldown and the consecutive-switch limit.
4. Choose the best score with no OOM.
5. Require the configured minimum throughput improvement.
6. Emit `NoisyData` when variance is above the threshold.
7. Emit `BudgetCeilingHit` when a request is above the maximum.

## 5. Defaults

| Setting | Default |
|---|---|
| `min_samples` | 10 |
| `min_improvement_pct` | 5.0 |
| `cooldown_observations` | 20 |
| `max_consecutive_switches` | 3 |
| `min_telemetry_confidence` | 0.5 |
| `noise_threshold_pct` | 3.0 |

Bounds are 5%–40% VRAM, with a 5% step. The prior budget is 15% unless the
caller sets another value.

## 6. Scenario tests

| Scenario | Result |
|---|---|
| Diminishing returns | `SwitchedUp` from 4 GB to 6 GB; `+16.7%` throughput evidence; then `KeptPrior` |
| Flat curve | No switch; `KeptPrior` |
| Degrading curve | `SwitchedDown` from 6 GB to 4 GB; negative throughput evidence |
| Noisy data | 100 observations, one change, final budget 6 GB |
| OOM | `OomRecovery`; selected budget is smaller |
| Synthetic data | `InsufficientSamples` by default |
| Low confidence | `InsufficientSamples`; no training |
| Ceiling | 60% request is clamped to 40%; `BudgetCeilingHit` |

The mock end-to-end test lives in
`newton-backends/tests/moe_loop.rs`. It uses the real mock profile, the real
observation builder and the real tuner.

## 7. CI guard

A test in `newton-autotune` reads its own source and asserts that it does not
name `MoeTelemetry` or `RuntimeResourceDelta`. Autotune may import only
`BudgetObservation` and `ExpertCacheBudget` from `newton-moe`.

## 8. Limitations

- No llama.cpp adapter yet. The loop uses simulated telemetry.
- No CLI subcommand for the trace yet. The integration test is the reproducible
  harness.
- OOM is a simulated run result, not a real allocator failure.
- Flat curves report `KeptPrior`. `NoisyData` is reserved for high variance.
- Real `RuntimeResourceDelta` recording is still pending.
- No persistent decision history across restarts.
