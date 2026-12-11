# RFC 0004 — Scheduler admission and rejection semantics

- Status: Implemented (single node, single active model per backend)
- Date: 2026-12-08
- Owners: Resource Scheduler

## 1. Summary

The scheduler is an **admission controller**, not a magic memory reservation.
It proposes a plan, checks the plan against a memory ledger, and records what it
promised. A backend can still fail; the error is not hidden.

## 2. Contract

```rust
pub trait ResourceScheduler: Send + Sync {
    fn plan(&self, request: &ScheduleRequest, hardware: &HardwareSnapshot)
        -> Result<PlacementPlan, ScheduleError>;
    fn admit(&self, plan: PlacementPlan, hardware: &HardwareSnapshot)
        -> Result<Reservation, ScheduleError>;
    fn release(&self, reservation_id: &str);
    fn reservations(&self) -> Vec<ReservationSummary>;
}
```

- `plan` does not reserve. The preview endpoint uses it.
- `admit` validates and records the claim. It re-checks current reservations.
- `release` is idempotent.
- `reservations` feeds the UI and the admission check.

## 3. Budgets

| Tier | Budget | Reason |
|---|---|---|
| VRAM | 90% of free VRAM | Driver and display use the rest |
| RAM | 85% of available RAM | OS, desktop shell and backend process |
| SSD | not a compute budget | Storage only; no active KV cache |

A reservation is subtracted from the budget before the next plan. Claims are
estimates from model metadata and the selected context.

## 4. Decisions

| Situation | Decision |
|---|---|
| Full model fits VRAM | Full GPU offload |
| Partial fit | Offload the number of layers that fit; CPU holds the rest |
| Context is too large | Halve context until it fits, floor 512 tokens |
| GPU-only backend and full fit fails | Reduce context; reject if still impossible |
| VRAM cannot hold a useful layer set | Try CPU-only at the minimum context |
| Model weights alone exceed RAM | Reject with `insufficient_ram` |
| No declared placement capability | Reject with `unsupported_capability` |
| KV cache on SSD | Reject with `invalid_placement` |
| Another reservation makes the claim fail | Reject with `insufficient_resources` |

Phase 1 does **not** queue work. A rejected chat/load returns a conflict and a
message. A queue needs a fairness policy and a user-visible order; it is out of
scope.

The plan carries `warnings`, for example:

- context reduced from 8192 to 2048;
- partial offload of 12 of 32 layers;
- no GPU layers fit, using CPU;
- the claim is an estimate and the backend may reject it.

The desktop UI must show these warnings. It must not display a rejected or
reduced plan as if it were the requested configuration.

## 5. Lifecycle

```
plan -> admit -> optional expert-cache reserve -> backend load
                  | success -> loaded, reservation held
                  | failure -> release reservation, try restore
unload -> backend unload -> release reservation
sidecar crash -> API reports backend_exited; the operator can retry
```

The current implementation unloads the previous model before planning the new
one, so the old claim is free. A failed new load attempts to restore by artifact
ID and expected hash. If verification fails, Newton records `restore_failed` and
leaves the ledger empty. That is explicit Phase 1 behavior; a later version can
plan beside the old model when the hardware has room.

When a backend declares `moe_expert_cache_accounting`, the MoE budget joins the
same reservation through `reserve_expert_cache`. The check and the update are
atomic. An advisory MoE plan reserves zero bytes.

## 6. Known limits

- The hardware snapshot is taken at startup. Live utilization is not sampled.
- Reservations are per Newton process; other processes are invisible.
- There is no multi-tenant fairness or priority queue.
- Partial offload math is an estimate. The backend's real allocator decides.
- CPU mmap weights are counted in full even though they may be file-backed.

## 7. API behavior

| Scheduler error | HTTP | Code |
|---|---|---|
| Unsupported capability | 503 | `unsupported_capability` |
| Invalid placement | 400 | `bad_request` |
| Insufficient VRAM | 409 | `insufficient_vram` |
| Insufficient RAM | 409 | `insufficient_ram` |
| Reservation does not fit | 409 | `insufficient_resources` |

`GET /v1/newton/scheduler` returns the snapshot, reservations, claimed bytes and
`claimed_expert_cache_bytes`. Each reservation claim has an
`expert_cache_bytes` component.
`POST /v1/newton/schedule/preview` returns a plan without reserving it.

## 8. Acceptance criteria

- [x] Plan, admit and release are separate.
- [x] Overcommit is rejected.
- [x] Enforceable expert-cache bytes join the reservation atomically.
- [x] Advisory expert-cache plans hold zero ledger bytes.
- [x] Failed restore records a typed event and keeps the ledger empty.
- [x] Release frees the claim.
- [x] Context reduction and CPU fallback are tested.
- [x] KV-on-SSD is rejected.
- [ ] Live GPU/RAM utilization in the snapshot.
- [ ] Queueing and priority policy.
