# RFC 0010: Speculative lifecycle

Status: Step 2C done. Step 2D telemetry is not started.

## Guard (historical)

The guard was removed in 2C after the engine-off tests passed. It rejected an
enabled speculative plan with `409 speculative_not_ready` before any
verification or admission. The rejection recorded an admission outcome and took
no reservation. The old model stayed loaded. The outcome kind stays for
historical rows.

The guard rejected before artifact resolution, so `target_artifact_sha256` and
`draft_artifact_sha256` are null by design. A reader must not treat them as an
accidental loss of identity.

The historical 409 body had a stable shape:

```json
{
  "outcome_id": 42,
  "error_kind": "speculative_not_ready",
  "stage": "admission",
  "reservation_taken": false,
  "old_model_loaded": true
}
```

`old_model_loaded` is true when a model was loaded before the rejection and
false when the engine was empty.

## Engine off with a draft

`LoadedModel` keeps the draft handle and the draft backend reference. A normal
unload stops the draft first, then the target, and releases the combined claim
only after both handles are unloaded.

`engine/off` uses the same stop order:

1. Set `stopping`.
2. Cancel target and draft runs.
3. Wait up to 5 seconds.
4. Force-stop the draft process tree, then the target process tree.
5. Wait until both `process_alive` calls return false.
6. Release the combined claim only after both are dead.
7. Clear the loaded model and the draft handle.
8. Return `state: off`, `timed_out`, `remaining_runs` and `engine_uptime_secs`.

If either process survives, off returns `500 engine_off_failed` with
`backend_alive: true`. It keeps the model, draft, combined reservation and run
rows, and sets state `error`. `on` stays rejected with `503 engine_error`. A
second off retries the stop.

A chat run has one terminal row in both the streaming and non-streaming paths.
The table uses the stored status values directly.

| Condition | status | outcome | error_kind | stage | finish_reason |
|---|---|---|---|---|---|
| Normal finished | `ok` | `ok` | null | `generate` | `stop` or `length` |
| User cancel committed | `cancelled` | `cancelled` | null | `generate` | `cancel` |
| Shutdown without off | `cancelled` | `cancelled` | null | `generate` | `cancel` |
| Off cancel committed | `failed` | `failed` | `interrupted_by_engine_off` | `generate` | `error` |
| Incomplete stream, no cancel | `failed` | `failed` | `incomplete_stream` | `generate` | `error` |
| Backend cancel error, not off | `failed` | `failed` | `cancel_error` | `generate` | `error` |
| Admission reject | `rejected` | `rejected` | e.g. `engine_off` | `admission` | null |

A user-cancel row also stores `cancel_reason = user`. A client disconnect
stores `cancelled`, `error_kind = null` and `cancel_reason = client_disconnect`.
A host shutdown without off stores `cancelled` / `cancelled`,
`cancel_reason = shutdown`, `error_kind = null`, stage `generate` and finish
reason `cancel`. An unknown cause
stores `cancel_reason = unknown` and logs a warning. An off row is a failure and
has no `cancel_reason`. One vocabulary applies to status
and outcome: `ok`, `failed`, `cancelled`, `rejected`. Load and restore success is
`ok` / `ok`. `outcome` is never `interrupted_by_engine_off`; that value is an
error kind. `completed` is not written. Old JSON with `completed` deserializes
as `ok`.

All terminal chat writes go through `TerminalResolver`. It has one mutex, and
the first caller that commits writes the row. Later callers return the same row
and do not write. Before commit, off outranks a user cancel, which outranks a
shutdown, which outranks a client disconnect. Arrival order does not decide
unless it is also the commit order. A committed row never changes: a later off
does not rewrite a shutdown row, and a later shutdown does not rewrite an off
row.

A normal `Finished` event wins over a later cancel. A backend error wins over a
pending cancel. A stream with no `Finished` and no cancel is incomplete.
`CancelOrigin` is typed: `User`, `EngineOff`, `ClientDisconnect`, `Shutdown`,
`Unknown`. `Shutdown` maps to `cancelled / shutdown`, not to an off row. The
host passes it explicitly; shutdown never infers off from engine state.
`Unknown` maps to `failed / cancel_error` and logs a warning.

Rows written before this change are migrated on open by versions 12, 13 and 14.
Each version is recorded in `schema_migrations` and runs in one transaction. A
second open changes zero rows. Version 14 clears a legacy `cancel_reason` on an
off row. Old status `completed` rows become `ok` / `ok`,
including load and restore rows. Old admission rejects become `rejected` /
`rejected`. Old off rows become `failed` / `failed` with error kind
`interrupted_by_engine_off`. Old cancel rows get `error_kind = null` and finish
reason `cancel`. A known user reason stays `user`; a row with no known cause gets
`unknown`. An invariant runs after every
migration and rejects any row with a split status/outcome, a `completed` status,
an off outcome, a cancelled error kind, a cancelled row without a reason, a
failed row without an error kind, an ok row with an error or cancel reason, an
admission row with a cancel reason, or an admission-only reason outside
admission. `ADMISSION_ONLY_ERROR_KINDS` is the one source of truth for the
invariant and the write guard. A new admission reason must be added to that
constant and to the test that enumerates it.

`finish_reason` is stored on the plan row. Admission rows have a null value. A
guard rejection happens before artifact resolution, so its target and draft
hashes are null by design. A reservation is not a plan-outcome column; tests
assert that the scheduler ledger stays empty. `old_model_loaded` is also not a
column; the engine-off load test asserts that the old model still loads.

`finish_reason` follows the terminal row: `stop` or `length` for a completed
run, `cancel` for a user cancel, and `error` for a run stopped by off, an
incomplete stream or a backend error. An off cancel never reports `stop` or
`length`. A cancelled stream with no finish chunk ends with `[DONE]` and no
`finish_reason`. When a row emits `error`, the terminal payload also carries
`error_kind`. `cancel` and `error` are not standard OpenAI values; clients
should treat an unknown finish reason as terminal.

## Restore

Speculative restore is all-or-nothing. If the old draft bytes changed, restore
refuses the draft and the target. It records `restore_failed` with both hashes
and leaves the ledger empty. The non-speculative restore path is unchanged.

## Telemetry (2D)

Do not add speculative telemetry columns until 2C is green. 2D adds optional
`plan_outcomes` fields for speculative enablement, draft bytes and draft
acceptance counters. Unknown values stay `NULL`, never zero.
