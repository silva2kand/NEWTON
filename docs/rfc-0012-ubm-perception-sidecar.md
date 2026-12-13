# RFC 0012 — Universal Brain Model as a perception sidecar

Status: Phase 0 in progress. The sidecar contract, `PerceptionClaim` and the
off exit test are code. The four gates in **Blockers** are closed.

## Scope

Universal Brain Model (UBM) decodes brain recordings into embeddings. It does
not generate text. It is not an LLM backend and it is not served by
`llama-server`. Newton adds it as a separate, managed perception sidecar with
its own panel, its own claim and its own license gate.

## What UBM is

- A PyTorch transformer encoder for EEG, MEG, iEEG, fMRI and fNIRS.
- Device-specific input layers and `load_processor` handle montages and
  coordinate systems.
- The `base` encoder has 85M parameters, or 130M with the input projections.
  `xtiny` has 1.6M. The small sizes run on a CPU.
- It returns embeddings for a downstream classifier.

It is not a GGUF artifact. It cannot be loaded by the llama.cpp backend and
cannot be selected by the virtual model router.

## Safety and privacy

This is research software. It is not a medical device. The text below appears
in the Brain Signals panel before any file is read, in the README, and here.

> Do not use this to diagnose a condition, choose a treatment, or interpret a
> person's brain state for care. A clinician decides health questions.

Mechanisms, not policy alone:

- **Consent before read.** A dialog shows the file path and the data types in
  the file. The user confirms. Newton records a consent event with a timestamp
  and the file hash before it opens the file. No event, no read.
- **Local only.** Processing stays on this machine. Raw recordings are never
  uploaded.
- **Separation.** Strip file metadata before storage. Store a hash of the file
  name, not the name. Store embeddings without subject identifiers.
- **Delete.** One action deletes the raw file and its embeddings together. The
  panel shows the result and the time. No silent delete.

## Tier 3 decision: license gate (sealed 2026-12-11)

This section is append-only. A change adds a new section with a new date. Do not
edit this one.

The decision: Newton must not bundle the UBM weights. The weights are
CC BY-NC 4.0, non-commercial. The code is MIT. The user starts the download.

Mechanism:

- **Record.** A license record stores the revision, the license string and the
  source URL. It lives on the catalog entry and on the model row. A revision
  with another license is a new row, not an edit.
- **Warning and confirm.** The panel shows `CC BY-NC 4.0, non-commercial` and
  requires an explicit confirm before any bytes download.
- **No record, no load.** The sidecar refuses to start without a license record
  for the exact weight revision it is asked to load.
- **Build gate.** A build without the weights has no Brain Signals panel and no
  sidecar route. It does not show a dead UI.

## Sidecar contract

These are requirements, not references.

- The sidecar is a sibling of `LoadedModel`. It has its own handle and its own
  claim.
- It implements `force_stop` and `process_alive`.
- `engine/off` treats it identically to the draft helper.
- If the sidecar survives, `off` returns `500 engine_off_failed`, keeps
  `PerceptionClaim` and the outcome rows, and sets state `error`. `on` returns
  `503 engine_error`. A second off retries. This is the RFC 0010 rule.
- Port ownership follows the llama.cpp rules: a recorded child PID, an orphan
  scan on start, and an alias exchange with the weight hash. A listener that
  answers the health check but is not Newton's child is a foreign process. Do
  not trust it and do not embed with it.

Phase 0 exit is a named test:
`engine_off_during_an_active_embed_stops_the_tree`.

The test asserts all of these:

- `engine/off` returns `off` within the grace window;
- the Python process tree is dead;
- `PerceptionClaim` is released;
- exactly one outcome row exists, with the mapping in the next section.

Production runs one Python process. The test passes `--test-worker` to add one
real sleeping child. The test asserts that the two PIDs differ and that both
die. An off during a slow load cancels the READY wait, kills the new process
and writes the off row. Off does not report `off` before the start is done: it
waits for the killed process and the written row
(`engine_off_during_a_slow_sidecar_load_kills_the_process`).

A promise in prose does not pass this gate. The test does.

The encoder forward keys match the processor source: `x` is
`(windows, channels, samples)` and `channel_positions` is
`(channels, features)`, expanded to the window count. fMRI takes no positions;
iEEG and fNIRS may also take `channel_regions` and `channel_types`. A request
rejects a tensor whose length does not match its shape and a position row count
that does not match the channel count.

A successful `engine/off` during an active `/embed` writes exactly one outcome
row with the canonical off mapping in the next section. It releases
`PerceptionClaim` only after `process_alive` returns false for the Python tree.

## Claim and admission

Claims are a RAM claim only. They must not touch VRAM, the KV cache or
`expert_cache_bytes`.

| Size | Parameters | Claim |
| --- | --- | --- |
| `xtiny` | 1.6M | 800 MiB (measured) |
| `tiny` | not set | 1.5 GB |
| `small` | not set | 1.5 GB |
| `base` | 85M, 130M with projections | 2.0 GB |

The table is the starting estimate, not a measurement. Phase 0 measures peak
RSS for each size that it runs and replaces the number. The claim is not final
before that measurement.

- A new sidecar takes one fresh RAM probe at request time. It does not use
  the catalog snapshot and does not use the startup values. A warm sidecar
  reuses its held claim and takes no second claim.
- A claim that does not fit `ram_budget_bytes` is rejected with
  `perception_out_of_memory`. A failed probe is rejected the same way. The
  rejection writes the canonical admission row: `rejected`, `rejected`, typed
  `error_kind`, stage `admission`, `finish_reason` null. No reservation is taken
  and the sidecar does not start.
- `perception_out_of_memory` joins `ADMISSION_ONLY_ERROR_KINDS`, so the RFC 0010
  invariant covers it.
- The claim is held until the process tree is dead.

### Measured: xtiny

- Host: Windows, Python 3.14.4, torch 2.15.0+cpu, universal-brain 0.1.1.
- Checkpoint: `facebook/universal-brain-xtiny`, revision
  `7efc94d6b562e96b2ac4f0c1746153bc999e8488`. It is a folder with `config.json`
  and `model.safetensors` (184,541,024 bytes), 46,131,310 parameters, weights
  under CC BY-NC 4.0.
- Load: `READY` after 36.2 s, mode `weights`. The old 30 s READY timeout was
  shorter than the load. It is now 180 s.
- Embed: `x` `(1, 64, 1600)`, one 8 s window with 64 channels, and 64 channel
  positions. HTTP 200 in 0.2 s. The reply has dimension 128.
- Peak memory (working set): 754.3 MiB. The claim is 800 MiB. One process ran
  (`child_pid=0`).
- `tiny` is not measured.

## Terminal vocabulary for `/embed` runs

Perception rows use the same resolver and the same invariant as chat rows.
`canonical_vocabulary_counts` must include them.

| Condition | stage | status | outcome | error_kind | finish_reason | cancel_reason |
| --- | --- | --- | --- | --- | --- | --- |
| Alias mismatch at load | `backend_load` | `failed` | `failed` | `alias_mismatch` | null | null |
| Weight hash mismatch at load | `backend_load` | `failed` | `failed` | `weight_hash_mismatch` | null | null |
| Off during `/embed` | `generate` | `failed` | `failed` | `interrupted_by_engine_off` | `error` | null |
| User cancel | `generate` | `cancelled` | `cancelled` | null | `cancel` | `user` |
| Client disconnect | `generate` | `cancelled` | `cancelled` | null | `cancel` | `client_disconnect` |
| Shutdown | `generate` | `cancelled` | `cancelled` | null | `cancel` | `shutdown` |
| Success | `generate` | `ok` | `ok` | null | `stop` | null |

Every failure writes a typed `error_kind`. A handshake failure never records
`backend_exited`. The alias kinds are valid only at `backend_load`; a row at
`admission` with them is rejected at write time. Perception rows use stage
`generate` in v1. One run writes exactly one row.

## Panel

A separate **Brain Signals** panel. It does not join the chat composer.

- Show the license warning and the confirm before the download.
- Show the research disclaimer before any file is read.
- Accept supported device formats and show the required montage and coordinate
  system for each.
- Record consent before the file is opened.
- Show the embedding and one tutorial task, for example the four-stimulus
  decoding example.
- Show the delete action for the raw file and its embeddings, with the result.

## Phases

**Phase 0, real CPU encoder.** A minimal sidecar loads `xtiny` or `tiny` on
CPU and exposes `/embed` for a pre-processed tensor. Add `PerceptionClaim`, the
`perception_out_of_memory` rejection and one outcome row through the resolver.
Measure peak RSS. No UI. The repo does not bundle the CC BY-NC weights. The
user installs `torch` and `universal-brain` (`tools/perception_requirements.txt`)
and sets `NEWTON_PERCEPTION_WEIGHTS` to a local UBM checkpoint: a folder with
`config.json` and `model.safetensors`, or a checkpoint file the loader accepts.
`NEWTON_PERCEPTION_LICENSE` is a JSON record with `revision`, `license` (must
contain `CC BY-NC`) and `source_url`. The sidecar refuses to start without the
files or the packages and prints a clear error. The JSON projection is a test
fixture only. A test-only spike encoder needs an explicit flag and
`NEWTON_PERCEPTION_ALLOW_SPIKE=1`; Newton never sets that flag.

Exit: `engine_off_during_an_active_embed_stops_the_tree` passes, the process
tree is dead, the claim is released, one outcome row has the canonical mapping,
and the claim table is updated with measured values.

**Phase 1, panel.** Consent, license gate, file upload, `load_processor`,
encoder, embeddings and delete. Run one tutorial task end to end with a fixed
input file, for example the EEG or MEG "which of 4 stimuli" example. The task
proves that preprocessing works. Without it, the panel shows numbers that
nobody can check.

**v1 scope.** UBM does not run next to an LLM in v1. Phase 2 is removed, not
deferred. A later RFC can add concurrency when a named user workflow needs a
perception run and a chat run at the same time.

## What not to do

- Do not add UBM as a llama.cpp backend or a GGUF artifact.
- Do not wire it into the virtual model router.
- Do not let catalog discovery import it.
- Do not treat a catalog card as a measured capability.
- Do not ship the weights with Newton.
- Do not show the panel before the license and consent gates.
- Do not start the sidecar when the claim is rejected.

## Blockers

Phase 0 does not start until all four gates close. The state below is as of
2026-12-11. A closed gate reopens if its test fails.

| Gate | Acceptance | State |
| --- | --- | --- |
| Port ownership | PID ownership, startup orphan scan, and the alias plus weight hash handshake. `handshake_alias_must_match`, `alias_verdict_names_the_mismatch`, `verify_alias_rejects_another_weight_hash_with_a_typed_reason` and `verify_alias_rejects_a_stale_server_for_the_same_weights` pass. The load path returns `alias_mismatch` or `weight_hash_mismatch` before it marks the model loaded. | Closed |
| Multi-page pagination | Catalog discovery writes every page, stores the resume cursor and reaches `Complete` on a multi-page run (`pagination_writes_every_page_and_stores_the_run_cursor`). | Closed |
| Flaky `chat_rejected_while_off` | Option A below. | Closed |
| `complete` reachability | A `FakeHub` test writes every candidate and asserts `RunStatus::Complete` (`a_clean_run_with_every_candidate_written_is_complete`). | Closed |

### Flaky off gate (Option A)

- Gate: `chat_rejected_while_off_records_an_admission_outcome`.
- Status: closed on `0322574`.
- Original failure environment: a local Windows machine, parallel `cargo test`
  run. The exact command and thread count were not recorded.
- CI soak environment: `windows-2022`, 20 parallel legs,
  `cargo test --workspace --locked`, default test threads and order. Each leg
  prints the commit, core count, thread count, command and order.
- Scope: the original run is not recorded, so the soak uses `--workspace`. A
  cross-crate parallel run can affect the failure, and `-p newton-api` alone
  would miss that.
- CI is a proxy, not the same runner class. It has a different core count,
  default thread count and order. The mismatch is accepted and documented. A
  local soak on the failing machine is stronger evidence and can run in
  parallel as defense in depth.
- Close criterion: 20 full-workspace runs on the parallel CI path of the current
  commit, with zero failures. "Current commit" means the commit that will start
  Phase 0. A local run alone does not close it.
- Workflow: `.github/workflows/soak-off.yml`.
- Failed run: `48900006356` on `e864252` (2026-12-11). 20 of 20 legs failed in
  the `newton-app` GUI binary's test harness with `STATUS_DLL_INIT_FAILED`. The
  off test itself did not fail. The gate stayed open.
- Green run before the perception kind: `48901607071` on `791691a` (20 of 20).
  Code changed after it, so it is not the gate.
- Gate SHA: `03225741ec77b65a7b5bb386ff350f2e46ee8244` (pushed 2026-12-12).
  This is the code that starts Phase 0.
- Gate run: `48902475341`, branch `main`, event `push`. 20 of 20 legs green.
- Gate contents: the perception kind and its tests. The write path was already
  single, so `0322574` has no separate write-path change. The soak workflow has
  no path filter.
- Fingerprint, all 20 legs: `windows-2022` (`Windows X64 GitHub Actions
  1000001518` to `1000001537`, one VM per leg), 4 cores, default threads (4),
  `cargo test --workspace --locked`, default order, 20 jobs in parallel. Legs 1
  to 20 each ran that command. The run's "Record the run identity" step has the
  per-leg line.
- Property covered: the concurrent CI proxy. This is not a sequential local run
  on the original machine. The original command is unknown. CI is a proxy, not
  the same runner class.
- Local check: `chat_rejected_while_off_records_an_admission_outcome` passed
  once on `0322574` (`-p newton-api`, 0.16s). It is not gate evidence.
- Any later run is not the gate soak. The soak workflow has no path filter, so
  this docs commit starts a new run. Gate evidence is `48902475341`.
- If any run fails, reopen at once with the captured trace, even if the failure
  does not reproduce.
- Currency note (2026-12-13, when the gate was cited for the adapter work):
  the gate is closed by this record on `0322574`, and `main` has since
  advanced 61 commits (the adapter client, the model-surface honesty work,
  the archive surface, the panel). The soak certified `0322574`; its
  currency is stale by the advance. The gate stays closed because the
  reopen rule is the protection: any run that fails, on any commit,
  reopens the gate at once with the captured trace. Phase 0 starts from
  this state, not from a fresh 20/20 on today's SHA.
- No root cause is required to close under Option A. A failure artifact with a
  timestamp, runner, leg number and trace is required to reopen.

The sidecar's stop guarantee and its counters depend on these rules. A
perception process that cannot be trusted to stop is not acceptable for health
data.

## Open questions

- Sidecar wire protocol: HTTP on localhost or newline JSON over stdio.
- Which device format comes first. EEG with a public fixture is the smallest
  start.
- Where embeddings live and how the UI proves deletion.
- How to pin the PyTorch and processor versions without a large CPU wheel.
