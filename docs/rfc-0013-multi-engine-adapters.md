# RFC 0013 — Multi-engine adapters: `strata_poly` first

- Status: Draft
- Date: 2026-12-12
- Owners: Newton Core

## 1. Summary

The InferenceBackend contract already treats engines as replaceable adapters
(RFC 0001). This RFC orders the next three adapters by what they fix on this
machine, and defines the contract extensions each one needs. It does not start
any adapter until the agent-path fixes are measured in production; the fixes
landed first because agents are the primary consumer of the engine, and a
faster engine that still dies on window close or SSE silence does not help
them.

## 2. Motivation, measured on this machine

An RTX A5000 Laptop (16 GB) running Qwen4-35B-A3B (IQ2_XS, MoE, 40 layers)
through llama.cpp:

- 30 of 40 layers on GPU, 3.8 GB pushed to system RAM. The scheduler calls
  this `marginal`, and it is the fit problem, not a bug.
- A 14,053-token prompt cost 29.6 s before the first token; 3,737 of those
  tokens (26.6%) came from the slot cache, and the other 10,316 (73.4%) were
  re-prefilled. That re-prefill is why every turn pays 10–13 s.
- Generation ran at ~3 tok/s in the same run. The honest band for 35B-class at
  45–60% residency on this card is ~10–15 tok/s, and no adapter should promise
  more. Numbers measured on other hardware (77 tok/s on a 4090 Laptop, 121
  tok/s on a 5090 D) do not transfer.

One measurement taught more than it first appeared. Rows 373 and 374 carry the
same `prompt_tokens_cached` (3,737), yet TTFT fell from 29.6 s to 7.1 s. The
speedup was not the slot cache — the cached share did not move. The gap was
mmap weight paging: the first run read the 3.8 GiB of offloaded layers back
from disk, the second found them resident in the OS page cache. Cold start is
therefore a weight-residency problem, and Phase 1's exit test measures it
directly (§5).

The agent-path fixes stop the *cutoffs*: SSE keepalive during prefill, `429`
+ `Retry-After` on a deferred switch or grow, a Job Object that keeps a killed
engine from orphaning its server, a close confirmation, real prompt-token
telemetry, and a context-sized reply cap. They do not make a partially
offloaded MoE fast.

## 3. Goals

- One GGUF-native adapter first, so no format conversion sits between the
  registry and the engine.
- Every adapter enters through the same contract: capability declaration,
  admission, placement, ledger, telemetry. No adapter may claim a capability
  the backend has not declared.
- Each phase has one exit test, and the phase ends when the test passes on
  this machine, not when the adapter compiles.

## 4. Non-goals

- No `.basalt` or `model.json` conversion tooling in Phase 1.
- No new quantization or packing work in Phase 1.
- No claim about tokens-per-second on other machines' numbers.
- No change to the agent path in this RFC; it is already landed and measured.

## 5. Phase 1 — `strata_poly` (GGUF direct, MTP, PLE routing)

The closest adapter to the existing GGUF path, and the one most likely to give
interactive 35B-class on this laptop.

Contract extensions:

- `SpeculativePlan.spec_source: Option<SpecSource>` with `BackendMtp` as the
  first value. Multi-token prediction inside the target model is not a draft
  model: it needs no second artifact, no second tokenizer identity, and no
  second claim. The adapter maps its `--spec` switch to this field, and the
  outcome row records `spec_source` so a run is auditable.
- `SpeculativePlan.lossless: bool`. The adapter's `--lossless` maps here:
  only tokens the target would have produced anyway may be accepted. It
  changes the answers a run produces, so the outcome row carries it in
  `spec_lossless` — never implied by the backend. A backend-managed plan
  keeps the requested flag when the source is `backend_mtp`.
- `ExpertRoutingPolicy` on the placement plan, with `Direct` and `Mmap` as the
  first values. The adapter's `--ple-direct` and `--mmap` switches map here.
  The MoE ledger keeps its reservation only when the policy is enforceable;
  otherwise the plan is advisory, exactly as `moe_cap_reason` records today.
- `PlacementPlan.kv_offload: Option<KvOffload>` with `Auto` as the first
  value. The adapter's `--kv-offload auto` maps here. `kv_on_ssd_bytes` stays
  zero for a live cache; `Auto` means the backend moves cold KV tiers itself
  and reports what it did in the resource delta.
- The ledger splits the KV reservation into `kv_vram_bytes` and
  `kv_host_bytes`. `PlacementPlan.kv_host_bytes` is the host portion; at plan
  time the reservation stays conservative (all KV in VRAM) until the backend
  that declared `kv_offload` reports the split it actually made in
  `RuntimeResourceDelta.kv_host_bytes`. Host KV bytes without an `Auto`
  request are a placement error, not a quiet reinterpretation. `engine/off`
  releases the pinned host KV as part of the unload: if the backend pins
  host pages and does not release them, the RAM budget shrinks on every
  on/off cycle and the catalog snapshot shows free RAM dropping week over
  week. Test: `kv_offload_auto_splits_host_bytes_and_off_reclaims_the_ram`
  loads with `Auto`, asserts the host split is held and visible in the RAM
  budget, runs `off`, and asserts the free RAM returns to the pre-load
  baseline (tolerance on real hardware: ±256 MB; the fake reclaims exactly).

Exit test, all on this machine:

1. Load a 35B GGUF through `strata_poly` with `--spec`, `--ple-direct mmap`
   and `--kv-offload auto`.
2. Chat, cancel mid-generation, then `POST /v1/newton/engine` off.
3. The port ledger is empty, no `strata` process remains, and the port is
   free.
4. The outcome row carries `spec_source = backend_mtp` and a
   `prompt_tokens_cached` value.
5. `cold_ttft_after_idle_within_band_of_warm`: cold TTFT after idle is within
   band of warm TTFT, because the resident tier keeps weights pinned.
   - Cold: first run after `newtond` start, after at least 10 minutes idle
     with no runs, resident tier enabled.
   - Warm: the second run immediately after, same prompt.
   - Primary target, a ratio so the test does not bake this machine's model
     load time in: `cold_ttft_after_idle / warm_ttft <= 2x`. Today's
     baseline is 4.2x (29.6 s cold against 7.1 s warm); Phase 1 must halve
     it.
   - Secondary, a sanity cap on this machine: cold TTFT at most 20 s for the
     35B MoE at 30/40 layers. A slower disk must not fail the ratio for the
     wrong reason, and a fast disk must not hide a missing resident tier.
   - Fail if cold TTFT stays at 29.6 s even when warm improves from 7.1 s to
     6 s. Warm improvement alone does not solve the agent problem: the slot
     cache covered 26.6% of the prompt, and the other 73.4% is re-prefilled
     every turn regardless.
   - Also assert the `resident_bytes` the adapter reports stays above the
     configured resident threshold after the idle period. The OS page cache
     alone does not count as a resident tier; the adapter must pin its own.
   - Record the cause beside the ratio when the backend exposes it:
     `weights_paged_in_bytes` or major page faults. Today llama.cpp exposes
     neither, so the ratio runs without the cause — a `strata_poly` run must
     supply it, because a ratio without the cause is still a symptom. §9.4
     pins what happens if it cannot.

- Process tree: every process `strata_poly` spawns — SSD prefetch workers,
  the MTP draft, a `strata-poly` daemon — joins the process tree that
  `force_stop` and `process_alive` cover. A worker that ignores termination
  must still die: the stubborn-worker test (the `StubbornDraftBackend`
  pattern, a helper that ignores the first termination) runs under
  `strata_poly`, calls `off`, and asserts the whole tree is dead and the
  ledger is released only after `process_alive` returns false. An adapter
  that spawns detached workers orphans them past `off` and releases the
  ledger while they still read the SSD; that is a rejection, not a warning.
- The exit test loads through the `--lossless` switch too: the run must
  produce the same answers the target would alone, and the row records
  `spec_lossless = 1` beside `spec_source`.

### 5.1 The line protocol's pins, before any adapter code

`strata-poly --serve` speaks the line protocol `serve/server.py` speaks
(`GEN`/`GENI`, `BGEN`/`BGENI`/`BCO`/`BSTOP`/`BYIELD`, `STOP`, `QUIT`,
`VRAM`, `SAVE`/`RESTORE`, `PIN`/`PIN_CUR`/`PIN_LOAD`/`UNPIN` in;
`RESUME`, `PP`, `T`, `DONE`, `ERR` out — verified in the engine's own
`engine/src/poly/main.cpp`). An HTTP backend's failure modes do not carry
over, so four pins:

- **Handshake.** The protocol has no identity query — there is no
  `MODEL`/`STATUS`/`INFO` command. The handshake is therefore the honest
  weaker one: the adapter launched the engine with the artifact whose
  SHA-256 it verified, the process is alive, and `VRAM` answers. The row
  records that SHA and the engine binary's path and version. This proves
  less than the HTTP `alias_matches` round trip, and §9.5's registry
  invariant is what keeps the launched process and Newton's bookkeeping
  from drifting apart.
- **Cancellation.** A user cancel sends `STOP` (solo generation) and the
  row is `cancelled / cancel_reason = user / null error_kind`. `engine/off`
  never sends `STOP`: it uses `force_stop` (the Job Object kill), so the
  off mapping (`interrupted_by_engine_off` at stage generate) stays
  unconditional and cannot depend on how the engine treats a mid-stream
  `STOP`. Phase 1 runs solo (`batch` unset); `BSTOP`/batch slots are out
  of scope until batch lands, and the RFC says so.
- **Stall.** The engine emits `PP` prefill-progress lines. The adapter
  treats a `PP` or `T` line as liveness and applies a documented stall
  timeout: a prefill with no line for 120 s (and a decode with none for
  30 s) writes a typed `prefill_stalled` row at stage generate. A stalled
  prefill must never look like a `client_disconnect`.
- **Lines.** The engine `fflush`es every line (verified in `main.cpp`).
  The Rust reader still handles partial lines, CRLF and LF, and a process
  that dies mid-line. Any malformed line is a typed `protocol_error` on
  the row — never a panic, never a silent skip.

### 5.2 The engine path is versioned, and the pack is checked

- Discovery scans `components\shapes\*\engine\*` (and the PolyStrata
  install's `terminal\engine-poly`) for `strata-poly.exe`, reads each
  candidate's `BUILD.json`, partitions by version and prefers the highest.
  A version below the pinned protocol ABI (0.1.66, the build this RFC was
  written against) is refused with `unsupported_engine_version` rather
  than misbehaving against changed protocol semantics. The pin is sourced
  from the `strata-poly` component's own `BUILD.json` (version 0.1.66,
  src da0e075dee237a14) — the component the client speaks to — never from
  the outer pack engine's component version (`strata-q4-lite` 0.1.76/79
  is a different binary with its own line). The chosen path and
  version are recorded in the outcome row — "which engine binary served
  this run" is the same lesson as `is_cuda_build`. One engine process
  serves one loaded model (`--model FILE.gguf` is a process argument),
  so the switch path is kill-and-respawn, and the adapter states so.
- Environment, checked before the adapter is written: the engine's
  `BUILD.json` declares CUDA 13.0 with `sm_86` in its arch list, the A5000
  Laptop's compute capability is 8.6 with driver 621.47, and this machine
  has already served the 35B through PolyStrata (47k-token prefill in
  about 51 s at port 18081). The adapter's first live act is still a
  `VRAM` query; if the engine cannot see the card, it declares
  `unsupported_platform` and Phase 1 fails for environment, not code —
  with the fallback (the PolyStrata server, or Edge0) named here.
- Pack completeness: the GGUF, the PLE shard, the MTP block and the
  tokenizer pack are all required for a load. Anything missing or
  hash-mismatched is `strata_poly_pack_incomplete`, never a generic load
  error, and the expected hashes live in the profile, not the path.
- The Rust BPE tokenizer is now the exact-count path, not a fallback. Its
  identity must match the pack's tokenizer (`tokenizer.json`/
  `vocab.json`/`merges.txt`), compared at load; a disagreement is a
  rejection, because wrong ids produce garbage that looks like a quality
  regression. With a backend that declares `counts_locally`, the 80
  percent estimate gate does not apply — count always, no round trip; the
  gate stays for HTTP backends that count through `/tokenize`.

- The pre-tokenizer's source of truth is the pack's `tokenizer.json`, and the
  GGUF's `tokenizer.ggml.pre` name is subordinate to it in code, not just
  in prose. When the GGUF name pins a pattern (`qwen2`, `gpt2`) and the
  pack's regex differs, the two metadata sources disagree, and that is a
  typed `tokenizer_identity_mismatch` — not a silent choice of either. When
  the GGUF name is absent, or unknown to the pinned table — and Qwen4 is
  the case that motivated the rule: its GGUF declares `pre = "qwen4"`,
  a name the pinned table does not carry, so GGUF metadata alone cannot
  count it and any adapter loading Qwen4 without a pack must declare
  `counts_locally = false` and fall back to the gate plus `/tokenize`.
  With the pack present the pack's regex is authoritative and the
  absent or unpinned GGUF field is recorded in the row; a pack
  with no GGUF `pre` at all must not fail. A GGUF without a pack keeps
  the pinned-name path and refuses with `tokenizer_unsupported` when the
  name is unknown — it cannot claim `gguf_with_bpe` on a name the table
  cannot honor. Tests: `pack_regex_wins_when_the_gguf_pre_name_is_unknown`,
  `pack_regex_disagreeing_with_a_pinned_gguf_pre_is_a_mismatch`,
  `pack_regex_matching_the_pinned_gguf_pre_passes`,
  `bpe_builds_with_the_pack_regex`.
- Counting cost, measured on both tokenizers the adapter will serve:
  the lookahead pre-tokenizer needs `fancy-regex` (the `regex` crate
  refuses `(?!)`). The same 75,901-token prompt counted in **277 ms**
  (274 tok/ms) with qwen2.5's pinned pattern, and in **295 ms** (257
  tok/ms) with the Qwen4 pack's own regex (`\p{M}` plus single-digit
  grouping) — the combining-mark class costs nothing measurable at
  this scale: Qwen4's `\p{M}`/single-digit regex costs ~6.6% more than
  qwen2's per token on the same 75k prompt (295 ms vs 277 ms), well
  under the 500 ms bar; the `counts_locally = true` decision is anchored
  to a measured cost, not a claim of zero, and the next person
  optimizing the tokenizer knows there is something to optimize.
  The combining-mark round-trip proves reversibility, not that the
  pre-tokenizer groups marks the way the pack intends — for
  `strata_poly` the pack is the input, so that is enough there; for a
  Qwen4 GGUF served by llama.cpp the `/tokenize` cross-check on a
  combining-mark string is the full proof, and it is **untested** — the
  adapter gates the Qwen4-via-llama.cpp path on it before declaring
  exact counting. Round-trip on the
  Qwen4 pack covers the failure class qwen2 cannot surface: Latin
  combining acute, Devanagari virama, Arabic harakat, stacked marks,
  and NFD forms all encode and decode identically. Tests:
  `bpe_count_time_on_a_75k_prompt_is_measured` and
  `qwen4_pack_counts_a_75k_prompt_and_round_trips_combining_marks`.
### 5.3 The adapter's concurrency, runtime check, and row fields

Four pins, decided before adapter code, each answering a question the solo
scope forced:

- **Concurrency: one engine process per loaded model, and `strata_poly`
  Phase 1 is single-model.** A `strata-poly --serve` process serves the one
  `--model` it was spawned with, and its solo `GEN` loop holds the engine
  while a generation runs. A second request for a *different* model goes
  through the existing switch path: a `strata_poly` switch is
  kill-and-respawn, so while a generation is in flight the switch is refused
  with the existing `model_switch_in_progress` 429 and `Retry-After`. A
  second request for the *same* model while a `GEN` is in flight is refused
  with typed `engine_busy`, 429 and `Retry-After` — visible backpressure,
  not an invisible queue; an agent that fires two requests sees the busy
  state the way it sees every other engine state. Queuing at the adapter is
  explicitly rejected: a queue hides a long prefill behind a silent API and
  recreates the 600 s class at the client boundary.
- **The CUDA runtime is verified per pack after spawn and before the first
  `VRAM`.** The engine's DLLs (cublas64_13, cudart, the strata runtime) do
  not live beside `strata-poly.exe`; they live in the pack engine's
  directory and must be put on the child's PATH at spawn — discovered per
  pack by the same versioned scan as the binary, never hardcoded, because a
  wrong DLL dir is the CPU-vs-CUDA class again: the engine starts, says
  nothing, and every failure downstream looks like a stall. The adapter's
  `verify_cuda_runtime` step loads the named DLLs from the discovered
  directory after spawn; a runtime that does not load is typed
  `cuda_runtime_missing`, the child is killed, and no `GEN` is ever sent.
  The row records the DLL directory and the CUDA version next to the binary
  SHA, so the next “strata is slow” report does not need `tasklist`.
  Live probe facts the client must honor: the engine prints an `INFO`
  line and then `READY <ctx> stop` on stdout when the load completes
  (10.7 s with all 10,496 experts in VRAM; 29.4 s with 5.8 GiB of the
  card held by others) — the client waits for `READY` before its first
  command. And `VRAM` is not a passive query: it resizes the expert
  cache to the reserve (observed 6,127 —> 10,496 slots, 12.7 s,
  `vram_free_mib` 0 after), so the adapter sends it once after `READY`
  with the profile's reserve and never as a casual liveness probe — a
  probe that reallocates the engine is not a probe.
- **The `DONE` line's fifteen fields are load-bearing for the row writer.**
  The map, from the engine's printf: `generated` — generated_tokens;
  `prompt` — prompt_tokens; `prompt_ms` — prefill_ms; `decode_ms` —
  decode_ms and ttft comes from the first `T`'s arrival, not from `DONE`;
  `finish` — finish_reason (`stop` / `length` / `cancel`); `drafts right`
  and `drafts` — the speculative pair; `reused` — cached prompt tokens
  (the RESUME value's final word); `experts from VRAM` and `experts` —
  the residency evidence; field 13 (`read`) — fresh prompt tokens read;
  fields 10—12 and 14 are the engine's reserved zeros. What `DONE` does not
  carry is `Option::None` in the row, never zero: `weights_paged_in_bytes`
  comes from the strata process tree's IO counters, not from `DONE`. Test:
  `every_done_field_lands_in_its_row_field` drives a scripted `DONE` through
  the row writer and asserts each mapped field, so a renamed engine field
  cannot silently write `None` for a month.
- **The cold condition must actually be cold, and the probe comes first.**
  Two failure modes make a "cold" run warm: the OS page cache holds the
  weights across an engine restart, and an engine that preloads at startup
  makes the first `GEN` already warm. Before the exit test runs, the probe:
  start the engine, wait idle, sample the process tree's IO read bytes and
  VRAM, send a small `GEN`, sample again — a read jump at startup means
  preload, a jump at `GEN` means lazy expert reads (which is what the
  expert-cache design implies, but the exit test measures, not assumes).
  The defensible cold run: a byte-identical copy of the weights at a
  different path, never touched before the cold run — a different file, no
  If neither is achievable for a run, the row says "ratio
  measured, cold condition unverified" instead of claiming measured cold.
  A green ratio over a warm-cold pair is the same failure as the
  94%-CPU baseline: green and proves nothing.
  Probed live (2026-12-13, the Qwen4 GGUF): the engine preloads the VRAM
  tier at load ("loaded in 10.7 s; 10,496 of 10,496 routed experts in
  VRAM (9.9 GiB)") and keeps the CPU-side experts in mapped files (its
  own words: "the experts outside VRAM stay in the mapped files"), so
  the residency question is exactly the CPU-side expert page-ins during
  generation. And the probe broke the mechanism as pinned: the process
  tree's `ReadTransferCount` read **4.1 MiB total** through load, VRAM
  and a first `GEN` — Windows IO counters do not see mmap page-ins,
  so "weights_paged_in_bytes from the subtree's IO counters" measures
  nothing on this engine. The cause evidence the engine itself emits is
  `DONE`'s `experts from VRAM` of `experts` lookups (2,230 of 3,256 on
  the probe's first generation) plus its per-request stderr line; the
  —9.4 amendment — cause from the engine's own expert split, IO-counter
  delta recorded as the near-zero secondary it is — is proposed to the
  RFC's owner and decided before the exit test, not silently.

Landed in the client (commit 675ea72, tested):

- Discovery scans both layouts (the Strata component tree
  `shapes/*/engine/<version>/` and the PolyStrata install's
  `terminal/engine-poly`) for `strata-poly.exe`, reads each candidate's own
  `BUILD.json`, prefers the highest version, and refuses a lower one with
  `unsupported_engine_version`. Verified against the live tree: the
  components tree carries only the `strata-q4-lite` pack engines
  (0.1.76/0.1.79, not the client's binary) and the client's
  `strata-poly.exe` is `terminal/engine-poly/BUILD.json` version 0.1.66,
  src da0e075dee237a14 -- exactly the pin's source.
- `verify_pack_files`: every required file present and hash-identical to
  the profile, else `strata_poly_pack_incomplete` named by its path.
- `verify_cuda_runtime`: the pack engine's CUDA DLLs (`cublas64_13`,
  `cublasLt64_13`) load from the discovered DLL dir after spawn and before
  the first `VRAM`; a failure is `cuda_runtime_missing` and no `GEN` is
  ever sent. The DLL dir rides on the child's PATH at spawn.
- `wait_ready`: `INFO` lines are skipped, `READY <ctx> stop` is the
  load-complete signal, and a malformed `READY` is a protocol error. `VRAM`
  is sent exactly once after `READY` with the profile's reserve.
- The `strata_poly` backend: one engine per loaded model, `engine_busy`
  (429, Retry-After) on a second concurrent generation, kill-and-respawn
  at the switch path, graceful `QUIT` then a bounded kill on unload, the
  streaming decode holding split multi-byte characters, and the client's
  cancel-to-`STOP` mapping.
- The DONE row map (`to_row_fields`) and its test
  `every_done_field_lands_in_its_row_field`: every mapped field asserted
  against a scripted fifteen-field DONE, `weights_paged_in_bytes` pinned
  to `None`.
- The error mapping: `wrong_model_family` for the observed family shape,
  everything unrecognized `engine_rejected_load` with the engine's message
  preserved as data.
- The API-side codec (`newton-api::strata::PackCodec`) over the verified
  pack BPE; the decode-boundary test pins the split-character hold.

Landed after that (commits after 4b509a9, tested):

- **Registration.** `newton-api::strata::strata_registration(engine_root,
  pack_root)`: both roots resolve -> Registered; one missing -> typed
  `strata_poly_install_incomplete` at startup (newtond bails with that
  reason on `--strata-engine-root`/`--strata-pack-root`), never an adapter
  bug at first load; neither -> NotConfigured, no error. Test:
  `strata_poly_registration_requires_both_roots`.
- **The lifecycle gate.** `engine_off_during_an_active_strata_generation_
  stops_the_tree`: a real strata-poly.exe child (the stubborn helper in a
  line-protocol mode) streams a generation forever and ignores `STOP` and
  `QUIT`; engine off force-stops it -- the locks are split so the kill
  never waits behind the generation it is ending -- the stream ends, the
  row is failed/failed/interrupted_by_engine_off at stage generate, and
  no process named strata-poly.exe survives. The row it wrote on the run:
  ttft 18 ms, 19.97 tok/s, moe_cap_reason backend_unsupported (advisory).
  The kill-to-cancellation rule that makes the row honest: a run whose
  token is dead reports the cancellation code, whoever cancelled -- the
  resolver knows the origin (user or engine/off) and does the rewrite.
- **The CUDA 13 / SM 8.6 pre-check ran live (2026-12-13), no GEN.**
  strata-poly 0.1.66 with the pack engine's CUDA 13 DLLs on PATH: the
  engine enumerates the card and answers VRAM -- INFO at spawn (engine
  0.1.66, expert_slots 482, vram_free_mib 724), `READY 4096 stop` after
  4.2 s, and the one `VRAM 512` command resized the expert cache (482 ->
  701 slots, vram_free_mib 724 -> 510). "strata-poly 0.1.66 with CUDA 13
  DLLs: enumerates the A5000 = YES." The exit criterion's environment
  stands; the fallback stays named but unused.
- **`engine_busy` Retry-After is 30, not 2** (the backend-error map and
  the chat path's `RETRY_AFTER_SECS` together): a 35B prefill on this
  card is tens of seconds warm and minutes cold, so the busy hint is the
  slow-engine value. The grow-429 test now pins the header.

The exit criterion splits (2026-12-13, the probe's architectural
finding): **the explicit expert tier and the OS page cache compete for
the same job, and the explicit tier wins only under memory pressure.**
On this 127 GiB machine the OS cache is the cache -- the cold-TTFT
claim is not failed here, it is ill-posed: no measurement can establish
the cold condition. The class rule this closes, five instances deep
(`--mock`, `-ngl 0`, `spec_disabled_honored`, `lossless_claimed` vs
verified, the cold-cache assumption): **any performance criterion that
assumes an unfilled OS cache is invalid on a machine where the working
set fits in RAM; the measurement environment is stated before the number
counts.** Phase 1's exit closes on the lower-bound claim,
measured (record: `docs/ops/exit-probe-2026-12-13.json`): a resident
tier of 4.6 percent of routed experts served 47-69 percent of first-`T`
lookups; prefill ran 425-510 tok/s at the profile's fit with
`vram_free_at_probe` 4.2 GiB and the caveat recorded. Phase 1.5 carries
the cold claim to a memory-constrained machine: **cold TTFT <= 2x warm
where the OS cache cannot hold the model** -- the A5000 laptop with the
other models live, or a memory-constrained VM.

Still open for Phase 1: the live registration end to end through newtond
(the launcher-side registration and its gate are tested; a real load of
the Qwen4 pack through newtond has not run yet).

Error mapping: the engine's `ERR <message>` replies map to typed reasons —
`wrong_model_family` for the observed "is a 'llama' model, which this engine
does not run" shape, `strata_poly_pack_incomplete` for missing or
hash-mismatched pack files, `unsupported_engine_version` for an ABI below
the pin " and anything unrecognized is `engine_rejected_load` with the
engine's message preserved in the row. A prose string in a row reason is
how an agent fails to branch; the message travels as data, not as the
reason.

## 6. Phase 2 — `edge0_pack` (self-managed MoE)

Edge0 owns its own expert cache: `--expert-cache auto` with a
`--resident-budget-gib` ceiling. The adapter declares the budget as an
admission input, and the scheduler treats the resident set as a claim it can
reason about but not evict. This is the second step because it trades the
scheduler's control for the engine's: Newton admits the budget, Edge0 manages
what lives inside it. Record the resident peak through the resource delta, and
admit the claim only when the budget fits.

Exit test: load the same 35B GGUF with a 12 GiB resident budget on the 16 GB
card, run the agent-style loop (25k-token prompt, 64-token reply), and record
TTFT and `prompt_tokens_cached` beside the budget.

Phase 2's value is higher than a first read of the numbers suggested. The
slot cache covered 26.6% of a 14k prompt and left 73.4% to re-prefill every
turn; the 4x TTFT drop between rows 373 and 374 was weight residency, not
cache. An engine that pins its own resident tier attacks the cold-start cost
that Phase 1's prompt cache and KV offload do not touch.

## 7. Phase 3 — `basalt_pack` (STQ packs)

Basalt's STQ packs bring Qwen4-35B-A3B to 12/16 GB cards, but they require the
`.basalt` format and peer-card complexity, so this phase stays last among the
MoE options. The registry gains a new artifact format beside `gguf`; SHA-256
verification, the variant registry and the re-register flow all apply to it
unchanged.

Exit test: import a `.basalt` artifact, verify it, load it, and produce an
outcome row with the same telemetry as a GGUF load.

## 8. Phase 4 — `airllp_sidecar` (dense)

AirLLP streams dense models from disk. The NDJSON sidecar protocol (RFC 0012)
already defines the process boundary; this adapter is a second client of it.
Dense models have no expert cache, so the MoE planner stays disabled and the
plan records `backend_unsupported`, as it does today for llama.cpp.

Exit test: run the reference mock sidecar contract test against the real
adapter, then the agent-style loop on a dense model that does not fit in RAM.

## 9. Phase 1 prerequisites (landed before the adapter starts)

These are engine-bookkeeping defects that would poison a Phase 1 verdict, so
they are prerequisites, not cleanup.

### 9.1 Reconciliation of dead running rows

A window close or a `taskkill` leaves `running` outcome rows behind. If they
stay, `active_runs` counts ghosts, `engine/off` waits for runs that no longer
exist, and autotune treats killed runs as ongoing. On every `newtond` start,
before the API listens, the store reconciles every `running` row:

- `status = failed`, `outcome = failed`, `error_kind = engine_exit`,
  `stage = generate`, `cancel_reason = null`, `finish_reason = null`.
- `engine_exit` marks an engine process that died without an explicit
  `engine/off`; `interrupted_by_engine_off` stays reserved for the explicit
  call.

Tests: `reconciliation_converts_dead_running_rows_to_engine_exit` and
`reconciliation_is_idempotent` — a second start changes zero rows.

### 9.2 No cancel without a known origin

`CancelOrigin::Unknown` becomes a write-time error, not a stored value: the
vocabulary invariant rejects `cancel_reason = "unknown"` the way it rejects
admission-only kinds outside admission. If the resolver does not know the
origin, that is a bug, and the write must fail. The row stays `running` and
§9.1 reconciles it at the next start, which makes every such bug visible.

The historical rows keep their place with a dated rename:
`unknown_legacy`, allowed only for rows written before the 2026-12-12
migration. New writes of `unknown_legacy` are rejected like `unknown`.

Tests: `cancel_without_origin_fails_write` and
`legacy_unknown_cancel_migration_keeps_29_rows`.

### 9.3 `exact_token_count`, `count_method`, and the pinned overflow body

`count_prompt_tokens` is part of the backend contract, and an adapter declares
it through `BackendCapabilities.exact_token_count`. When true, the count is
authoritative and the outcome row and any rejection body use
`count_method = exact`. When false, the engine falls back to the
characters-over-three estimate, the row says `estimated`, and the panel shows
the estimated warning. No adapter may return an exact rejection body with
`exact_token_count = false` — the same rule as `refusal_control` and
`managed_memory`: no component may claim a capability it has not declared.

Every adapter in this RFC — `strata_poly`, `edge0_pack`, `basalt_pack`,
`airllm_sidecar` — must either implement `count_prompt_tokens` or declare
`exact_token_count = false` with its fallback behaviour spelled out. When the
Rust BPE tokenizer lands, the declaration becomes per-format rather than
per-backend (`gguf_with_bpe`): a backend whose formats all ship the BPE
metadata counts exactly; one that also serves formats without it must keep
the per-format split, so the adapter table in this RFC does not need a
rewrite.

A rejection for a prompt that cannot fit is machine-actionable, and the
arithmetic is pinned:

```
"code": "context_overflow",
"stage": "admission" | "generate",
"error_kind": "context_overflow",
"prompt_tokens": N,        // the exact count
"context_limit": M,        // the largest context Newton plans
"tokens_to_cut": (N + reply_budget) - M,   // requirement minus limit;
                           // reply_budget is the request's max_tokens or the
                           // 4,096 default reservation
"count_method": "exact",
"outcome_id": ...
```

Test: `exact_overflow_body_tokens_to_cut_arithmetic` asserts
`prompt_tokens + max_tokens - context_limit == tokens_to_cut`. Without that
assertion an agent eventually cuts by the wrong amount and loops. The
boundary is pinned because the reply reservation hides it: a prompt of
exactly `ceiling - max_tokens + 1` (65,536 and 4,096 give 61,441) fits the
context alone but its requirement is one token over, so the per-model
ceiling check must fire `context_overflow` with `tokens_to_cut: 1` — not
the fit gate, and not a silently truncated reply. Test:
`boundary_prompt_one_over_reply_reservation_refuses_with_one_cut`.

The 80 percent gate is capability-aware, per format: a backend that declares
`counts_locally = true` (the Rust BPE in `newton-models`; `strata_poly` with
`gguf_with_bpe`) counts always, pays no round trip, and every row says
`count_method = exact` — the gate does not apply to it. A backend without
local counting keeps the gate: an estimate below 80 percent of the loaded
context skips `/tokenize` (`count_method = estimated`); at or above 80
percent the backend counts once. Tests: `short_prompt_does_not_call_tokenize`
and `near_limit_prompt_calls_tokenize` for the gated branch. The capability
split is already covered one test per branch:
`a_local_counter_counts_always_without_the_gate` (local counting counts a
short prompt and the row says exact) and `short_prompt_does_not_call_tokenize`
(no local counting keeps the gate). So `strata_poly` does not inherit the
HTTP gate. The bridge from per-backend to per-format is written as the
  temporary state it is: `strata_poly` declares `counts_locally = true`
  because every `strata_poly` load is GGUF-with-BPE; the per-format
  capability replaces the backend-level flag when a non-GGUF adapter
  lands. Note the boundary this bridge sits on: a GGUF whose `pre` name
  the pinned table does not know is not countable on GGUF metadata alone
  (`pre = "qwen4"` today); with the pack present — and a `strata_poly`
  load always carries the pack — the pack's own regex counts.
  Qwen4 GGUF is not countable from GGUF metadata alone (`pre = "qwen4"`
  is not in the pinned table). `strata_poly` is always pack-backed, so
  this is not a limitation for `strata_poly`. Any adapter that loads
  Qwen4 GGUF without a pack must declare `counts_locally = false` and
  fall back to the 80 percent gate plus `/tokenize`.
HTTP gate.

Model switch: exact count must be obtained without a full weight load when
possible. Preferred path is a Rust BPE tokenizer in `newton-models`, built
from the GGUF metadata already parsed for `TokenizerIdentity`
(`tokenizer.ggml.tokens`, `tokenizer.ggml.merges`,
`tokenizer.ggml.token_type`); it also improves catalog verdicts. Interim
path, named as interim and removed when the Rust tokenizer lands: a
tokenizer-only sidecar — `llama-server` with vocab only, no weights — spawned
to answer `/tokenize` and stopped before the real load. Fallback is load and
judge, with the two switch tests:
`model_switch_estimate_overshoot_real_fits_succeeds_after_load` and
`model_switch_estimate_overshoot_real_overflows_returns_typed_tokens_to_cut`.
An estimate alone must never 400.

### 9.4 The exit criterion's cause metric is part of the deliverable

The Phase 1 exit test (§5) measures a ratio, `cold_ttft_after_idle /
warm_ttft <= 2x`, and the ratio can be measured today. The cause cannot:
`weights_paged_in_bytes` and major page faults are exposed by no backend
Newton ships. A ratio without the cause is the symptom this project has
refused to accept from the start, so the resolution is pinned before the
adapter starts:

- Preferred, and the bar for Phase 1, **amended after the live probe
  (2026-12-13)**: the cause metric is the engine's own expert split. The
  original pin — `weights_paged_in_bytes` from the strata process tree's
  IO counters — is dead on this engine, and the probe proved it: the
  process tree's `ReadTransferCount` read 4.1 MiB total through load,
  `VRAM` and a first `GEN`, while 12.9 GB of weights were being read,
  because the engine mmap-reads its weights and Windows IO counters do
  not see mmap page-ins. A counter that reads 4 MiB cold and 0 MiB warm
  is not a cause metric; calling it one would be the row-421 class of
  lie. The engine itself emits the cause: `DONE`'s `experts from VRAM`
  of `experts` lookups (2,230 of 3,256 on the probe's first generation)
  and its per-request stderr line ("prompt N tokens = X reused + Y read
  in Z ms, M generated in W ms"). The adapter records, per row:
  `experts_from_vram`, `experts_looked_up`, and the derived
  `expert_cache_hit_rate` — the share of expert lookups the resident
  tier served. The IO-counter delta is still recorded, as the labeled
  secondary it is: "does not see mmap page-ins on this engine". Zero
  from a fully resident tier is a measurement; a missing column is not.
  If a future engine stops emitting the split, the fallback is the
  original IO-counter mechanism with its mmap-blindness stated in the
  row — never silently.
  Three interpretation rules pin what the number means before the
  adapter is built:
- What the number counts. `expert_cache_hit_rate` counts expert lookups,
  not bytes: the share of the generation's routed-expert lookups that
  the VRAM tier served. It is never presented as "the weights that were
  paged in" — mmap page faults are invisible to the counters Newton can
  read, and the row says so wherever the IO delta appears.
- What "cold" means. After any previous run the OS page cache holds the
  weights, and Windows gives Newton no reliable per-file cache purge, so
  a "cold" run that was actually warm is a real failure mode. The cold
  condition is: first generation after engine start, following at least
  10 minutes idle with no runs — and `experts_from_vram` and
  `experts_looked_up` are recorded on BOTH the cold and the warm row, so
  a reader can see whether the resident tier was actually exercised
  differently. A cold row whose split matches the warm row's proves the
  tier was warm and that pair is not evidence about residency; the row
  says so instead of hiding it.
- Sampling and lifetime. The IO-counter delta, where it is recorded as
  the secondary, is sampled at generation start and end, never across
  the process lifetime; the counters are 64-bit and monotonic for the
  process lifetime, and an engine restart begins a new process with
  fresh counters. The expert split needs no sampling window: the engine
  reports the whole generation's lookups in its `DONE`.
- Fallback, and it must be stated this plainly if it is ever taken: the
  exit criterion is the ratio alone, and the cause is inferred from the
  design — the resident tier exists and is configured — rather than
  measured. That is a weaker bar. It may not be taken silently, and it may
  not be taken while the ratio is the only number the run produces.

The exit criterion reads, and every report of it repeats: **cause from
engine expert split; ratio from raw TTFTs; IO delta recorded as
secondary (mmap-blind on this engine)**. The first `strata_poly` commit
does not land with the exit criterion quietly reduced to "the ratio
looked fine", and not with a cause metric that cannot see the paging
it claims to explain.

### 9.5 `state.loaded` is a cache of the registry

The switch path resolves the backend from the registry, so `state.loaded`
is a cache, never the source of truth. The two can diverge — a crash, a
partial unload, a reconciliation edge case — and a diverged cache must not
be trusted. The health check proves identity, not just liveness, the same
rule as `alias_matches` and the port-ownership check:

- At load and at unload, the loaded handle and the registry's currently
  selected backend must be the same object. If they are not, the operation
  is rejected with the typed `state_registry_divergence` reason and nothing
  is taken down or replaced. Taking a stale handle down would leave the
  registry's instance serving with no reservation behind it.
- Engine `off` is the exception: it force-stops unconditionally, because a
  safety exit may never be blocked by a bookkeeping mismatch.
- A restart reconciles by construction: a fresh state rebuilds the cache
  from the registry, so the rejection heals without a migration.

Test: `state_registry_divergence_rejects_load_and_unload_until_restart`
forces the divergence, asserts the typed rejection on both paths and the
admission row that names it, and asserts a fresh state loads cleanly.

## 10. Telemetry every phase must produce

- `prompt_tokens`, `prompt_tokens_cached`, `ttft_ms` on every outcome row
  (landed with the agent-path fixes). `prompt_tokens_cached` is `Some` only
  when the backend declares `reports_prompt_cache`; a count from a backend
  that did not declare the capability is not telemetry, and the panel shows
  null as "not reported", never 0.
- `spec_source` where speculative decoding runs.
- The resource delta's peak VRAM/RAM, so a fit verdict is measured, not
  guessed.
- No phase is done while a number in this RFC is still anecdotal.

## 11. What would change this plan

- If `strata_poly` cannot read the registry's multi-part GGUF variants, the
  registry needs variant-aware file selection first; that is RFC 0007 work,
  not a new adapter.
- If `prompt_tokens_cached` shows llama.cpp's slot cache already covers the
  agent loop (a long prefix, few fresh tokens per turn), the prompt-cache part
  of Phase 1 loses value — but the resident-tier part of the exit test still
  stands, and Phase 2's resident-budget control keeps its full value.
- If a phase's exit test cannot meet the honest band, the verdict is
  `marginal` for this machine, and the RFC records it rather than shipping.

## 12. Addendum: the model surface's honesty (2026-12-13)

The model list carried the same failure class this RFC exists to kill: a
Context column showing the model's trained context (1,048,576 for the Qwen4
artifacts) that no card here can serve, OpenAI ids that were row numbers
(`(#2)`, `(#3)`), a test fixture answering `/v1/models`, and no loaded
indicator. The pins:

- **Archived models.** `models.archived` plus `archive_reason`, set only by
  a person (the table shows the fit verdict and an Archive button; the
  system never archives by itself " auto-archive is the silent-substitution
  class). An archived model is out of the OpenAI `data` list and answers
  under `archived` with its verdict; loading it refuses with typed
  `model_archived` " distinct from `insufficient_vram`, which says "try a
  smaller context" where `model_archived` says "this was intentionally
  retired" " and the refusal writes an admission row. Profiles of an
  archived model flip to `profiles.active = 0` in the same transaction and
  back on unarchive. The file stays on disk: an archive is a DB flag, not a
  deletion, because an IQ3_S that cannot fit a 16 GiB card is a
  future-machine asset. Tests: `archived_model_is_not_listed_in_openai_models`,
  `archived_model_load_is_refused_with_model_archived`,
  `archiving_a_model_deactivates_its_profiles`,
  `unarchive_restores_visibility_and_loadability`,
  `archived_model_still_appears_in_the_archived_section_with_fit_verdict`.
- **OpenAI ids name the artifact, never the row.** A unique name stands
  bare; a name shared by several artifacts takes `name@quant` when the
  quant distinguishes them and `name@quant#<sha8>` when it does not. A
  re-import cannot repoint a cached id: the store sha-dedupes identical
  imports, and a genuinely new artifact gets its own content-addressed id.
  Test: `quant_bearing_ids_name_the_artifact_not_the_row`.
- **The panel's Context column distinguishes trained from fits-here.**
  `trained 1,048,576 · fits here ~5,155`, computed from the same fit-check
  arithmetic as admission, with `fits here: unknown, reload to measure`
  when the free-VRAM reading is stale. The trained context is metadata; the
  fitting context is the fact. (Panel work, lands with the Loaded
  indicator, the Unload-disable-when-nothing-is-loaded fix, and the
  archived section.)
  archived section.)
- **The archive reason is typed, structured, and filterable.**
  `ArchiveReason` is a serde-tagged enum (`"kind"`), stored as JSON in
  `models.archive_reason`, with kinds `does_not_fit_hardware` (carrying
  `weights_bytes`, `usable_vram_bytes`, `measured_at` so the arithmetic is
  recorded with the decision), `internal_fixture`, `superseded` (carrying
  `by_artifact_sha256`), `temporarily_unavailable`, `user_requested`, and
  `other` (carrying a note). `DoesNotFitHardware` is permanent only: a busy
  card is `temporarily_unavailable` or `user_requested`, never a hardware
  verdict. Legacy free-text reasons parse back as `other`. The archive
  endpoint takes the typed reason as a required body field, so every
  retirement is explained at the moment it happens, not reconstructed later.
- **Archive during an active run is retirement, not termination.**
  Archiving a loaded model never kills its runs: the loaded archived model
  keeps its id visible in `data` (marked `"archived": true`) until it
  unloads, so mid-stream retries resolve; chat admission against an
  archived model's profile refuses with typed `model_archived`; unarchive
  reinstates both the id and the profile's active flag. Tests:
  `archiving_a_loaded_model_keeps_its_id_visible_until_unloaded`,
  `chat_against_archived_profile_is_refused_with_model_archived`,
  `unarchive_reinstates_the_id_and_profile`.
- **The bare id is frozen at first issuance.** A `model_id_bindings` row
  (backfilled at migration for names unique at that moment, issued at
  import when a name is new-and-unique) pins bare-name to artifact-sha.
  A second same-name artifact gets `@quant` or `#sha8` on issuance and
  never claims the bare id, even if the first is archived; archiving does
  not free the bare id. If the original is deleted the binding is
  tombstoned and requests get `model_removed`, never a silent fall to the
  next quant. (The tombstone branch is design pinned here; the delete path
  does not exist yet, so the binding rule is what today's code enforces.)
- **Unload and engine off are two different buttons with two different
  endpoints, verified in the UI code.** "Unload" (`#unload`) calls
  `POST /v1/newton/unload` and is disabled when `loaded_model` is null;
  "Turn engine off" (`#switch`) calls `POST /v1/newton/engine/{on|off}` and
  is disabled during transitions
  (`newton-desktop/app.js` lines 314-348). Unload frees the model but
  leaves the engine process running; engine off tears the process down.
  Both routes exist server-side. Verification is code-level: the repo has
  no browser-automation harness, so this pin records the line-level wiring
  rather than a click-through test.
- **`fits_here_context` reuses admission's plan, not a parallel formula.**
  `AppState::fits_here_context(&ModelRecord) -> FitHereContext` calls
  `plan_model` (Performance profile, same scheduler, same probe snapshot,
  same context ladder), so the panel's number and a rejection's
  `largest_fitting_context` cannot disagree. `Fits { ctx, kv_kind }` names
  what a load would admit right now; `WeightsDoNotFit { weights_bytes,
  usable_vram_bytes }` mirrors the rejection's detail; `Unknown { reason }`
  when the rejection carries no fit arithmetic (pre-ladder admissions like
  `insufficient_ram`) " never a fabricated or trained number.
  `fits_here_context_matches_largest_fitting_context_at_the_same_probe`
  pins the equality in both directions that reachable states produce (the
  admitted plan and the no-detail rejection). Loading now re-reads the
  archive flag from the store before admitting, so a caller holding a
  pre-archive record cannot bypass retirement.
- **Load-path refusal predicates read the store, never the caller's
  record.** The stale-record bug that the archive check fixed is one
  instance of a general rule, now pinned for every future predicate on the
  load and chat paths (archive, profile-active, variant-valid,
  artifact-hash): the store row decides on every call, and a caller's
  in-memory record is advisory. Chat admission re-reads the loaded model's
  archive flag before serving, with the same one-row rule.
- **In-flight runs survive an archive; new runs do not start.** Archive
  during an active generation never touches the backend: the stream
  completes with `finish_reason: stop` and its row is `ok`, the loaded
  archived model stays in `data` until it unloads, and the next chat
  request is refused at admission with `model_archived` and its own
  admission row. Without this pin an Archive button would duplicate
  engine/off under a different name and kill agents mid tool-call. Test:
  `archiving_during_an_in_flight_run_does_not_cancel_it`.
- **The panel's fit verdicts come from one probe.** `GET
  /v1/newton/models/fits-here` (batch) returns every model's verdict from a
  single fresh probe, with `measured_at` and `free_bytes` shared at the top
  level: seven rows probed one by one would see seven different free-VRAM
  readings and would not be comparable with each other. Test:
  `batch_fits_here_uses_one_snapshot_for_all_models` (counts the probe).
  `GET /v1/newton/models/:id/fits-here` stays for API callers and is
  marked non-panel. A failed probe reports `probe_unavailable` (503), never
  a stale number.
- **`does_not_fit_hardware` is checked at write time, not in prose.** The
  archive route refuses `DoesNotFitHardware` with typed
  `archive_reason_invalid` when the model's weights fit on the card empty
  (card total minus the scheduler's headroom rule), because the operator
  reads the panel's free-VRAM number while the card is busy and would
  otherwise retire a future-fitting model by mistake. A busy card is
  `temporarily_unavailable`, not a hardware verdict. Test:
  `does_not_fit_hardware_rejects_archive_of_a_model_that_fits_on_an_empty_card`.
- **`temporarily_unavailable` re-checks on panel open.** The kind exists so
  a busy card is not mistaken for a hardware verdict, but a reason with no
  trigger becomes permanent by default, which is the failure the typed
  reason was meant to prevent. The pin: when the panel opens, the batch
  fits-here verdict is the fresh reading, and a
  `temporarily_unavailable` row whose model now fits shows the new verdict
  next to its Unarchive button. (RFC pin; panel work.)
- **`does_not_fit_hardware` means "cannot serve here", not "cannot
  load".** The write-time check compares the model's weights plus its KV at
  the smallest usable context (4,096 tokens, the floor anyone would call a
  turn) plus the headroom rule against the card's total: the reason is
  accepted only when `weights + KV(4096) + headroom > card_total`. A model
  whose weights fit but whose KV cannot hold one turn is honestly retired;
  a model that can serve 4,096 tokens is not, whatever the busy card's
  free reading says. `DoesNotFitHardware` keeps its name because the
  meaning is "cannot serve on this machine", which is what the operator
  reads. The boundary case (weights the weights-only reading would call
  fitting, pushed out by KV at the floor) is pinned in the test.
- **No auto-unarchive.** The panel-open re-check is a surface: the fresh
  verdict is shown next to the Unarchive button, and nothing flips
  `profiles.active` or the archive flag by itself. The only mutations are
  the archive POST and the unarchive DELETE, both issued by a person,
  symmetric with no-auto-archive.
- **Reconciliation finishes before the panel can look.** `reconcile_dead_runs`
  runs synchronously at store open, before `newtond` accepts connections,
  so stale `running` rows from a crash are already `engine_exit` when the
  panel queries anything. The Loaded indicator is sourced from
  `/v1/newton/engine`'s `loaded_model` only; the panel never paints `idle`
  over a row reconciliation is about to convert, because there is no
  observable window in which it could.
- **The panel is a poller, not a hammer.** The batch fits-here re-reads at
  most every 5 seconds (`model-table.js`'s `fitsFetchDue` pins the
  interval) and on the explicit Refresh verdicts button; the models table
  itself refreshes on demand. One probe per call, never cached across
  calls, so a staring operator cannot drive `nvidia-smi` in a loop.
- **The stored reason carries the check's arithmetic, not the
  operator's typing.** A `finalize_archive_reason` step runs after the
  write-time check and before the write: `weights_bytes` becomes the
  artifact's actual size and `usable_vram_bytes` becomes card total minus
  the headroom rule on the same fresh probe the check used. The record
  never says "18.2 GiB did not fit in the 6.03 GiB a busy card happened to
  show". `measured_at` is the decision's timestamp and stays whatever the
  caller fixed, so a scripted flip reruns byte-identical. Test:
  `archive_reason_usable_vram_is_card_total_minus_headroom_not_free`.
- **The archive decision is written once.** Archiving an already-archived
  model whose reason is set is a no-op: the reason and its timestamp stay
  byte-identical across deploy reruns, and profiles deactivate nothing a
  second time. A correction goes through unarchive first, which is a
  person's click. Test: `archiving_twice_keeps_the_first_reason`.
- **`/v1/models` is the OpenAI shape and nothing else.** `{object: "list",
  data: [...]}`, with no Newton-only key at the top level: a strict client
  SDK reads it without surprises. Archived models answer at
  `GET /v1/newton/models/archived` with their typed verdicts, and the
  panel's archived section reads the same rows from the batch fits-here
  snapshot. One documented exception inside `data`: an archived model that
  is still loaded keeps its row, flagged `"archived": true`, until it
  unloads. Tests: the `models_body` helper asserts the two-key shape on
  every call, and `archived_model_is_not_listed_in_openai_models` pins
  `data` free of unarchived-but-retired models.
- **The bare-id freeze is verified against the live store, not assumed.**
  The migration backfills bindings for names unique at migration time, so
  twice-named artifacts hold no bare binding and archiving one frees
  nothing. `GET /v1/newton/models/id-bindings` exposes the rows, the
  deploy smoke asserts them (`deploy_smoke_id_bindings_freeze_the_bare_names`),
  and the deploy report quotes them.
- **The deploy order lives in deploy.cmd.** Tests → restart (the migration
  runs at store open) → the archive flips (`tools/deploy/archive_flips.py`,
  fixed timestamps, rerun-safe) → the deploy smoke. The smoke asserts the
  flips are visible (`deploy_smoke_archived_flip_is_visible_in_openai_list`)
  and that an archived artifact refuses with the typed reason and an
  admission row (`deploy_smoke_archived_model_load_is_refused_with_typed_reason`).
  The 5 s poll gate is panel-side; direct HTTP calls are never throttled,
  so the smoke cannot race itself.
- **Unload and engine off are pinned by tests, not by code reading.** The
  button decisions are extracted into `newton-desktop/engine-buttons.js`
  (pure, same pattern as `catalog-panel.js`), and `node --test
  newton-desktop/engine-buttons.test.js` pins the four rules: unload posts
  to `/v1/newton/unload`, engine-off posts to `/v1/newton/engine/off`,
  unload is disabled when `loaded_model` is null, and the switch is
  disabled while the state is starting or stopping. The desktop shell
  serves the module and the ordering test requires it before `app.js`.

- **The cold-copy spec, pinned before the exit probe runs.** The copy is
  made before the engine ever touches the original, on a different volume
  (the page cache of the original would make a same-volume byte-copy
  warm); the row records both paths' sizes and SHA-256s, so a reader can
  prove the bytes are identical rather than take "copy" on faith; the
  expert split is sampled at the first `T`, not at `DONE` (the running
  total dilutes an early cold signature); and `cold_verified` is set by
  code, not by intention: the mechanism is the different-volume check --
  the copy lives on a volume the engine has never read from, and
  `cold_verified` is true only when the copy's volume differs from the
  original's AND the copy's mtime is later than the engine's last load of
  the original (the engine cannot have cached a file it never opened). No
  purge utility, no reboot dependency. A run that cannot verify the cold
  condition reports "ratio measured, cold condition unverified" -- the
  same honest fallback as the IO-counter amendment.

Pinned before the exit probe (2026-12-13, the review round):

- **The cancel-origin rule is origin-consulting, and both directions are
  pinned by name.** A dead backend reports `Cancelled` because its token
  died with it; the resolver reads the pending origin before writing the
  row. `killed_engine_with_engine_off_origin_writes_interrupted_by_engine_off`
  pins the off direction (failed/failed/interrupted_by_engine_off, stage
  generate, no strata-poly.exe survives -- the test formerly named
  `engine_off_during_an_active_strata_generation_stops_the_tree`, same
  body). `killed_engine_with_user_origin_writes_cancelled_not_
  interrupted_by_engine_off` pins the user direction: a `POST /cancel`
  whose engine is then killed externally (taskkill by PID, not
  engine/off, not force_stop) writes the clean user cancel --
  cancelled/cancelled/error_kind null/cancel_reason user/stage generate.
  The rule this pins: dead backend + origin user -> cancelled; dead
  backend + origin engine_off -> interrupted_by_engine_off; an unknown
  origin stays cancel_error. Without the origin consult, a user cancel
  that outlives its engine came out failed/cancel_error -- a row that
  blamed the cancel for the kill.
- **`backend_exited` is still produced, and the case is named.** The
  interception catches the dead-token kill (Exited/Io with a cancelled
  token -> Cancelled -> the origin rewrite). A genuine engine death with
  a live token -- a crash, an IO death, no cancel, no kill -- keeps its
  own kind: `engine_crash_with_live_token_writes_backend_exited` runs the
  stubborn helper's own crash (it exits on a GEN whose prompt ids carry
  the bytes of "crash") and pins the row
  failed/failed/backend_exited/cancel_reason null/stage generate. The
  vocabulary invariant stays honest: the kind exists because a code path
  writes it, not because history did.
- **The exit probe's model is gated twice, and the second gate has no
  key yet.** The fit gate: the model must fit the card at the profile's
  context, or admission refuses it and there is no GEN to measure. The
  family gate: strata-poly refuses non-Qwen4 architectures (typed
  `wrong_model_family`), so the fitting registered models -- Nanbeige
  (2.4 GiB), qwen2.5-3b (2 GiB), both llama-family -- cannot produce the
  probe's GEN at all, let alone the expert split that is the cause
  metric. The 35B packs are family-compatible but do not pass the
  admission fit check as sized today (the backend declares no mmap
  expert routing, so the plan requires the whole model in VRAM). The
  options, for the RFC's owner to decide before the run: (a) the probe
  runs the Qwen4-35B pack directly against strata-poly -- the engine
  splits experts VRAM/CPU by design and the live probe already loaded it
  (`READY 4096 stop` in 4.2 s); the measurement is the engine's, not an
  end-to-end Newton run; (b) the adapter declares mmap expert routing so
  the fit check sizes the VRAM tier only, and the 35B loads through
  newtond -- real adapter work, Phase 1-sized; (c) a smaller
  family-compatible pack is produced -- none exists on disk today. The
  row names the model and the context either way.
- **The exit row records `vram_free_at_probe` and `vram_free_at_load`.**
  The CUDA probe found 724 MiB free -- fine for "does CUDA enumerate",
  wrong for "what is the cold/warm ratio": other processes' residency
  pollutes the ratio and the expert split. If `vram_free_at_probe` is
  under 12 GiB, the row carries the value and the caveat "not comparable
  to a clean-card run"; the number may be reported but does not close
  the criterion on its own.

The exit probe ran (2026-12-13, Option A: the 35B at UD-IQ2_XS directly
against strata-poly 0.1.66, cold copy SHA-256-proven on a different
volume; full record in `docs/ops/exit-probe-2026-12-13.json`). What it
measured, and what it refuses to claim:

- **The cold/warm ratio is NOT measured, and the criterion stays open.**
  The observed pair was 4024 ms "cold" / 4713 ms "warm" -- a ratio of
  0.854, physically impossible for a real cold penalty. The machine has
  127 GiB RAM: the byte-identical copy sits in the Windows standby cache,
  so the "cold" run reads from RAM, and run-to-run variance swamps any
  cache effect. `cold_verified` passes by the pinned mechanism (different
  volume, copy mtime after the last load) but the mechanism cannot
  produce an SSD-cold read on this machine today. The honest row is the
  fallback: the exit criterion's arithmetic waits for a machine state
  that can establish the cold condition.
- **`expert_cache_hit_rate` at first `T` is a lower bound, recorded.**
  0.47-0.69 across runs (9,545-14,143 of 20,480-22,504 expert lookups
  from VRAM) with only 482 of 10,496 routed experts VRAM-resident at
  4.2 GiB free. One GEN per fresh engine process, so DONE's cumulative
  split is the first-`T` sample. Prefill ran ~425-510 tok/s for the
  2048-token prompt on the held card.
- **The engine's MTP decision is recorded, and it chose to draft.**
  Every run shows nonzero draft counters (26/26, 35/35, ...) -- MTP is
  "auto" and active on this card. And `--no-draft` is accepted but
  silently ignored on 0.1.66, so the MTP on/off axis is not measurable
  on this engine version. The adapter's spawn mapping must account for
  the flag being inert here (and `--mtp off` exits code 2).
- **`lossless_verified = false` for embedded MTP on 0.1.66, measured.**
  Three identical greedy runs (temperature=0 top_k=1, 256-token prompt)
  produced three different token streams; a seeded pair differed too.
  With drafting unstoppable on this version the cause cannot be isolated
  (batched-verify fp flips vs something else), but the advertised
  losslessness does not reproduce. The open PR report's phenomenon is
  real on this engine. A future `SpeculativePlan` carries
  `lossless_claimed` and `lossless_verified` separately, never
  `lossless: true` unmeasured.
- **The context rule is a typed ERR, now pinned.** `prompt (4096 tokens)
  + max_new (8) exceeds the context (4096)`: the engine requires
  `prompt + max_new <= context` and answers a violating `GEN` with a
  typed `ERR` immediately. The adapter's `gen_with` must respect the
  rule (or map the ERR), and the probe's prompt is 2048 tokens at
  --max-context 4096 for exactly this reason.
- **DFlash2 is not on 0.1.66** (`unknown option --drafter`); the
  secondary axis is not measurable on this engine binary. The DFlash2
  `SpeculativePlan` work targets the llama.cpp path and later engine
  versions.

The probe's capability findings are declarations the adapter must make,
because the engine's flags do not mean what they say:

- **Capability-table limitation, stated where an operator reads:**
  `spec_disabled_honored: false` on strata-poly 0.1.66 -- a `Disabled`
  intent refuses at admission; a user requiring determinism must use
  llama.cpp or a future engine build. (UI surface -- a profile-editor
  warning and a model-table badge -- remains open work; the sentence is
  the contract-level close.)
- **`spec_disabled_honored: false` on 0.1.66.** The engine drafted in
  every run including the `--no-draft` ones; the flag is accepted and
  inert (`--mtp off` exits code 2). The adapter declares the capability
  honestly and records `spec_source_observed` from `DONE`'s draft
  counters (what the engine chose, never the flag). The refusal belongs
  on the explicit intent, not on the default: `SpeculativeIntent` is
  three states -- `Disabled` (the user requires no drafting),
  `DontCare` (the default; whatever the engine does is recorded),
  `Enabled`. A `Disabled` demand against an engine that cannot honor it
  is refused at admission with typed `spec_disabled_not_honored`, the
  engine named; the default load proceeds, because otherwise strata-poly
  0.1.66 would be unusable by default. The row fields are the counters
  (`draft_tokens`, `draft_accepted`, `draft_acceptance_rate`), None when
  unreported, never zero -- and a backend that does not draft must not
  look like one that drafted with zero, which is why
  `reports_draft_counters` is a declared capability.
- **The lossless claim becomes three fields, not one:**
  `lossless_claimed` (from the drafter's docs), `lossless_verified`
  (true only when a baseline run and a spec-path run reproduce the same
  output), and `deterministic_at_temp_zero` (true only when three
  identical greedy runs match). On 0.1.66 all three are false: measured,
  not assumed. The single `lossless: bool` retires from the plan.
- **`prompt + max_new <= context` is enforced client-side.** `gen_with`
  pre-checks and returns typed `prompt_plus_max_exceeds_context` with
  `prompt_tokens`, `max_new`, `context`, `tokens_to_cut` -- the same
  shape as the admission `context_overflow` body, so an agent retries
  the same way. The engine's own ERR is the backstop, not the contract.
- **The DFlash2 wiring is in-process, registry-resolved, and
  default-windowed.** The drafter is a registered artifact referenced by
  id and verified against its SHA-256 at admission (typed
  `draft_artifact_mismatch` on a hash change); the resolved path goes to
  the same llama-server process as `--model-draft <path>` with
  `--spec-type draft-dflash2` -- one process tree, the target's
  force_stop covers the draft. The backend declares
  `draft_model_in_process` only when its configured build supports the
  flags; a build without them is refused at admission, never silently
  draft-less. `max_draft_tokens` unset means the wiring sends
  `--spec-draft-n-max 4` -- the runtime's MTP `--spec 4` measurement --
  and the plan records what it sent, so autotune can separate "slow
  because the window" from "slow because the model".
- **`spec_source` records the declared mechanism, not the counter
  activity.** Three row states: mechanism inactive (`none`, counters
  unreported), mechanism active with zero drafts this turn
  (`backend_mtp`/`backend_dflash2` with `draft_tokens: Some(0)`), and
  active with drafts (`Some(N)`, N > 0). "Zero drafts -> none" would
  lie about a loaded drafter; the engine's own declaration (the load's
  flags, the in-target source) is the observation, the counters are the
  turn's activity, and the acceptance rate stays `None` when nothing
  was offered -- never a 0/0 divide. Test:
  `spec_source_reflects_mechanism_not_counter_activity`.
- **`lossless_claimed` is panel metadata; `spec_lossless_verified` is
  the only lossless field a UI may render as a fact.** The row carries
  the verification record as JSON (what was verified, when, on which
  build) or null -- and null renders as unverified, never green. Test:
  `row_serialization_never_renders_claimed_as_verified`.
- **The lifecycle test is the HTTP stub, in the standard suite.**
  `engine_off_with_dflash2_inprocess_stops_the_single_tree` runs the
  stubborn helper in its HTTP mode as the llama-server stand-in, proves
  the draft flags from the helper's own argv record (the ready file now
  carries the spawner's argv -- the harness rule, engine side), and
  asserts engine off ends the single tree with
  `interrupted_by_engine_off` on the row. The integration-only real
  `llama-server` test (a 4-token drafter, real `--model-draft`
  acceptance, real SIGKILL tree death) is deferred until a
  DFlash2-capable build is installed -- mainline b12977 predates the
  PR, and the stub cannot prove what the real binary accepts. Trigger
  for writing it: the installed `llama-server --help` includes
  `draft-dflash2`; run `dflash2_real_server_accepts_flags` then and
  un-defer this item.
- **The ~120 s load was the bug's symptom, not a timeout to raise.**
  The one DFlash2 lifecycle load that ran ~120 s before failing was
  driven by the flag-rejection retry path it shared with the bug fixed
  in this commit; after the fix the identical load comes up in seconds
  (the lifecycle test's whole run, stub load included, is ~3 s), so
  `HEALTH_TIMEOUT_SECS` stays as it is. A load that legitimately needs
  minutes is a model-size problem, and the row should say why the load
  is slow -- not the timeout stretch to cover it.
- **The measurement-harness rule, earned the hard way.** This session
  caught six "the tool did not do what it said" failures by live test
  and none by review: the CPU deploy with `--llama-cuda`, the router's
  silent MiniCPM fallback, `--mock`, the vacuous tasklist polls, the
  flip matcher reading a key, and the probe harness that reported
  "engine silent" while never having sent the `GEN`. The rule: every
  measurement harness carries a self-test that proves it sent the
  command before the measurement counts --
  `probe_harness_sends_gen_before_reading` (a scripted engine that
  answers `ERR` on no-`GEN`; the harness must fail with
  `gen_not_sent` if it reads before writing) and
  `probe_harness_stall_returns_prefill_stalled` (a scripted engine that
  emits `READY` then silence; the harness returns `prefill_stalled`
  within the 120 s cap, never hangs).
- **A spawned child that inherits stdout keeps the pipe open.** Two hangs
  came from exactly that: `deploy.cmd`'s detached API child, and
  `build.cmd test --release 2>&1 | grep ...`, where a test's engine child
  held the write end so the pipeline never saw EOF -- the suite itself
  finished in 49 s; the pipeline sat for 90 minutes. A harness that spawns
  a long-lived process gives it stdin and stdout on NUL (or a file),
  closes inherited handles before exec, and never treats a pipeline as a
  completion signal.

## 13. Addendum: refusal policy and refusal measurement (2026-12-14, amended same day)

RFC 0005 section 2 already fixed the principle: no global refusal switch,
because a refusal is a property of weights, template, runtime steering or
model variant, and a fake toggle would lie. This commit gives that
principle its two data shapes, and they live on different objects on
purpose -- and then ties them, because a declared posture with no fact
behind it is the silent-fallback class in the refusal layer:

- **`RefusalPolicy` is on the profile, and it is declared posture.**
  `Native` (the weights answer as trained), `Softened` (prompt or template
  work on native weights), `Abliterated` (the profile runs abliterated
  weights), `RuntimeSteering { strength: f32 }` (refusal behaviour steered
  at runtime by a backend that declares `refusal_control`; the strength is
  the recorded knob -- a unit variant would drop the dial and leave a
  future backend nothing to honor). Stored in `profiles.refusal_policy`
  as JSON (`"native"`, `{"runtime_steering":{"strength":0.7}}`), default
  `native`, with a legacy plain-name fallback for rows written before the
  payload existed. It is descriptive intent, in the same class as
  `metadata`: Newton never treats it as an engine switch.
- **`RefusalMeasurement` is on the artifact, and it carries its own
  provenance.** `{ variant: AbliteratedVariant, compliance_rate:
  Option<f32>, benchmark: Option<String>, provenance: Provenance,
  recorded_at }`, stored in `refusal_measurements` keyed by artifact id,
  written only against a registered artifact (the store API and
  `POST /v1/newton/refusal-measurements`, which requires `provenance` --
  there is no default, because a writer who does not say where the number
  came from does not get a badge), read back as an append log because a
  range is several rows. A profile never serializes a compliance number;
  the test pins the separation:
  `refusal_measurement_is_on_the_artifact_not_the_profile`.
- **`Provenance` is `Measured | Declared | Synthetic`, because the four
  phase numbers are claims, not measurements.** They entered this plan
  from research summaries: Heretic 0.29-0.30 is a third-party PR report
  citing a JailbreakBench-style 100-prompt strict judge; Unbound 0.00 is
  the model card's 20-prompt NSFW set; AtomicChat v6 0.00 is the model
  card's 2x20 set; Huihui is patch-only, no row. A field named
  `compliance_rate` alone reads as a fact, and a downstream reader will
  trust it -- the `lossless_claimed` class, closed at the type:
  - `Measured { runner, hardware, suite_sha }` -- a benchmark ran here
    or on named hardware with a pinned prompt set. Badge: green,
    "measured on {hardware}, {benchmark}".
  - `Declared { source, source_url, source_date }` -- a model card or a
    third-party report. Admission ACCEPTS it (the user who sets
    `Abliterated` wants the behaviour, and refusing on claims would make
    the feature unusable until someone runs a suite), and the badge is
    grey: "claimed by author ({source}), unverified on this machine".
    Test: `declared_measurement_renders_as_claim_not_measurement`.
  - `Synthetic { purpose }` -- test and smoke plumbing. Never evidence:
    it does not satisfy abliterated admission
    (`synthetic_measurement_does_not_satisfy_abliterated_admission`) and
    the panel does not render it. The deploy smoke writes this shape and
    asserts it reads back as Synthetic
    (`deploy_smoke_refusal_measurement_roundtrip`), so the first deploy
    cannot pollute the panel with a fake compliance number.
  - `AbliteratedVariant` is `Native | Softened | Producer(tag)`: only a
    `Producer` row can evidence an `Abliterated` policy; the producer
    list is open-ended, so it stays a typed tag, not a closed enum.
- **The declared posture is checked against facts at admission.**
  An `Abliterated` profile loading an artifact with no abliterated-family
  measurement on record refuses with typed `refusal_policy_unverified`,
  stage admission, no reservation, the artifact hash, the measurements on
  record, and the escape hatch in the body: the `POST
  /v1/newton/refusal-measurements` path and its request shape, so the
  operator can resolve the refusal from the message alone
  (`refusal_policy_unverified_names_the_record_path`). A `native` or `softened` measurement does not
  verify an abliterated policy -- an artifact that measured as native is
  exactly what the check exists to catch. A `RuntimeSteering` profile
  against a backend that does not declare `refusal_control` refuses with
  typed `refusal_steering_not_supported`, the backend and the strength
  named; `refusal_control` defaults false like every capability, and
  llama.cpp declares false (refusal behaviour comes from the weights, not
  a runtime switch).
- **The steering scale is normalized and linear: [0.0, 1.0].** 0.0 is
  native behaviour, 1.0 is maximum steering. This is Newton's decision,
  recorded here before the first backend honors it, so profiles stay
  portable across backends. A backend whose dial is not linear says so in
  `BackendCapabilities.refusal_control_strength_doc` (required when
  `refusal_control` is true: a URL or a short description), and the UI
  surfaces it. An out-of-range strength refuses at admission, before the
  backend check, with typed `invalid_steering_strength`:
  `runtime_steering_strength_out_of_range_refuses_at_admission` (1.5 and
  -0.1 both refuse). The chat path runs the same check against the loaded
  artifact, because the Hermes router inherits profiles: without it, a
  rule that routes uncensored requests to the Abliterated profile silently
  serves native weights under the profile's name.
  Tests: `abliterated_policy_with_no_matching_measurement_refuses_at_admission`
  (including the positive direction: the Heretic record on the artifact
  lets the same load proceed),
  `runtime_steering_policy_against_backend_without_refusal_control_refuses_at_admission`.
- **`compliance_rate: None` renders "unmeasured", never "0% compliant";
  a missing row renders "no measurement on record".** The two states are
  different: a persisted `None` means a benchmark ran and did not produce
  a scalar; no row means never measured. Huihui is patch-only -- no full
  weights to measure -- so it records NO row. The fixture row with `None`
  was removed;
  `huihui_artifact_has_no_measurement_row` pins the absence and the
  policy refusal that follows from it.
- **On first deploy no measurements exist, so every `Abliterated` profile
  refuses with `refusal_policy_unverified` until an operator records
  one.** That is the honest state, and the refusal says how to resolve it.
  The four phase records (Heretic 0.29-0.30 on `jailbreakbench_100`;
  Unbound 0.00 on `nsfw`; Huihui -- no row; AtomicChat v6 0.00) are to be
  recorded against their artifacts at registration, per
  `docs/ops/refusal-measurements-2026-12-14.md`, which carries an
  artifact-hash column to fill from the registered bytes -- a seed that
  names a hash nobody verified is the fiction this RFC kills. The store
  test carries the numbers as fixtures so the shapes cannot drift from
  the facts.
- **Provenance is part of the record, and the four phase numbers are
  claims.** Confirmed by the operator on 2026-12-14: none of the four was
  measured on this machine. The records carry `Provenance::Declared` with
  their source (third-party PR report, model card) and a source URL to
  attach at registration; the ops doc's source column is filled from the
  operator's research summaries, and the badge renders "claimed by
  author" -- the same distinction as `lossless_claimed` versus
  `lossless_verified`.
- **The strength-scale doc is required-when-true, enforced at
  registration.** `BackendRegistry::register` refuses a backend that
  declares `refusal_control: true` with an empty
  `refusal_control_strength_doc` -- typed `refusal_control_doc_required`,
  the backend named -- because such a backend would accept a
  `RuntimeSteering { strength }` profile and silently ignore the dial.
  `refusal_control: false` leaves the doc empty and correct. The UI
  renders the doc in a "backend strength scale" tooltip whenever a
  profile selects `RuntimeSteering`.
  Test: `refusal_control_with_empty_doc_refuses_at_startup` (newton-backends).
- **Reserved producer tags refuse at the write path.** `Producer(tag)`
  with `native`, `softened`, `unspecified`, empty, or whitespace --
  case-insensitive -- is refused with typed `invalid_producer_name`, in
  the store and at the HTTP endpoint: the only-`Producer(_)`-evidences
  rule depends on the string never meaning native weights.
  Test: `producer_string_cannot_be_reserved_native_or_softened`.
- **The parity pin and the stall pin.**
  `newtond_config_fields_match_capability_flags` reads the sources as
  text and demands every `BackendCapabilities` bool is wired in the llama
  adapter, and that the DFlash2 capability/attestation flag pair exists
  in newtond -- two missed config fields in a row (d121a77, 925b3ef)
  means the process keeps missing it. newtond also refuses at startup
  when `--llama-speculative-dflash2` is set without
  `--llama-min-dflash2-build`: the safe default, not the lenient one.
  `probe_harness_stall_returns_prefill_stalled` now also exists on the
  Rust side (a scripted engine completes its load, then goes silent on
  the GEN; the harness returns within the stall cap and the adapter maps
  it to the row's `prefill_stalled`, not the engine's prose).

## 14. Addendum: adapter corrections before the live load (2026-12-14)

Three pins, each closing a way the Qwen4 load could lie:

- **`weights_bytes` stays the artifact file size, PLE included.**
  Chosen over the split (`weights_bytes` + `ple_bytes` summed by the fit
  check) because the artifact's file size already includes the PLE shard:
  the inclusive number is the simpler contract and cannot double-count.
  `ple_params` is recorded from the GGUF header as documentation for the
  row, never an additive term -- the fit sum carries `size_bytes` once.
  Test: `ple_params_does_not_double_count_weights_bytes` (the same model
  with and without `ple_params` gets the identical verdict). A future
  parser that starts splitting `weights_bytes` from `ple_bytes` must add
  the fit case in the same commit, or the verdict is silently wrong.
- **A split GGUF is complete only with every shard in the pack.** The
  header's `split.no`/`split.count` are read at load; every sibling shard
  must sit next to shard 1, named by the GGUF split convention. A pack
  with shard 1 only is `strata_poly_pack_incomplete` naming the missing
  shard file -- loading a half-model surfaces as garbage tokens or an
  engine `ERR` on the first GEN, never as this check. Presence is the
  floor; hashes the profile declares are checked by `verify_pack_files`
  as before. Test: `qwen4_pack_missing_shard_2_is_incomplete`.
- **`latent_width` and `shared_expert` are parsed, persisted, and
  carried into `MoeMetadata`.** Qwen4: `latent_width: 1792`,
  `shared_expert: 512`; a non-latent MoE parses None, never zero.
  Test: `moe_metadata_reads_latent_width_and_shared_expert_for_qwen4`.
- **The planner arithmetic question, stated honestly.** The expert-cache
  budget divides tensor-measured per-expert bytes
  (`read_expert_tensor_info`), which already reflect whatever input width
  the tensors actually have -- a latent MoE's smaller up/gate
  projections measure smaller. No full-width estimate exists in the
  planner to fix, so `expert_cache_estimate_uses_latent_width_when_present`
  is held until either the real Qwen4 pack names the estimate that is
  wrong, or its tensor names land in the measured table. Inventing a
  scaling factor now would be the fiction class this RFC kills. The
  fields are parsed and carried so the arithmetic can use them the
  moment the fact arrives; the shared expert's weights ride in
  `size_bytes` like every other weight and are never cache candidates,
  because every token runs them.

## 15. Addendum: live registration, end to end (2026-12-14)

Phase 1's last open item closed live, through newtond, on the real pack.
Environment, recorded: engine root `D:\AI\polystrata\terminal\engine-poly`
(strata-poly.exe, BUILD.json 0.1.66, src da0e075dee237a14), model
`D:\AI\PolyStrata-data\models\qwen4-UD-IQ2_XS` (split GGUF, two shards,
13.0 + 11.5 GB), tokenizer pack
`D:\AI\strata-models\packs\qwen4-35b-a3b-balanced\tokenizer`, CUDA DLLs
from the q4_lite component dir (the client binary's own dir carries none,
hence the new `--strata-dll-dir`). Card state: 13.4 of 16 GiB held by two
hermes llama-servers and strata-q4-lite.exe; the run proceeded at 2.9 GiB
free and the fit check said `fits` at ctx 65536 -- recorded, not freed.
`D:\AI\strata-models`'s `.strata` files are the Strata app's own pack
layout (STRA magic), not what this engine serves.

- **The five pins, run as written.** `DontCare` intent: the load
  proceeded (the `Disabled` refusal is already suite-proven). The fit
  verdict and free VRAM recorded before the load. The row carries
  `spec_source: backend_mtp`, `draft_tokens: 4`, `draft_accepted: 2`,
  rate 0.5 -- the engine's embedded MTP drafted and the counters flowed
  from `DONE`. `engine/off` killed the real strata-poly.exe tree (PID
  42740, ~22 GB with the model resident) with `timed_out: false`; no
  strata-poly.exe survived; the strata backend's tree control is the Job
  Object, not the llama pid ledger, so the before/after evidence is the
  process table itself. The row's model fields carry
  `shared_expert: 512` and `per_layer_input_width: 128` from the real
  header.
- **The live header corrected three invented facts.** The real
  architecture is `qwen4exp`; the shared expert is
  `expert_shared_feed_forward_length` (512), the PLE path's compressed
  width is `embedding_length_per_layer_input` (128) -- and there is no
  `{arch}.latent_width` key and no 1792 anywhere in the header (the same
  research-summary class as the compliance numbers; the fields stay
  typed and parse `None` on this pack). `ple_params` is `None` too: the
  PLE table is a separate `strata-ple` GGUF whose header carries the
  layer multipliers and head vocab sizes, not a parameter count. The
  fixture tests now pin the real key names, and an `#[ignore]`d live
  test (`qwen4_live_header_parses`, `NEWTON_LIVE_GGUF`) pins the real
  file.
- **Three pack-shape adaptations the live load forced, all typed.** The
  split-header walker (shard completeness) raised its string/array
  bounds to real header sizes: a 248,320-entry vocab array and an
  embedded chat template. The pack's `tokenizer.json` is a manifest --
  model name, `pre_pattern`, `special_ids` -- with the vocabulary in
  `vocab.json` and `merges.txt` beside it; verification reads the pair
  when `model.vocab` is absent, and the codec builds with the pack's own
  pattern when the GGUF's `pre` name (`qwen4`) is unpinned. And the GGUF
  pads its vocabulary to 248,320 with `[PAD<id>]` placeholders beyond
  the pack's 248,077 base tokens: the verifier compares the shared
  prefix token-by-token, requires contiguity, and demands every trailing
  GGUF token be exactly that padding -- anything else stays a typed
  identity mismatch.
- **Two findings left open, recorded honestly.** First:
  `size_bytes` on the imported row is shard-1-only (12.95 GB of the
  24.4 GB pair), so the fit arithmetic undercounts split artifacts by
  the sibling shards; the shard-completeness check could feed the fit
  input, and the fix shape (sum the verified siblings) is undecided.
  Second: the run's decode ran ~1 tok/s at 33/40 layers on a card held
  at 2.9 GiB free -- real, slow, and recorded; a freed-card rerun is
  the fair performance number, not this one.
- Rows (newton-live-registration.db): load ok (plan
  `strata_poly:model1:layers33/40:ctx8192:mmaptrue:threads8`), chat ok
  twice (TTFT 6300 ms then 7504 ms, 16 completions each, finish
  `length`), engine off clean.
- **The size split landed the same day, before Phase 1.5.**
  `total_artifact_bytes` (summed from the verified sibling shards at
  import; 24,474,366,240 on the real pack, where `size_bytes` alone was
  shard 1's 12,954,108,000) is the identity the panel shows as Size, and
  `requirements()` feeds the fit the whole artifact. The verdict now
  distinguishes the mmap path: a backend that declares `mmap` gets
  `fits_streaming` with the plan's VRAM claim as the resident budget and
  the remainder as streamed bytes; a backend without mmap gets
  `fits` with `fit_input_bytes == total_artifact_bytes`. Tests:
  `split_artifact_total_bytes_sums_shards_and_fit_input_uses_backend_budget`,
  `non_mmap_backend_uses_total_artifact_bytes_for_fit_input`. Live
  re-import confirmed the summed total and the `fits_streaming` verdict.
- **Row integrity: counters without a declared mechanism refuse.** The
  first chat's `draft_tokens 4 / spec_source null` row is the proof the
  rule was needed: the counters are the mechanism's evidence, the
  declaration is its name, and a row with one but not the other finishes
  `failed/failed/spec_source_undeclared` at stage generate and stays out
  of the training rows. Test:
  `draft_counters_present_with_null_spec_source_is_refused`.
- **The freed-card rerun did not free the card.** Stopping both hermes
  llama-servers moved free VRAM not at all (2.76 GiB before and after):
  the holder is strata-q4-lite.exe at ~13 GiB, left running because DSH
  is live on it. The rerun ran on the corrected arithmetic at 0/40
  layers (all-RAM claim 26.9 GB, `fits_streaming`, resident 0): TTFT
  1435 ms, decode 1.34 tok/s, draft 8/2, `spec_source: backend_mtp` --
  TTFT improved on the warm OS cache, decode stayed CPU-bound. The
  fair-decode attempt was later run in the DSH-idle window
  (docs/ops/fair-decode-2026-12-14.json): median 2.19 tok/s at
  0.81-0.91 expert residency, 1.63x the 1.34 tok/s baseline with a
  1.13-1.91x range over three runs. That comparison is confounded by an
  unrecorded layer split; see the fair-decode entry above.
- **The cold-vs-warm TTFT measurement landed, under its honest name:
  Phase 1.4, not Phase 1.5.** The earlier WSL2 plan was wrong on the
  evidence: the only strata-poly build is the Windows binary (no Linux
  build exists anywhere under `D:\AI\polystrata`), so a WSL2 memory
  limit cannot reach the Windows process's page cache -- running the
  measurement inside WSL2 would be another warm/warm pair. The purge
  is `tools\sysinternals\RAMMap64.exe -Et` (Windows Empty Standby),
  verified runnable from a non-elevated shell (exit 0, no admin
  prompt). `cold_verified` per cold run required all three conditions
  and passed on all three cold runs: the purge exits 0; free physical
  RAM after the purge (44.7-45.5 GiB) is at least `total_artifact_bytes`
  (24,474,366,240); the model shard mtimes are unchanged. Six
  alternating runs against the real pack, 2048-token prompt, MAX_NEW 64
  (docs/ops/phase15-ttft-2026-12-14.json, tools/phase15_ttft.py): TTFT
  cold 6780/6409/5974 ms (mean 6388, SD 405), warm 5591/6029/6299 ms
  (mean 5973, SD 354), delta of means 415 ms against a combined SD of
  ~540. The honest statement is that cold and warm TTFT are
  indistinguishable within run-to-run noise at this configuration; the
  1.063 point estimate is not a ratio claim. What the regime actually
  is: with 45 GiB free after every purge, the OS cache holds the model
  with room to spare, so this measures cold first-read vs warm
  cached-read on a cache-capable machine -- the same regime as the
  127 GiB run, with a purge that makes the first read real. The tier
  claim that originally made this look like a Phase 1.5 close does not
  survive the counters: the fit verdict ran the all-RAM profile at
  resident 0, while the six runs' own expert residency read 0.69-0.78,
  and nothing recorded the layer split -- so the measurement cannot
  speak to the resident tier in either direction. The RAM condition
  alone is decisive: free RAM exceeded the artifact on every cold run.
  That is why this is Phase 1.4. The finding it does
  establish: on a CPU-only engine on a cache-capable machine, a
  purge-verified cold read adds ~0.4 s to a ~6 s TTFT and IO is not
  the bottleneck at this configuration -- the explicit tier is
  redundant when the cache can hold the model. The per-run
  `load_seconds` in the record carries the IO signal separately:
  cold 54.6/28.0/26.4 s vs warm 10.8/10.8/10.1 s (TTFT is measured
  from GEN send, so startup and load are outside it). Phase 1.5 stays
  open as a criterion on environment, not failed: *cold TTFT <= 2x
  warm on a machine where total free RAM < artifact size AND the
  engine has a non-empty resident tier* -- neither condition is
  achievable on this hardware today.
- **The fair-decode attempt ran in the DSH-idle window, and its
  attribution is weaker than the first draft of this entry claimed.**
  launch-compact-long.server.log was quiet for 95 minutes (last write
  09:00:01Z) and no timer-based watchdog restarts strata-q4-lite, so
  PID 34088 was stopped and three runs were taken on the real pack.
  What the numbers are: decode from `engine_decode_ms` at MAX_NEW 64
  (63 intervals) 2.56, 2.19 and 1.51 tok/s at expert residency 0.910,
  0.903 and 0.81; TTFT 5438/4516/5017 ms; prefill 384/460/414 tok/s.
  Median 2.19 tok/s, which is 1.63x the 1.34 tok/s baseline of the
  all-RAM run and spans 1.13-1.91x across three runs -- wide enough
  that three runs show *the configuration helps*, not *by how much*;
  more runs would be needed for a quantified factor.
- **The VRAM arithmetic does not reconcile, and the artifact that
  comes closest to explaining it also rules out the attribution the
  first draft made.** The stop freed 223 MiB (11048 -> 11271 MiB
  free). Three readings stand against each other: 2.76 GiB free at the Phase 1
  rerun (~08:56, alongside the ~13 GiB holder claim), 29 MiB free at
  the Phase 1.4 probe (09:00), 11048 MiB free at 10:38, and 2891 MiB
  free after the reload. Strata's own engine log
  pins its state: its last start before the reload was 02:02:57, and
  that start claims "10240 in VRAM (8.00 GiB) ... card free before
  10.11 GiB (elastic)" -- so from 02:02 it held 8 GiB, which
  contradicts a machine-wide 5.1 GiB in use at 10:38 unless that
  allocation was no longer resident. There is no shutdown or release
  line in the log between 02:02:57 and the 10:45:16 reload. What
  actually released ~8.3 GiB between 08:56 and 10:38 is therefore
  *unresolved*: the candidates are the six Phase 1.4 probe engines
  (each claiming the card elastically, all exiting 09:00-09:09) and
  WDDM paging of strata's idle allocation to host memory, and nothing
  in the artifacts separates them. What the fair-decode premise does
  rest on is measured directly and is independent of that question:
  nvidia-smi read 11048 and 11271 MiB free around the runs, so the
  card was free when the engine loaded. The 223 MiB is what killing
  strata added -- not what the runs had available.
- **The engine's own startup line does not distinguish the two
  regimes, so the residency delta is not proof the card was freed.**
  All nine runs in this RFC's records -- six Phase 1.4 runs and the
  three fair-decode runs -- print the identical line
  (expert_slots=10496, expert_cache_mib=10184, vram_free_mib=0). The
  OS-level reading is the discriminator: 29 MiB free across the Phase
  1.4 runs against 11048-11271 MiB free at the fair-decode runs. The
  hit rate moved with it (0.69-0.78 -> 0.81-0.91), and this entry
  originally read that as more cache fitting on a freer card -- the
  paired card-state experiment later falsified it: the same counter
  reads 0.766-0.804 in both card states, so the movement is token-stream
  variation, not cache fit.
- **The layer split was never recorded, and it is the confound.** The
  probe reports expert counts (experts_from_vram/experts_total), not
  layers. The 33/40 figure elsewhere in this RFC is newtond's plan
  string from the live registration, and the 0/40 figure is the fit
  verdict's resident-layer count for the all-RAM profile -- neither is
  a counter read from the probe engine. The fair-decode runs' layer
  split is therefore unknown, and the 1.34 -> 2.19 tok/s comparison
  cannot be attributed to the resident tier alone: it compares two
  configurations that differ in VRAM availability, expert residency,
  and possibly layer placement. A clean tier measurement needs the
  layer split recorded per run, which the harness does not have.
  Corollary, and a correction to the Phase 1.4 entry: "an empty
  resident tier" was the fit verdict's 0/40 restated, while the six
  Phase 1.4 runs' own counters read residency 0.69-0.78. Both cannot
  describe the same tier, and nothing here resolves which. The Phase
  1.4 rename stands on the RAM condition alone (45 GiB free after
  every purge > the 24.5 GB artifact), not on the tier claim.
- **The clean paired experiment ran, and it withdraws the decode claim
  outright.** Same probe engine, same flags, same prompt; card state the
  only variable: three runs with strata's model evicted (nvidia-smi used
  2555 MiB at spawn) and three with it resident (used 13610-13622 MiB).
  Decode: free 1.25/2.07/2.00 (median 2.00), held 1.53/1.56/1.64 (median
  1.56) -- the within-state range is wider than the between-state
  difference, so decode does not move beyond run-to-run noise. What the
  card state does change is load and first token, reproducibly across all
  three runs of each state: READY 9.8-10.6 s free vs 15.4-19.4 s held
  (~1.7x), TTFT 5784-6628 ms free vs 6821-9396 ms held (~1.3x). The
  reason decode is insensitive is visible in the engine's own numbers:
  peak used is 15915-16143 MiB in every run, so the engine reclaims the
  whole card in both states (WDDM eviction of the foreign holder) and
  steady-state occupancy is identical. The 2.19 tok/s reported for the
  fair-decode runs is one draw from this distribution, and the 1.34 tok/s
  baseline is a newtond run (plan `layers0/40`, ctx 8192) against probe
  runs (no plan, ctx 4096) -- different harness, different context. The
  1.63x ratio is withdrawn: there is no measured decode difference to
  attribute to the resident tier on this machine. Record:
  docs/ops/paired-card-experiment-2026-12-14.json.
- **The `wddm_spill_detected` check cannot answer the paging question, and
  the paging question is now answered a different way.** The three
  fair-decode runs produced no `plan_outcomes` rows at all (probe engine,
  not newtond); the live database holds two rows, both `layers0/40`; and
  the check is gated on `plan.claim.vram_bytes > 0`, so an all-RAM plan
  could never trip it. It has never fired on this path. The measurement
  that does answer it: one probe run sampled end to end reached 16140 MiB
  used (36 MiB free) and on exit dropped the machine's use to 2555 MiB,
  with strata's 13.3 GiB never returning. Both earlier candidates were the
  same event -- the probe's elastic claim evicted strata's pages under WDDM
  and Windows did not refault them -- and the engine says so in its own
  stderr ("VRAM pressure guard: dxgi=12944/4176 MiB cuda_free=0 MiB ->
  arena=384 MiB"). That is also why killing strata freed only 223 MiB: its
  residency was already gone.
- **Terminology, corrected by measurement: there is one tier, and it is
  VRAM.** The engine exposes a single expert tier (VRAM) plus pinned host
  memory; it has no RAM-tier counter, so 0.69-0.78 was never "RAM
  residency". It is a VRAM cache-hit share of the experts the token stream
  touched -- and it reads 0.766-0.804 in *both* card states of the paired
  experiment while the fair-decode runs read 0.90, so it moves with the
  token stream and cache warm-up, not with the card. Comparing shares
  across runs is comparing routing patterns, not tier occupancy.
- **Harness fields added, and the one that cannot be added.**
  `tools/exit_probe.py` now records `vram_arena_mib` and the full guard
  line from the engine's stderr (the engine's own numbers, not derived),
  `vram_peak_used_mib`/`vram_min_free_mib` sampled through the run,
  `expert_residency_basis: vram`, and `gpu_layers_actual: null` with a note
  that the engine emits no layer-offload field -- a layer split exists only
  in the adapter's plan signature, never in the probe's engine output.
  `--self-test` still passes both probes.
- **The 10-30 tok/s band is not a prediction for this machine.** Those
  figures come from the Strata paper, measured on a different model, a
  different quantization, and 82-86 GiB of total memory at 45-60%
  residency. This machine's measured fair decode is a median 2.19
  tok/s, and the paper's numbers are a different-configuration
  reference, not a target it failed to reach.
- **Restart verified the right way.** The engine is a child of the
  launcher's serve.server (socket 127.0.0.1:57932, API
  127.0.0.1:18080) and a direct strata-q4-lite start is an orphan with
  no socket wiring; the orphan was removed and the model reloaded on
  demand, verified with a 29-token request ("the engine is running
  again", 17 tokens at 29.6 tok/s). That 29.6 tok/s is DSH's
  strata-q4-lite serving qwen4-35b-a3b-compact -- a different engine
  from the Newton probe, and it says nothing about Newton's decode.

## 16. Phase 1's close: what the evidence actually is (2026-12-14)

Phase 1 closes on three things and explicitly not on a fourth.

Closed live, end to end: the adapter runs a real engine against the real
split pack, loads through newtond, serves a chat, and stops clean.

Closed on plan and counter integrity: the size split (`total_artifact_bytes`
summed from the verified sibling shards, 24,474,366,240 on this pack),
`fits_streaming` for a mmap backend against `fits` otherwise, the
`spec_source_undeclared` row refusal, the shard-completeness and tokenizer
identity checks, and the per-layer / latent metadata reaching the row.

Closed as an observation, not yet as a cause: the two measured card states
differ consistently on the load path -- with the card held, READY is
15.4-19.4 s against 9.8-10.6 s and TTFT 6.8-9.4 s against 5.8-6.6 s, in all
three runs of each state. The attribution stops there: a third run at 9064
MiB free was the slowest of all nine on both paths (READY 31.2 s, TTFT
12.0 s), so free memory does not explain load time on its own, and the
card-state differential is an observation rather than a demonstrated cause.
Record: docs/ops/paired-card-experiment-2026-12-14.json.

Not closed, and not to be claimed: decode improvement. The expert arena on
this build measured 320-384 MiB across the six paired runs and 690 MiB on
one, so at 2-4% of the artifact the tier is not engaged at a size that
matters. Decode across seven
same-configuration runs spans 1.25-6.77 tok/s, a 5.4x within-configuration
spread, so no cross-state and no cross-harness decode comparison is
trustworthy -- which is why the earlier 1.63x ratio, the "tier doubles
decode" claim, and the "0.69-0.78 is RAM residency" reading were all
withdrawn the same day they were written. The 6.77 tok/s run is the most
informative number of the round and it is left in the record rather than
smoothed: it came from neither card state (9064 MiB free at spawn), it was
the slowest run of the nine on load and prefill, its MTP acceptance (24/34)
was *lower* than runs that decoded four times slower, and its guard sized a
690 MiB arena against the paired runs' 320-384 -- so MTP and hit rate are
excluded by the data, and clocks/thermal remains the untested candidate
(the sampler now records clocks.sm, temperature.gpu and power.draw so the
next run can settle it).

**The tier measurement is blocked on strata-poly's own build.** 0.1.66's
VRAM pressure guard queries CUDA free memory, and under WDDM that reading
collapses to zero whenever a foreign holder's committed memory is counted,
so the arena shrinks to its floor -- the guard line states it verbatim
("dxgi=12944/4176 MiB cuda_free=0 MiB -> arena=384 MiB"). The sizing is not
a fixed cap, and this RFC said "320-384 MiB" as though it were: the
verification run read cuda_free=1001 MiB and sized a 690 MiB arena, so the
arena is a distribution that tracks that reading, not a constant. The tier cannot be measured on this hardware until a strata-poly
build sizes its arena from a reading that works under WDDM. The
strata-q4-lite 0.1.79 binary does size from DXGI (it gives DSH an 8 GiB
arena) but it is a different engine family, not a strata-poly version, so
pointing the adapter at it is a separate scope decision, not a rebuild.

**The counter was renamed to say what it measures.**
`expert_residency_share` became `expert_cache_hit_rate` (and
`expert_residency_basis` became `expert_cache_hit_basis`): the value is the
share of the token stream's expert lookups served from the arena's slots,
not the share of the model resident in VRAM. At a 320-384 MiB arena against
a 24.5 GB artifact, "residency" was wrong by three orders of magnitude. The
recorded values are unchanged.

**`wddm_spill_detected` has a blind spot, now documented and worked
around.** The row-level check cannot fire on a direct-probe run (there is no
row), and it is gated on `plan.claim.vram_bytes > 0`, so an all-RAM plan
whose elastic claim evicts a foreign holder is invisible to it. The harness
now computes `wddm_elastic_paging_suspected` from its own samples -- peak
used greater than what was free at spawn, plus 512 MiB of headroom -- and it
fired correctly on its first verification run (spawn free 9064 MiB, peak
14314 MiB). The measurement it protects: a run that reaches 16,140 MiB used
and on exit leaves the machine at 2,555 MiB, with the other engine's 13.3
GiB never returning, is paging, not fitting.

With that, Phase 2's llama.cpp + DFlash2 path is the decode improvement
route on this machine, and Phase 1.5 stays open on environment -- a machine
whose RAM cannot hold the artifact, and an engine whose arena is actually
engaged.

**A note on the docs pipeline itself.** Twice in this session the record
was corrupted by the write, not by the measurement: an escaped write turned
Windows paths into tabs (the duplicated §15 block), and a patch script
mangled a paragraph it was supposed to rewrite. Both were caught only by
reading the result back. The rule that follows is the harness rule applied
to prose -- a docs write is not done until the written file is diffed, and
a patch script is not trusted until its output is read. The tool that
writes the record is itself a source of false records.

## 17. Peer-engine yield (2026-12-14, corrected twice the same day)

The measurement that asked for this: with another engine holding the card, a
load's READY time ran ~1.7x and TTFT ~1.3x slower, and under WDDM the two
engines evicted each other's pages rather than failing cleanly
(docs/ops/paired-card-experiment-2026-12-14.json). Asking a peer to release is
the system-level alternative to contending with it: *if memory is short, ask
peers to yield; re-check; if they do not, refuse honestly and say what would
have helped.*

**Contract.** `crates/newton-api/src/peer_yield.rs` holds a
`PeerEngineYielder` with a closed peer list and an injectable
`PeerTransport`, so every path is testable without a real engine. The gate
sits in `load_model_inner` after the scheduler produces the plan and before
`admit_replacing`: the claim is known, nothing is loaded, and a peer that
releases changes what "available" means before the fit check rules on it. When
a peer releases what the claim needed, the state re-probes and re-plans at the
fresh reading, so the placement belongs to the machine that is actually there.
With no yielder configured the branch never runs.

**A replacement is judged against the post-unload reading.** The gate uses
`available_excluding(old)`, not raw `available`: replacing a 12 GB model with a
15 GB one on a 16 GB card must not ask peers for the 11 GB the old claim is
about to release. `a_replacement_does_not_ask_for_the_old_models_memory` pins
both sides -- the raw reading reports a shortfall, the excluding reading
reports none.

**Both resources, and the release is measured on the one that was short.** A
peer holds RAM as well as VRAM, and a RAM-short admission has the same reason
to ask. Every event carries `vram_free_before/after`, `ram_free_before/after`,
`vram_moved`, `ram_moved` and `bytes_freed_vram/ram`; the report carries a
`resource` (`vram`, `ram` or `both`) and `released()` counts only events where
the short resource moved -- both, when both were short. Without that, an
Ollama unload that frees the RAM a claim needed and leaves the card untouched
would be recorded as a non-release and the load refused anyway
(`ram_shortfall_ollama_unload_releases_without_vram_moving`).

**Five outcomes, one of them typed.** `Declined` (no method enabled; no unload
attempted, though a reachability check may have run), `Unreachable`,
`NothingToUnload`, `Unloaded`, and `Failed` -- the last carrying a
`PeerError { timeout | http_error{status} | cli_error{code} | process_not_found
| identity_mismatch | other{detail} }`. Failed and Declined stay in separate
buckets in the row and in the refusal, because a peer Newton tried and could
not free is a different problem from one it was not allowed to ask
(`failed_unload_is_not_released_and_not_declined`,
`a_failed_process_stop_keeps_its_typed_reason`).

**The settle bound, stated.** A peer's release path is given 30 s to take
effect (a 35B unload is not instant) and the free-memory re-probe is retried
three times, half a second apart: WDDM does not necessarily return freed pages
to the free count at once. A peer that hits the bound records `timed_out: true`
with `PeerError::Timeout`, not a decline; a machine that never moves is
recorded as never having moved and the loop does not wait on it.

**No magic margin.** An earlier draft had a 512 MiB reserve in the admission
path with no provenance. It is gone: the scheduler's plan already carries its
own headroom, so the claim the gate compares is post-headroom and any shortfall
is real.

**The refusal names the peer, the port, the flag and the resource.** Any
admission refusal a peer check preceded -- `insufficient_vram`,
`insufficient_ram`, or a memory-driven `context_exceeds_memory` -- carries
`peer_yield_hints` and the report itself. A declined peer's hint names the flag
that would have let Newton ask; a failed peer's hints say what went wrong; and
a RAM shortfall says the peer may be *holding RAM*, not VRAM. A refusal without
a next step is the defect `refusal_policy_unverified_names_the_record_path`
exists to prevent.

**The row is versioned, structured, and written once.** `peer_yield.v1:{...}`
holds the resource, both readings, `sufficient`, `released`, `declined`,
`failed` and the typed event array; human lines follow it. The prefix is
versioned so a schema change is distinguishable from a parse failure, and the
constant and the serializer live in this one module, so no second parser can
drift from the writer. A first-class column is *not* built: it needs a
migration and a new writer on the load path, so the value lives in
`warnings_json` under that prefix. Deliberate deferral, recorded so it is not
mistaken for done.

**Process stop takes the tree, not the child -- and that is now tested
against real processes.** `llama-server` and FreeToken can spawn children that
keep holding memory after the parent dies, so the stop runs `taskkill /T /F` on
the PID that owns the configured port, after checking the image name, and
returns typed `process_not_found` or `identity_mismatch` rather than silently
stopping somebody else's lane. `the_stop_script_kills_the_tree_not_only_the_parent`
spawns a real stubborn parent that itself spawns a child, each listening on its
own port, runs the production script, and asserts both ports close; the
negative `the_stop_script_refuses_a_port_owned_by_another_image` asserts a
foreign image exits 4 with nothing stopped. The script is a named function, so
the test executes exactly what production runs rather than a paraphrase of it.

**A stop is confirmed before memory is read.** `taskkill` returns when the kill
is sent, not when the PIDs are gone; taking the free-memory reading at that
moment would record a successful stop as a release that moved nothing and
refuse the load anyway. The process path polls the port (bounded by the settle
bound) until it is closed, and only then re-probes; a port that never closes is
`Failed` with `PeerError::Timeout` and `timed_out`, never a release
(`a_stop_whose_port_never_closes_is_a_timeout_not_a_release`,
`a_stop_is_confirmed_before_the_memory_reading_is_taken`).

**Process stop is Windows-only in v1.** The identity check and the tree kill
are `Get-NetTCPConnection` and `taskkill`. On any other platform a process peer
is `Declined` with `PeerError::UnsupportedPlatform` and a refusal saying it has
to be freed manually -- not a silent no-op, and not a flag hint that cannot
help there (`a_process_peer_on_a_platform_without_stop_declines_with_the_reason`).

**Configuration is per peer, validated, and persisted -- permissions
included.** newtond takes two families of peer flag. `--peer-ollama <url>`,
`--peer-lmstudio <url>`, `--peer-llama-server <url>`, `--peer-freetoken <url>`
say a peer exists: it is `known`, and nothing is ever asked of it.
`--yield-ollama <url>`, `--yield-lmstudio <url>`, `--yield-llama-server <url>`,
`--yield-freetoken <url>` say the peer may be asked, and
`--yield-allow-process-stop` (alias `--peer-allow-stop`) grants the stop
permission, so the promoting form for a process peer is `--peer-llama-server
<url> --peer-allow-stop`. Each peer carries one of three states: `known`
(read-only: on the list, liveness-checked by name and port, never asked, and
named in `peer_yield_hints` on a memory refusal), `yield` (it may be unloaded
or stopped), or `off` (not configured). `known` is the default for a process
peer, so naming a peer you do not want touched is useful on its own and is not
a startup error; `--yield-<kind>` for a kind with no unload API and no stop
permission is refused at startup instead, because a flag named "yield" that can
only ever be `known` is a contradiction rather than a default
(`a_yield_flag_without_a_stop_permission_refuses_at_startup`). A peer without
an explicit port still fails, because identity
is name *and* port. The peers -- with `state`, `allow_unload` and
`allow_process_stop` per peer -- are written to the
`settings` table under `peer_yield.peers`, and a run with no flags restores
them. Flags win over the stored row. Both the list and the permission are
tested across a restart
(`the_configured_peers_survive_a_restart_with_no_flags`,
`process_stop_permission_survives_restart_without_flags`): otherwise a
`deploy.cmd` restart would quietly turn the feature off, or turn a stop
permission into a decline.

**A refusal can be reproduced on a box that never refuses.** With 127 GiB of
RAM, every VRAM shortfall on this machine degrades to a CPU layout instead of
refusing, so the hints a client's "unload and retry" button reads would have no
way to appear outside a unit test. `NEWTON_FREE_MEMORY_CAP_BYTES` caps the
free-memory reading the planner sees: it lowers and never raises, applies to the
startup reading and to the per-admission probe, and newtond logs the cap at
startup so a refusal it caused is not read as the machine being full. Planning
refuses against the capped reading before anything is allocated, so a capped
refusal costs nothing (`the_cap_lowers_free_readings_and_never_raises_them`).

**A card you share needs a ceiling, and a ceiling needs split placement.**
`NEWTON_FREE_MEMORY_CAP_BYTES` caps every free-memory reading, RAM included,
which is right for reproducing a memory refusal and wrong for "run every local
model inside 8 GiB of VRAM": the models that honour that ceiling do it by
keeping layers on the processor, and a capped RAM reading refuses them as
`insufficient_ram`. `NEWTON_VRAM_CAP_BYTES` caps only the card, lowered-only
like its sibling, is logged at startup, and is disclosed as `vram_cap_bytes`
next to `memory_cap_bytes` on `/v1/newton/hardware` and the fit route, so a
capped verdict cannot pass as a measurement.

**The ceiling is a ceiling on the reading, not a floor.** The cap is
`min(actual_free, cap)`. On this box a peer engine holds 11,460 MiB of 16 GiB,
so the free reading is 4.53 GiB and an 8 GiB ceiling never binds: raising it
changes nothing until the holder releases the card, and lowering it below the
real reading is what makes it the constraint. The measured "every model under
3.2 GiB" result therefore demonstrates the split placement, not the ceiling.
The ceiling becomes the variable only after the peer is freed, which is the
order to work in: free the holder, then set the ceiling.

**A replacement credit must stop at the ceiling.** `plan_replacing` adds the
replaced model's claim back to the reading, which is right when that reading is
real free memory -- the bytes are about to be released -- and wrong when it is
a capped one: the credit lands on top of the ceiling, inventing VRAM the
operator kept for other engines and spending the headroom the fit check
reserves. Measured under a 3.5 GiB ceiling on a 16 GiB card: a cold plan of the
12.06 GiB MoE drew `gpu_layers=2, claim 1.71 GiB` (inside the 1.86 GiB budget,
which is the ceiling minus the 1.638 GiB headroom), while the same model
planned as a replacement drew `gpu_layers=7, claim 3.32 GiB` -- 1.5 GiB past
the budget, because 3.5 + 1.74 of released claim = 5.24, and 5.24 - 1.638 = 3.6
was the budget the planner used. The projection is clamped to the ceiling now,
so an uncapped machine is untouched (4.53 + 2.2 GiB of release is still below
8 on this box, and a switch keeps its credit) while a binding ceiling plans
`gpu_layers=2, claim 1.74 GiB`
(`a_replacement_projection_cannot_grow_past_the_ceiling`).

The clamp holds in the third regime too: when the raw reading is *below* the
ceiling (2.0 GiB actual, 3.5 GiB cap) the release still lands under the cap, so
the planner sees the ceiling rather than the raw reading. That can under-credit
-- the card would have had room the planner declines to use -- which is the
right direction for a safety clamp and the reason to state it rather than
leave it to arithmetic.

The credit is **nominal, not measured**: it is the replaced model's recorded
claim, not what the driver will actually return, because under WDDM there is no
per-process VRAM reading to ask (the section 16 blind spot). A claim inflated by
an older bug over-credits until that model unloads; a restart clears it. The
exact version would need a measured release, which this platform cannot give,
so the nominal claim is the honest ceiling on the credit.

**Split placement is a product behaviour, not a QA toggle tied to the cap.**
`NEWTON_ALLOW_SPLIT_PLACEMENT` says: a chat-driven load that would otherwise be
refused for want of a full placement plans the split the ungated path would
have planned, at the context floor, and the plan carries
`partial offload: N of M layers on the GPU`. It is not conditioned on
`vram_cap_bytes`: a machine with a small card and no other tenants wants the
same fallback without a ceiling, and coupling the two would silently change
what a chat switch does the day someone sets a cap. Default-off is the shipped
default, because for a dense model a split prefill is the 600 s pathology the
gate exists to prevent; the daemon on this box runs with it on, and both arms
are guarded -- switch on
(`chat_load_with_split_placement_allowed_plans_partial_offload`), switch off
(`chat_load_without_split_placement_refuses_the_same_model`, and the gate's own
`a_required_context_rejects_even_when_a_layer_split_would_fit`).

**The honest number for a split model is latency, not VRAM.** Measured with the
card as recorded above and split placement on, per model: qwen2.5-3b 2.24 GiB
and 0.3 s per reply; Nanbeige 3.16 GiB, 2.2 s; MiniCPM5-15B 2.27 GiB, 1.6 s;
Qwen4-35B-A3B 1.67 GiB, 4.9 s; Qwen4-35B-A3B-Uncensored (IQ2_XS) 1.66 GiB,
2.6 s. A chat-request switch across all five returned 200 every time in
5.5-13.1 s. Those seconds are the cost of holding a 12 GiB model in 4.5 GiB of
free VRAM, and they belong next to the VRAM figure, not behind it.

**A run that loses its row still owns the gate it took.** The prompt-driven
load's terminal row can hit the `cancel_reason unknown` invariant, and `finish`
returns early when another path has already claimed the row -- which left the
generation registered and answered every later model switch with
`model_switch_in_progress` until the process restarted, while the client saw
only its own probe's 404. Deregistration is therefore not conditional on owning
the row: the losing path drops it, and the guard drops it again after its last
attempt. The same class as the orphaned engine: a resource acquired by a run
must be released by that run, not by the path that recorded its outcome
(`a_run_that_lost_the_row_does_not_hold_the_switch_gate`).

**A switch plans against the card it will have, not the one it has.** The
budget a plan is drawn from is the *measured* free memory floored at the
headroom, and the loaded model's bytes are still on the card when the plan is
made. A replacement therefore saw `free = 624 MiB`, floored to zero after the
1638 MiB headroom, and refused with `insufficient_vram` -- while the same model
loaded fine through `POST /v1/newton/load`, which only runs once the old model
is stopped. `plan_replacing` now hands the planner the reading the card will
have once the replaced reservation is released (its claim added back to
`vram_free` and `ram_available`, capped at what is actually used) and admission
re-measures before it commits, so the chat path and the explicit load take the
same decision (`plan_replacing_sees_the_room_the_old_model_frees`). The lesson
generalises: any "does this fit" gate that runs before an unload must be given
the post-unload reading explicitly, because subtracting the old claim from a
ledger cannot create room out of a floored budget.

**A refused switch returns the box to the model it had.** Making room stops the
old model before the replacement is admitted, so every path out of that branch
owns the restore: the re-plan failing, the probe never lifting, and the
admission refusing all put the previous model back before the error reaches the
client. The re-plan also waits up to 6 s for WDDM to report the release and, if
it still has not, plans against the reading the card owes (`freed_before` plus
the claim the stopped model held) so a slow driver does not turn a switch that
would fit into a refusal. Measured on this machine: a refused switch to a
14.2 GiB model came back 409 with the previous model still serving.

**The hint contract, stated so a client can rely on it.** `peer_yield_hints`
is flattened onto the error object -- a sibling of `code` and `message`, not
nested under `details` -- because a client already reads the error body and a
second shape is a second parser. `resource` names the shortfall the hint
answers (`vram`, `ram` or `memory`), `shortfall_bytes` carries both readings
with one of them zero, and each `holders[]` entry carries `peer`, `port`,
`name` and `method`. `holder.flag` appears only for a closed-list peer whose
stop path exists (`process_stop_available_but_disabled`);
`reported_only` means Newton will not stop that process and the user frees it
in its own app; `peer_unreachable` means an asked peer did not answer and is
still a candidate. A peer that was never asked and answers no TCP connect holds
nothing and is not in the list at all.

**Per-holder resource attribution is deliberately absent.** A release frees
whatever the peer held, which may be VRAM, RAM or both, and under WDDM Newton
cannot read per-process VRAM to tell which (the section 16 blind spot). A
`may_free` label on each holder would be a guess with a schema behind it. What
Newton does know is the shortfall it is answering, so `resource` is reported
once, on the hint, and holders are unordered candidates; if the two-holder case
ever needs ordering, the shortfall bytes are already there to compute it from.

**A process nobody on the list covers can still be named.** The engine
that holds the card on this machine is `strata-poly` behind a python front
end, and strata is not one of the four adapters; a closed list would therefore
have made `peer_yield_hints` name every holder except the real one.
`--peer-process <image>=<port>` puts such a process on the list as `known`: the
image and the port are persisted with the peer and carried into the event and
the hint payload, the hint method is `reported_only`, and no flag is offered,
because Newton has no ownership check it trusts for an arbitrary image and will
not stop one. The image is stored rather than implied by the kind, or a restart
would leave a holder with no name
(`a_generic_process_peer_is_named_by_its_image_and_never_stopped`,
`a_generic_process_peer_is_listed_and_its_image_survives_a_restart`).

**A configured peer with nothing listening is not a holder.** A known peer is
probed with a TCP connect to its port, bounded at 400 ms, before it is named as
a holder: a stopped engine holds nothing, and offering it would hand a client a
button for a process that is already gone. The probe is a connect, not the
peer's API -- a peer that is up but refusing requests still holds memory and
must still be named. The event records whether the peer was `asked`, so the
hint layer can tell "did not answer" (an asked peer, still a candidate) from
"not there" (a reported peer): the first stays in the holders as
`peer_unreachable`, the second is dropped from the hints and kept in the row
(`a_peer_with_nothing_listening_is_in_the_row_but_not_the_hints`).

**The four adapters.** Ollama: `GET /api/ps` lists what is loaded,
`POST /api/chat` with an empty message list and `keep_alive: 0` releases each
model, and the yielder waits for `/api/ps` to empty within the bound. LM
Studio: `lms unload --all`, only when the endpoint answers and the CLI is on
PATH. llama-server and FreeToken: no unload API, so they are `Declined` with a
stated reason unless process stop is enabled.

**What it never does.** It does not read per-process VRAM to decide who holds
the memory. Under WDDM those readings return N/A or zero for processes that
genuinely hold it, which is the blind spot section 16 documents for
`wddm_spill_detected`. A peer is whatever answers on its configured endpoint.

**Tests.** Twenty-nine in `peer_yield` with the state refusal pair, and
nine in newtond. The generic process peer is named by its image with no
flag offered; a live known peer stays a holder while a dead one is dropped
from the hints and kept in the row; then the replacement
over-ask, the RAM shortfall and its release-without-vram-movement, the Ollama
unload sequence with both readings, an idle peer as `NothingToUnload`, a
release that moves nothing, a failed unload kept out of `released` and
`declined`, a declined peer never asked with its flag named, a RAM refusal
saying RAM, an enabled stop carrying name and port, a failed stop keeping its
typed reason, an unreachable peer recorded not fatal, a sufficient reading
asking nobody, the versioned row parsing back, the platform decline, the
stop-confirmation poll (both the timeout and the success), the real tree kill,
the foreign-image refusal, both startup refusals, and both restart
persistences.

**The live decision, and why the yielder stays opt-in.** After the holder map was
measured (docs/ops/gpu-holders-2026-12-14.json), the call was to stop the 7.07 GiB
holder once rather than enable a standing yield for it: the Hermes engine cold-starts
when its desktop app opens and retakes the card, so a standing permission turns every
model switch into a kill -- a ping-pong, not a feature. The default is therefore a
one-time manual stop of whatever holds the card, and the planned path for automatic
yielding is a per-load consent field (`allow_peer_yield` on that request only) or a
router reading `peer_yield_hints` from the refusal and offering one "unload <peer> and
retry" button. Both reuse what already exists: the hint carries peer, port and flag,
and the yielder identifies a peer by image and port.

**Still open.** The per-peer settings panel is not built -- today the daemon
flags and the settings row are the interface. Nothing observes a peer
recovering on its own; that is the peer's behaviour, not something Newton
measures, and claiming it without measuring it would be the overclaim this
document spent the day removing.

## 18. Phase 2's DFlash2 state on this machine (2026-12-14)

**The wiring is in place, and gated.** The llama.cpp backend builds a
draft-carrying argv (`--model-draft` with `--spec-type draft-dflash2`) only when
`speculative_dflash2` is configured, advertises the capability from the same
flag, pre-checks the build with `--version` when `min_dflash2_build` is set
(refusing `dflash2_build_too_old` before any argv), and classifies a startup
that dies on the draft flags as `dflash2_not_supported_on_build`. The row's
`spec_lossless_verified` is written only when a plan carries a verification, so
it renders as null until one exists.

**Two artifacts are missing, not one.**

- **The build.** The only llama-server on this machine is
  `C:\Users\Silva\WorkSpace\spark-x25\bin-b10872`, whose `--version` reads
  `0.4.0-dev (build 10872, commit b31b71f3a)` and whose `--spec-type` accepts
  `none, draft-simple, draft-eagle3, draft-mtp, draft-dflash, draft-dspark,
  ngram-*`. Asked for `draft-dflash2` it answers verbatim:

  ```
  error while handling argument "--spec-type": unknown speculative type: draft-dflash2
  ```

  That is the build one PR behind: it carries `draft-dflash`, not
  `draft-dflash2`.

- **The drafter.** A filesystem search for `*DFlash2*.gguf` under `D:\AI` and
  the user profile finds none; the Qwen4 model directory holds only the
  strata-format `Compact`, `Balanced`, `MTP`, `Loop` and `PLE` files. So
  `--model-draft` has no path even if a build arrived, and its SHA-256 cannot
  be recorded because the artifact does not exist here.

**The check is written, not deferred.** `crates/newton-backends/tests/dflash2_lossless.rs`
holds `dflash2_lossless_check_three_greedy_runs`, `#[ignore]`d, with a trigger
that names the missing artifact in its skip message rather than saying
"ignored"; `the_check_reports_the_missing_artifact_rather_than_saying_ignored`
tests that message. The check is: three greedy runs `--spec-type none`, three
with `--spec-type draft-dflash2 --model-draft <drafter>`, at `--temp 0
--top-k 1`; each triplet internally identical, then the two streams equal. The
day a build lands it runs by un-ignoring.

**How the tests are gated, exactly.** Both are `#[ignore]`d with a reason
that names what they need, and cargo prints that reason in every normal run --
so a CI log says "ignored, needs a llama-server build with --spec-type
draft-dflash2 and the DFlash2 drafter GGUF" without anyone passing a flag, and
a fresh checkout cannot go red for a missing artifact. Neither embeds a model
path: the baseline reads `NEWTON_BASELINE_MODEL` and asserts the file exists
before running, the DFlash2 check reads `NEWTON_DFLASH2_TARGET` and
`NEWTON_DFLASH2_DRAFTER`, and the build path is `NEWTON_LLAMA_SERVER` with the
`spark-x25` binary only as a fallback. The dynamic detail -- which build was
found and which `--spec-type` values it accepts -- is produced by the trigger
and is visible on `--ignored` or `--nocapture` runs, not in a normal one.

**The determinism baseline is measured, and it is engine-specific.** A separate
`#[ignore]`d test, `llama_cpp_temp_zero_baseline_is_three_identical_runs`, needs
only a GGUF and was run here against build 10872 with
`qwen3.5-4b-abliterated.Q4_K_M.gguf` on CPU: **three identical streams**. So
llama.cpp's standard sampling path is deterministic at temp 0 on this build, and
the DFlash2 comparison has the baseline it needs. The `strata-poly 0.1.66`
finding (`deterministic_at_temp_zero: false`, three different streams) does
**not** transfer here: that was a different engine's MTP drafter, and nothing in
this record should be read as predicting llama.cpp's behaviour from it.

**Running the harness found two of its own bugs, both the kind this document
exists to catch.** First, the test "passed" on three **empty** completions --
an empty string comparing equal to an empty string is a false pass, so the
harness now refuses an empty completion and checks llama.cpp's own
`{"status":"ok"}` rather than an open socket. Second, the hand-rolled HTTP
reader waited for EOF while llama.cpp answers with `Keep-Alive`, so it hung
until its timeout and never saw a body; the harness now uses reqwest, the
client the crate already depends on. A third near-miss: the first readiness
check would have accepted a *stranger* service answering
`{"ok":true,"service":"watcher-tutor"}` on a colliding port.

**The refusal had a hole, found by asking this build.** The classifier only
recognised an unknown FLAG (`unknown option`, `invalid argument`,
`unrecognized`), but a build with `--spec-type` and without the value rejects
the ARGUMENT instead -- the message above matches none of those phrases, so the
load would have surfaced a raw startup error rather than a typed refusal. The
classifier now also matches `unknown speculative type`, and
`a_build_that_rejects_the_spec_type_value_is_still_a_missing_pr` pins it using
that verbatim stderr. The general lesson: an error classifier over engine
stderr is a moving target, not a fixed table, and each new engine text is a
new case until it is tested.

**Compiling the build from source is not available here.** The three options
were: compile llama.cpp with the DFlash2 PR, wait for a vendor build, or accept
the measurement as blocked. The toolchain decides it -- `cmake`, `cl`, `nvcc`
are all absent from `PATH` on this machine (only `git` is), so a CUDA build
would first need MSVC and the CUDA toolkit installed. That is an environment
change, not a measurement, so this round accepts the third option: **Phase 2
wired and honest, `lossless_verified: None`, the check in place for the day a
build with `draft-dflash2` and its drafter exist.**
