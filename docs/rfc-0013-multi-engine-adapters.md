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
  tokens came from the slot cache (`prompt_tokens_cached`), the rest was fresh
  prefill.
- Generation ran at ~3 tok/s in the same run. The honest band for 35B-class at
  45–60% residency on this card is ~10–15 tok/s, and no adapter should promise
  more. Numbers measured on other hardware (77 tok/s on a 4090 Laptop, 121
  tok/s on a 5090 D) do not transfer.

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
- `ExpertRoutingPolicy` on the placement plan, with `Direct` and `Mmap` as the
  first values. The adapter's `--ple-direct` and `--mmap` switches map here.
  The MoE ledger keeps its reservation only when the policy is enforceable;
  otherwise the plan is advisory, exactly as `moe_cap_reason` records today.
- `PlacementPlan.kv_offload: Option<KvOffload>` with `Auto` as the first
  value. The adapter's `--kv-offload auto` maps here. `kv_on_ssd_bytes` stays
  zero for a live cache; `Auto` means the backend moves cold KV tiers itself
  and reports what it did in the resource delta.

Exit test, all on this machine:

1. Load a 35B GGUF through `strata_poly` with `--spec`, `--ple-direct mmap`
   and `--kv-offload auto`.
2. Chat, cancel mid-generation, then `POST /v1/newton/engine` off.
3. The port ledger is empty, no `strata` process remains, and the port is
   free.
4. The outcome row carries `spec_source = backend_mtp` and a
   `prompt_tokens_cached` value.
5. Throughput lands inside the honest band (~10–15 tok/s for 35B-class), or
   the adapter is rejected for this machine and the verdict is recorded.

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

## 9. Telemetry every phase must produce

- `prompt_tokens`, `prompt_tokens_cached`, `ttft_ms` on every outcome row
  (landed with the agent-path fixes).
- `spec_source` where speculative decoding runs.
- The resource delta's peak VRAM/RAM, so a fit verdict is measured, not
  guessed.
- No phase is done while a number in this RFC is still anecdotal.

## 10. What would change this plan

- If `strata_poly` cannot read the registry's multi-part GGUF variants, the
  registry needs variant-aware file selection first; that is RFC 0007 work,
  not a new adapter.
- If `prompt_tokens_cached` shows llama.cpp's slot cache already covers the
  agent loop (a long prefix, few fresh tokens per turn), Phase 2's value drops
  to the resident-budget control alone, and the phase should say so honestly.
- If a phase's exit test cannot meet the honest band, the verdict is
  `marginal` for this machine, and the RFC records it rather than shipping.
