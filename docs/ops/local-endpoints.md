# Local model-serving endpoints

One map for the 8+ model-serving endpoints on this machine, so the next
inventory is a read instead of an hour of process archaeology. Probed
2026-12-12; update the Status column when something changes.

| Port | App | Model | Context required | Deployed context | Fits 16 GB? | Deployed SHA / binary | Status (2026-12-12) |
|---|---|---|---|---|---|---|---|
| 18090 | qwen4-router | DSH's qwen4 ids | DSH needs **75k** | routes to 18080's 262,144 | yes (via strata) | router: vendor/qwen4-router.py, restarted 2026-12-12 | active; typed `model_not_served` since 2026-12-12 |
| 18080 | Strata | qwen4-35b-a3b-compact | 75k (DSH path) | 262,144 | yes (262k KV int8) | Strata engine 0.1.74.2, flipped up 2026-12-12 | active — **DSH's long-context path; DSH should stay here** |
| 18081 | PolyStrata | qwen4-35b-a3b-ud-iq2_xs | — | — | — | engine-poly 0.1.66 | down |
| 18082 | uncensored engine | qwen4-35b-a3b-uncensored | — | — | — | — | down |
| 18083 | llama.cpp b12977 | minicpm5-15b-a2-5b-uncensored | — | 65,536 | — | — | down (was the silent router fallback — fixed) |
| 7421 | hermes-engine | ternary-27B + lanes | **64k VERIFIED (trained 262,144)** | — | **only when no qwen4 engine holds the card** | — | 2026-12-13: trained context 262,144 (GGUF qwen35.context_length) — 64k is configuration, not a model limit; served 65,536 ctx q8_0 KV full offload cold in 24.4 s; 55k-token prompt TTFT 176.2 s (~312 tok/s prefill), identical prompt cached TTFT 421 ms; card 13,980/16,384 with the qwen4 engine resident; hermes reports a 61,440 window for a 65,536 request — that gap is hermes's own reply reservation (`_slot_window`: per-slot window minus `min(per_slot/2, 4096)` = 65,536 − 4,096 reply budget), not a model or config clamp |
| 8422 | Newton API | 7 registered models; DSH used Nanbeige (2.4 GiB) | 75k if DSH points here | **65,536 (deployed)** | **Nanbeige at 75k q8_0: yes (~9.6 GiB)**; **35B at 75k q8_0: no (15.1 GiB), q4_0: marginal (~14.4 GiB)** | git 424d8d9 build; newtond.exe 3c889d7f…992ced, Newton.exe a51e7897…e50697 | **deployed 2026-12-12; measured: refuses 79,985-token prompt with `context_overflow` at 65,536 (row 424, exact, 0.6 s) — Newton cannot serve 75k at this ceiling; DSH uses strata 18080** |
| 8423 | llama-server (Newton's engine) | Newton's loaded model | follows Newton | — | — | — | follows Newton |
| 8491 | OpenDot profile | Meta-Llama-3.1-8B Q4_K_M | unknown | unknown | unknown | — | **unknown — do not re-discover, measure** |
| 8008 | hermes omni-router | llama-3.3-70b (OpenDot profile) | unknown | unknown | unknown | — | **unknown** |
| 11434 | ollama | qwen2.5:7b-instruct et al. | unknown | unknown | unknown | — | **unknown** |

## Open items (not closed)

- **DSH fallback banner**: the router now names `served_model` / `requested_model` /
  `fallback_reason` in every non-streaming body and the `x-qwen4-*` headers, but
  DSH does not read them yet. Until DSH renders a banner for a served != requested
  answer, the user-visible fix is OPEN, not closed.
- **Router autostart bound**: `QWEN4_AUTOSTART_TIMEOUT` (default 240 s) bounds how
  long a request waits for the owning engine to load before the typed 503. Long
  by design for cold 35B loads; tune per environment.
- **Lane exclusivity is the system-level rule and it is OPEN.** On this 16 GB
  card one engine owns the card at a time. Hermes's yield (the flip script's
  `Clear-HermesGpu` POST to `POST /api/local/stop`) is the mechanism, and it
  failed silently on 2026-12-13 ("could not free GPU … timed out", started
  Strata anyway, into a spilled card). The mechanism as of vendor 5eb73bd:
  bounded yield, confirmed before any engine starts, hard-fail with exit 3 →
  typed `gpu_not_available` (503, holder PIDs from nvidia-smi, the free
  command, Retry-After 30); `QWEN4_AUTOSTART_ALLOW_SPILL=1` overrides
  deliberately. Not solved: the yield itself can still time out; the honest
  state is "refuse, don't spill". The card holder on 2026-12-13 was
  hermes-engine's ternary-bonsai-2-5-27b-uncensored-ptq1-0 lane.
- **The admission probe is fresh in production, static in tests.** Production
  probes the machine at every admission; Newton never caches that reading
  across calls. Unit tests inject a static snapshot for determinism
  (`cfg!(test)` in `AppState::new`). Do not "optimize" the probe back into a
  snapshot — that reintroduces the stale-startup-snapshot bug that admitted
  row 421.
- **The reply budget is part of a context requirement.** Admission requires
  `prompt_tokens + max_tokens` (client value, else 4,096 — the same
  reservation hermes makes). A plan sized to the prompt alone leaves no room
  for the answer; the grow path (a reload with the grown requirement) runs
  the same fit check.
- **The VRAM fit check is DEPLOYED (2026-12-13).** newtond.exe
  51988de1…992ced at git b32b935 runs the admission-time fit check (fresh
  probe, headroom max(card/10, 1 GiB), `prompt_tokens + max_tokens`
  requirement, the context ladder f16-target → q8_0-target → f16-floor →
  q8_0-floor → typed refusal, grow-path reloads through the same gate, and
  post-load `wddm_spill_detected`). Smoke evidence in the outcome rows:
  positive Nanbeige load 200 with `admission_free_vram_bytes` 13.4 GiB and
  no spill; grow turn-2 reloaded and answered; grow under a held card
  refused `insufficient_vram` in 0.2 s; a 78k prompt against a held card
  refused `context_exceeds_memory` in 0.2 s with `largest_fitting_context`
  5,155 and `tokens_to_cut` 60,381.
- **deploy.cmd must start the CUDA llama-server with --llama-cuda.** Between
  2026-12-12 and 2026-12-13 the deployed engine silently ran the CPU build
  (no VRAM claim, CPU-rate prefill); b32b935 pins the CUDA path
  (`tools\llama.cpp12977-cuda-12.4\llama-server.exe --llama-cuda`) in the
  start line and the rollback hints. A Newton whose engine holds no VRAM is
  a CPU Newton — check compute-apps when generation feels 26x slow.
- **Newton at 75k**: the committed ceiling is 65,536 — below DSH's 75k
  requirement. Nanbeige (DSH's Newton model) fits 75k on q8_0 KV (~9.6 GiB
  total) if the ceiling rises to ~78k; the 35B does not fit 75k on q8_0
  (~15.1 GiB) and only marginally on q4_0. Architecture answer on the table:
  DSH's long-context path stays on strata 18080; Newton serves the smaller
  and pinned models. Decision with the deploy report.
- **The 600 s prefill, DIAGNOSED (2026-12-13)**: row 421's prefill was not a
  wall and not KV thrash — it was **VRAM oversubscription with silent WDDM
  spill**. Row 420 (16 s earlier) recorded `admission_free_vram_bytes = 5.06
  GiB` while the admitted 65,536 f16 plan needed ~13.4 GiB (11.0 GiB KV +
  2.4 GiB weights); the card was shared with hermes's ternary-27B PTQ1 lane
  and SmolVLM2 (and strata's 35B engine was resident overnight). llama.cpp
  reduced the offload (`partial offload: 36 of 44 layers on GPU`, logged on
  the identical reload) and Windows WDDM silently placed the overflow in
  shared system memory — no allocation failure, just PCIe-throttled
  everything. Measured on the identical 36/44 split: 33,347 est. tokens →
  TTFT 110.4 s ≈ **302 tok/s** (vs 8,000+ tok/s for the same 3B on a free
  card); row 421's inferred 65,000/600 s ≈ **108 tok/s** is the same regime
  at twice the depth. Do not read hermes's 27B full-offload prefill
  (~312 tok/s, 2026-12-13) as the same regime: the numbers match and the
  causes do not. Row 421's 3B ran **26x below its own full-GPU rate** —
  spill/split-dominated, and the fit check is the fix. A 27B at
  ~312 tok/s is that model's normal full-GPU rate. Same number, unrelated
  causes. Unloading Nanbeige dropped the card 16,088 → 5,749
  MiB, confirming ~3 GiB of the claim never existed as real VRAM. Fix: the
  admission-time VRAM fit check (reject with `context_exceeds_memory` when
  KV + weights do not fit observed free VRAM) — the scheduler already had
  the number and did not use it. Compaction stays critical-path for
  turn-size prompts but is not the fix for this. strata's engine died in the
  same window (autostart: "could not free GPU from hermes-engine … timed
  out", started anyway) and was restarted via the flip script.

## Decisions written down so they are not re-diagnosed

- **Router substitution.** A request naming a specific model id whose engine
  is down fails with typed `model_not_served` (503, Retry-After 20) and may
  autostart the owning engine first; it is never answered by a different
  model. The canonical id `qwen4-35b-a3b` deliberately means "whatever is
  serving now" — that substitution is by design and is named in the response
  body (`served_model` / `requested_model` / `fallback_reason`) and in the
  `x-qwen4-*` headers. DSH should surface a banner when those name a model
  other than the one it asked for.
- **hermes cold start is an accepted cost.** The ternary-27B lane answers in
  36 s cold (model load) and 3.1 s warm. A keep-alive or a resident pin is
  not fundable: the qwen4 engines and the local lanes each want the whole
  16 GB card, and hermes-engine deliberately yields its VRAM when a qwen4
  engine is selected. A keep-alive would fight the flip for memory — the
  exact ungoverned path to memory this project avoids. If hermes cold starts
  ever matter, the fix is a governed warm-up after a flip, not a cron.
- **LiteLLM relays are retired (user decision, 2026-12-13).** Both relays
  (4000/4002) are removed from the endpoint map: their upstream
  `api.tokenjuice.ai` is NXDOMAIN, and "NXDOMAIN is not a slow upstream" —
  nothing to repoint, nothing to keep warm. If a relay is ever needed again
  it is a new decision with a live upstream.
- **Newton deploys** go through `deploy.cmd`: refuse while the window is
  open, stop the old stack, build release, restart, smoke-probe, print the
  deployed SHA. The deployed SHA is the claim; "the fix landed" is not.
