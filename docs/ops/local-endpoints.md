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
  refused `insufficient_vram` in 0.2 s; a 70,666-token prompt against a held card
  refused `context_exceeds_memory` in 0.2 s. Relabel note (was "78k"):
  the prompt is 70,666 exact tokens; the gate ran at the requirement
  clamped to the 65,536 performance ceiling (70,666 + 4,096 -> 65,536),
  so `largest_fitting_context` 5,155 + `tokens_to_cut` 60,381 = 65,536 is
  internally consistent — the smoke proves the fit gate at the 65,536
  requirement. Prompts above the per-model ceiling are refused earlier,
  by `context_overflow` before the fit gate (demonstrated live: exact
  70,666, tokens_to_cut 5,130, context_limit 65,536).
- **deploy.cmd must start the CUDA llama-server with --llama-cuda.** Between
  2026-12-12 and 2026-12-13 the deployed engine silently ran the CPU build
  (no VRAM claim, CPU-rate prefill); b32b935 pins the CUDA path
  (`tools\llama.cpp\b12977-cuda-12.4\llama-server.exe --llama-cuda`) in the
  start line and the rollback hints. A Newton whose engine holds no VRAM is
  a CPU Newton — check compute-apps when generation feels 26x slow.
- **Newton at 75k**: the committed ceiling is 65,536 — below DSH's 75k
  requirement. Nanbeige (DSH's Newton model) fits 75k on q8_0 KV (~9.6 GiB
  total) if the ceiling rises to ~78k; the 35B does not fit 75k on q8_0
  (~15.1 GiB) and only marginally on q4_0. Architecture answer on the table:
  DSH's long-context path stays on strata 18080; Newton serves the smaller
  and pinned models. Decision with the deploy report.
- **The 600 s prefill, RE-DIAGNOSED (2026-12-13, second pass)**: row 421's
  600 s prefill was **CPU-only inference**, not WDDM spill. The first
  diagnosis blamed VRAM oversubscription, but the check that matters was
  missed: which llama-server binary the deployed engine actually ran.
  deploy.cmd started newtond with
  `--llama-server tools\llama.cpp\b12977\llama-server.exe` — a CPU-only
  build (no cublas/cudart/ggml-cuda in that directory) — while
  `--llama-cuda` made newtond *declare* GPU offload it could not perform.
  The scheduler planned GPU layers, the engine ignored them, and prefill
  ran at CPU rates (~108 tok/s for the 3B is a normal CPU rate; row 421's
  65k prompt at 600 s is arithmetic, not pathology). The morning
  measurements that shaped the first diagnosis ran on a DIFFERENT instance
  (the CUDA binary `b12977-cuda-12.4`, `-ngl 36`, started outside
  deploy.cmd), which is why its 302 tok/s did not match row 421's 108
  tok/s: same numbers, unrelated engines, and the first pass read them as
  one engine. Corrected attributions: row 421 = CPU-only engine (a deploy
  wart, fixed in b32b935 which pins the CUDA binary and `--llama-cuda`);
  the 302 tok/s measurement = real CUDA partial offload on the other
  instance, still evidence that partial splits crawl, but not row 421's
  cause. The admission-time fit check remains correct and required — the
  GPU path needs it — and row 420's 5.06 GiB `admission_free_vram_bytes`
  stands as evidence the scheduler did not consult real free VRAM; but
  "WDDM spill" is struck as row 421's cause. Lesson recorded: a capability
  a config flag declares is not a capability the launched binary can
  perform — verify the launched binary, not the flag. WDDM spill remains a real failure mode for CUDA engines, and row 421 does not disprove it — it is untested by this row: `wddm_spill_detected` (card holds <85% of claim) is still the telemetry that catches it, and the admission fit check is still what prevents it. Phrase to keep: row 421 was CPU-only inference; the WDDM-spill path is untested, and the fit check plus spill telemetry is what closes it. The row-era -ngl 0 observation is consistent with the CPU build (a CPU binary offloads nothing regardless of the flag) but was not independently retained — the only captured process, from 08:38, was the CUDA instance with -ngl 36; the missing CUDA DLLs and the CLI code are the proof that stands on its own.
- **WDDM-spill telemetry: implemented, unit-tested, never observed live.**
  `wddm_spill_detected` has not fired in production on this machine; the
  failure mode is real for CUDA engines and is untested by row 421. The
  next person reading a spill row should know whether the code path has
  ever run: it has not, beyond its unit test.
- **LiteLLM relays are retired (user decision, 2026-12-13).** Both relays
  (4000/4002) are removed from the endpoint map: their upstream
  `api.tokenjuice.ai` is NXDOMAIN, and "NXDOMAIN is not a slow upstream" —
  nothing to repoint, nothing to keep warm. If a relay is ever needed again
  it is a new decision with a live upstream.
- **Newton deploys** go through `deploy.cmd`: refuse while the window is
  open, stop the old stack, build release, restart, smoke-probe, print the
  deployed SHA. The deployed SHA is the claim; "the fix landed" is not.
