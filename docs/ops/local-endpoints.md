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
| 7421 | hermes-engine | ternary-27B + lanes | **64k claimed, model limit TBD** | — | **only when no qwen4 engine holds the card** | — | active; cold 36 s / warm 3.1 s at short prompts; 64k cold unmeasured |
| 8422 | Newton API | 7 registered models; DSH used Nanbeige (2.4 GiB) | 75k if DSH points here | **65,536 (deployed)** | **Nanbeige at 75k q8_0: yes (~9.6 GiB)**; **35B at 75k q8_0: no (15.1 GiB), q4_0: marginal (~14.4 GiB)** | git 424d8d9 build; newtond.exe 3c889d7f…992ced, Newton.exe a51e7897…e50697 | **deployed 2026-12-12; measured: refuses 79,985-token prompt with `context_overflow` at 65,536 (row 424, exact, 0.6 s) — Newton cannot serve 75k at this ceiling; DSH uses strata 18080** |
| 8423 | llama-server (Newton's engine) | Newton's loaded model | follows Newton | — | — | — | follows Newton |
| 8491 | OpenDot profile | Meta-Llama-3.1-8B Q4_K_M | unknown | unknown | unknown | — | **unknown — do not re-discover, measure** |
| 8008 | hermes omni-router | llama-3.3-70b (OpenDot profile) | unknown | unknown | unknown | — | **unknown** |
| 11434 | ollama | qwen2.5:7b-instruct et al. | unknown | unknown | unknown | — | **unknown** |
| 4000 | LiteLLM relay | DeepSeek-V4.1-Flash via TokenJuice | — | — | — | — | **dead upstream** — `api.tokenjuice.ai` NXDOMAIN; retire or repoint |
| 4002 | LiteLLM desktop relay | same upstream, claude-shaped names | — | — | — | — | **dead upstream**, same cause |

## Open items (not closed)

- **DSH fallback banner**: the router now names `served_model` / `requested_model` /
  `fallback_reason` in every non-streaming body and the `x-qwen4-*` headers, but
  DSH does not read them yet. Until DSH renders a banner for a served != requested
  answer, the user-visible fix is OPEN, not closed.
- **Router autostart bound**: `QWEN4_AUTOSTART_TIMEOUT` (default 240 s) bounds how
  long a request waits for the owning engine to load before the typed 503. Long
  by design for cold 35B loads; tune per environment.
- **Newton at 75k**: the committed ceiling is 65,536 — below DSH's 75k
  requirement. Nanbeige (DSH's Newton model) fits 75k on q8_0 KV (~9.6 GiB
  total) if the ceiling rises to ~78k; the 35B does not fit 75k on q8_0
  (~15.1 GiB) and only marginally on q4_0. Architecture answer on the table:
  DSH's long-context path stays on strata 18080; Newton serves the smaller
  and pinned models. Decision with the deploy report.
- **Prefill wall, MEASURED on the deployed binary**: a ~60-65k exact-token
  prompt was ACCEPTED at the 65,536 ceiling and prefill ran past **600 s
  without a first token** before the client disconnect cancelled it (row 421,
  count_method exact). The keepalive kept the client from erroring; it did
  not make the turn usable. The background compaction worker is on the
  critical path for any agent loop at this prompt size, and it moves up in
  priority relative to strata_poly.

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
- **LiteLLM relays are pending a user decision**: repoint at a live upstream
  or decommission. Until then they are known-dead, not "slow".
- **Newton deploys** go through `deploy.cmd`: refuse while the window is
  open, stop the old stack, build release, restart, smoke-probe, print the
  deployed SHA. The deployed SHA is the claim; "the fix landed" is not.
