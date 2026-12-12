# Local model-serving endpoints

One map for the 8+ model-serving endpoints on this machine, so the next
inventory is a read instead of an hour of process archaeology. Probed
2026-12-12; update the Status column when something changes.

| Port | App | Serves | Owner | Status (2026-12-12) |
|---|---|---|---|---|
| 18090 | qwen4-router (`vendor/qwen4-router.py`) | Routes DSH's qwen4 ids to the engine that owns them | this workspace | active; typed `model_not_served` on a down engine since 2026-12-12 |
| 18080 | Strata (`flip-qwen4-provider.ps1 -To strata`) | qwen4-35b-a3b-compact, 262,144 ctx | Strata desktop | active (flipped up 2026-12-12) |
| 18081 | PolyStrata | qwen4-35b-a3b-ud-iq2_xs | PolyStrata | down |
| 18082 | uncensored engine | qwen4-35b-a3b-uncensored | AtomicChat finetune | down |
| 18083 | plain llama.cpp b12977 | minicpm5-15b-a2-5b-uncensored | hermes/flip | down (was the silent router fallback — fixed) |
| 7421 | hermes-engine | provider catalog + local lanes (ternary-27B, minicpm5, SmolVLM CCTV) | hermes-engine | active; cold 36 s, warm 3.1 s |
| 8422 | Newton API (`n` / newtond) | registered GGUF models | Newton | active on the pre-ceiling build until the next deploy |
| 8423 | llama-server (Newton's engine) | the model Newton loaded | Newton job tree | follows Newton |
| 8491 | OpenDot local profile target | Meta-Llama-3.1-8B Q4_K_M (?) | OpenDot | unverified |
| 8008 | hermes omni-router | llama-3.3-70b via OpenDot profile (?) | hermes | unverified |
| 11434 | ollama | qwen2.5:7b-instruct et al. | ollama | unverified |
| 4000 | LiteLLM relay (`~/litellm-config.yaml`) | DeepSeek-V4.1-Flash via TokenJuice | Silva | **dead upstream** — `api.tokenjuice.ai` is NXDOMAIN; retire or repoint |
| 4002 | LiteLLM desktop relay (zim-claude) | same upstream, claude-shaped names | Silva | **dead upstream**, same cause |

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
