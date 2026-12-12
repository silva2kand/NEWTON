# Newton

Newton is a hardware-aware local AI runtime. It owns orchestration, hardware
detection, model management, **admission-controlled resource scheduling**,
verified model artifacts, model profiles, MoE cache policy, the local API and the
desktop shell. Inference engines are replaceable backends behind one async
contract.

The core rule:

> Hermes decides what needs to be done. Newton decides how. The Resource
> Scheduler decides where and when resources are allocated. Backends execute.
> **No component may claim a capability the backend has not declared.**

This is the **Phase 1 skeleton plus the foundation layer**. It compiles and runs
with a mock backend, a reference sidecar and a real llama.cpp HTTP adapter. It
serves a small desktop shell at `/` from `newtond`.

## Status

| Part | State |
|---|---|
| Rust workspace | Done |
| `InferenceBackend` contract and capability model | Done |
| Hardware detection (CPU, RAM, disk, NVIDIA) | Done |
| GGUF metadata import and SQLite registry | Done |
| **SHA-256 artifact verification (import; cached or strict at load)** | Done |
| **Model identity contracts (`ModelId`, `ArtifactId`, `VariantId`)** | Done (used by the registry) |
| **Verification-level and metric-source contracts** | Done (contract only) |
| **Runtime resource-delta contract** | Done (contract only) |
| **Resource Scheduler with admission control** | Done |
| **Memory placement ledger (VRAM/RAM, no KV on SSD)** | Done |
| **Model profiles and virtual models** | Done (profiles carry `variant_id`) |
| **Per-run telemetry schema and recording** | Done |
| **MoE expert-cache plan and telemetry contracts** | Done (planner + mock history) |
| **MoE plan at load from GGUF expert metadata and history** | Done (reserved when enforceable; otherwise advisory) |
| **MoE ledger reservation for enforceable plans** | Done (`ResourceClaim.expert_cache_bytes`) |
| **MoE cap-hit telemetry** | Done (`moe_plans` table and list route) |
| **Failed-restore telemetry** | Done (`restore_events` table and list route) |
| **MoE budget policy (configurable; 15% default, 5–40% bounds)** | Done |
| **Synthetic autotune validation and hysteresis** | Done |
| **Scriptable mock MoE backend and end-to-end loop** | Done (RFC 0009) |
| **Engine ON/OFF lifecycle and server-side generation cancel** | Done (`/v1/newton/engine`, `/v1/newton/cancel`) |
| **Speculative decoding: load, chat and engine-off** | Done (Step 2C; 2D telemetry pending) |
| OpenAI-compatible chat API with SSE | Done |
| Sidecar client and NDJSON protocol | Done |
| Reference mock sidecar and integration test | Done |
| llama.cpp HTTP adapter (spawn + SSE) | Live-tested with a real CPU server and tiny MoE GGUF; see Run |
| Real NVIDIA VRAM sampling for resource delta | Done (NVIDIA only) |
| Real system-RAM sampling | Not measured |
| Desktop app (`app/`, Tauri + WebView2) | Done; starts `newtond`, window loads the shell |
| Desktop shell (`newton-desktop/`, no framework) | Served by `newtond` at `/`; every engine route wired |
| Chat workspace | ChatGPT-style thread, streaming replies, Markdown and code blocks |
| Attachments | Files, folders and images; text goes to the model, images preview in the app |
| Terminal and Preview panes | Open on demand, or when a reply has a shell or HTML block |
| Terminal API | `POST /v1/newton/terminal/run`; Newton page only (session cookie, origin and Host checks), 30 s default, 64 KiB output cap |
| Connect tab | Base URL, model and copyable snippets for OpenAI-compatible apps |
| Model sheet | Search, size, capabilities, VRAM/RAM/disk fit and load, from the chat bar |
| Model downloads | Direct `.gguf` URL into `data/models` with progress, imported on completion |
| Catalog (Phase 1) | Curated Hugging Face metadata discovery, size budget, replace-in-slot, capability levels |
| Port ownership | One recorded child PID and artifact hash; orphan scan on start |
| PolyStrata, Candle, native engine | Not started |
| Autotune from real runs | Not started |
| Fast artifact validation and strict switch | Done (size + mtime cache) |
| Runtime delta recording | Contract only |
| Real backend MoE execution and telemetry | Not wired |
| Logical/artifact/variant registry tables | Done for native, abliterated and custom variants |
| Profile-to-variant artifact selection | Done; numeric `model_id` remains for compatibility |
| Plan-outcome recording | Done (signature, outcome, TTFT, throughput, MoE link, peaks, error kind) |
| Re-register artifact flow | Done (409 when the model or a native profile is in use) |
| Memory, agent runtime, tools | Not started |
| Offline quantize and abliterate pipelines | Not started |

Design decisions are in the RFCs:

- [RFC 0001](docs/rfc-0001-inference-backend.md) — backend contract.
- [RFC 0002](docs/rfc-0002-phase1-skeleton.md) — Phase 1 workspace.
- [RFC 0003](docs/rfc-0003-capabilities-and-placement.md) — capabilities and `PlacementPlan`.
- [RFC 0004](docs/rfc-0004-scheduler-admission.md) — admission and rejection.
- [RFC 0005](docs/rfc-0005-model-virtualisation.md) — profiles and virtual models.
- [RFC 0006](docs/rfc-0006-autotune-telemetry.md) — telemetry and benchmarks.
- [RFC 0007](docs/rfc-0007-model-registry.md) — model registry and verified artifacts.
- [RFC 0008](docs/rfc-0008-moe-policy.md) — MoE expert-cache policy and telemetry.
- [RFC 0009](docs/rfc-0009-learning-loop-validation.md) — end-to-end mock learning loop.
- [RFC 0010](docs/rfc-0010-speculative-lifecycle.md) — speculative decoding lifecycle.
- [RFC 0011](docs/rfc-0011-model-catalog.md) — catalog snapshot, fit bands and import re-check.
- [RFC 0012](docs/rfc-0012-ubm-perception-sidecar.md) — brain-signal perception sidecar (proposed).

The sidecar wire format is in [PROTOCOL.md](protocol/PROTOCOL.md).

## Brain signals (planned)

[RFC 0012](docs/rfc-0012-ubm-perception-sidecar.md) plans a separate perception
sidecar for brain recordings: EEG, MEG, iEEG, fMRI and fNIRS. This is research
software, not a medical device. Do not use it to diagnose a condition, choose a
treatment, or interpret a person's brain state for care. A clinician decides
health questions.

Processing stays on this machine. The user consents before a file is read, and
raw files and embeddings are deleted together on request. The weights are
CC BY-NC 4.0, non-commercial. Newton does not bundle them. The user starts the
download after a clear warning.

## Build

Rust 1.80 or newer. On Windows, use `build.cmd`. It loads the Visual Studio
environment, because Git's `link.exe` can otherwise shadow the MSVC linker.

```bat
cd newton
build.cmd check --workspace --all-targets
build.cmd test --workspace
```

On Linux and macOS, run `cargo` directly.

The dev and test profiles set `debug = 0` for C dependencies. MSVC 14.5x fails
with `D8050` when the long SQLite command line is written to debug records.
Release builds are unaffected.

## Desktop app

`build-desktop.cmd` builds `newtond` and the Tauri window, then puts a Newton
shortcut on the Desktop and in the Start Menu. The shortcut starts
`target/release/Newton.exe` from the project folder.

```bat
build-desktop.cmd
```

The app starts `newtond.exe` from next to itself (or from `target\release`) when
nothing answers on `127.0.0.1:8422`, waits for `/health`, then opens the shell.
It uses the project folder as the engine's working directory, so the app and a
manual run share `data/newton.db` and `tools/llama.cpp`. Closing the window stops
the `newtond` process that the app started.

A chat request that names another registered model loads that model, so an
agent app can change the model. The largest prompt a request makes raises the
context for the rest of the process: a later model switch keeps that context
instead of loading 8,192 tokens again. Without this, one long prompt paid a
reload after every switch.

The OpenAI chat endpoint accepts `tools` and `tool_choice` and passes them to
llama-server. A call comes back as `message.tool_calls` with `finish_reason`
`tool_calls`, or as a `tool_calls` delta in a stream. Send the result back as a
`tool` message with `tool_call_id`.

The app starts the model at the largest context Newton plans for it
(`--profile performance`, up to 32,768 tokens). The balanced default stops at
8,192, so a client with a long agent prompt made the engine reload the model in
the middle of a request. The app also passes `--llama-no-thinking`, so a model
that writes its plan into the reply answers directly instead: the plan looked
like noise and used up the answer tokens.

The app always starts a real engine, so a restart needs no manual step. It finds
`llama-server.exe` under `tools\llama.cpp` (CUDA, then Vulkan, then CPU), passes
the newest GGUF file in `data/models` with `--model`, and uses `8423` or the next
free port when another server holds it. It never starts the mock backend,
because that backend echoes the prompt instead of answering. When it finds no
`llama-server.exe`, it does not start the engine.

The app writes `data/launcher.log` (what it started and how the start ended) and
`data/newtond.log` (the engine output). The window has no console, so these two
files are the only record of a start.

If the window cannot start, the app writes the reason to `data/launcher.log`
and shows a dialog. A common reason is a Low integrity label on `Newton.exe`:
WebView2 then fails with `The requested resource is in use` (`0x800700AA`).
The workspace folder gives new files a Low label. Every `build.cmd` build sets
the Medium label on the `Newton.exe` it wrote, in `target\debug` or
`target\release`, whatever the arguments. `build-desktop.cmd` uses `build.cmd`.
A plain `cargo build` does not set the label.

A running app cannot be replaced by a build. If `Newton.exe` is open, the link
fails with `Access is denied`, and `build.cmd` then says to close the Newton
window and build again.

After the start the app watches `/health` in the background, so the window opens
at once. A child that exits is a failed start, and the app starts once more
without `--model`, so the shell and the Models tab stay usable when the model
does not fit or does not load. A child that is still alive is a model that is
still loading: the app keeps it and starts no second engine. The app never stops
a live child on a timer.

When Newton falls back to Vulkan, the launcher passes `--llama-device Vulkan1`,
so the RTX A5000 is used, not the Intel iGPU.

`newtond` checks the llama-server process every 2 seconds. If the server exits,
the model becomes unloaded and its reservation is released.

The window has five tabs: Overview (engine, hardware, backends, scheduler
ledger, resource delta), Models (import, load with placement and behaviour
profiles, strict verify, plan preview, recommendation, variants, reregister,
OpenAI model list), Chat (profile, temperature, max tokens, cancel), Scheduling
(placement preview, profiles, virtual models, resolve, MoE route history) and
Telemetry (plan outcomes, runs, benchmarks, MoE plans, restore events).

The Chat page uses the WebView voice APIs when they work. If the microphone or
speech synthesis is missing, `newtond` falls back to Windows speech output and
local `faster-whisper` input. Each assistant answer also has its own Read aloud
button.

The input fallback is pinned and checked. Install its Python packages from
`tools/voice_requirements.txt`, then run the check:

```text
python -m pip install -r tools/voice_requirements.txt
python tools/voice_check.py
```

`voice_check.py` prints one JSON object with the package versions and the
pinned `tiny.en` revision. The model cache stays under `data/voice`. The API
route `GET /v1/newton/voice/status` runs the same check. Clicking the Mic again,
or sending a message while it listens, cancels the request and calls
`POST /v1/newton/voice/stop`. That route kills the active speech process or
Python listener, so neither can keep running in the background.

If the package or import check fails, the fallback cannot record. The Mic button
stays available; its tooltip shows the status error. A missing model cache is
not an error: the first click downloads the pinned revision. The Windows speech
output path has no Python dependency.

## Run

A backend is required. Start with the in-process mock:

```bat
build.cmd run -p newton-cli -- --mock
```

The server binds to `127.0.0.1:8422` only by default. Use `--host 0.0.0.0` to
listen on other interfaces.

Authentication is off when `NEWTON_API_TOKEN` is unset. Set it to require the
token on requests from other computers; same-machine loopback requests stay
open so the bundled UI keeps working. `/health` and CORS preflight stay open
for everyone. Callers send `Authorization: Bearer <token>` or `X-API-Key`. The
token is read from the environment only, so it does not show up in the command
line.

A reverse proxy that runs on this computer connects from loopback, so it
bypasses the token. The token only checks direct requests from other computers.

```bash
curl http://127.0.0.1:8422/health
curl http://127.0.0.1:8422/v1/newton/hardware
curl http://127.0.0.1:8422/v1/newton/backends
curl http://127.0.0.1:8422/v1/newton/scheduler
```

Import a GGUF file and preview the scheduler plan:

```bash
curl -X POST http://127.0.0.1:8422/v1/newton/models \
  -H "content-type: application/json" \
  -d '{"path":"C:/models/model.Q4_K_M.gguf"}'

curl -X POST http://127.0.0.1:8422/v1/newton/schedule/preview \
  -H "content-type: application/json" \
  -d '{"model_id":1,"profile":"balanced"}'

curl -X POST http://127.0.0.1:8422/v1/newton/load \
  -H "content-type: application/json" \
  -d '{"model_id":1,"profile":"balanced"}'
```

Chat with streaming:

```bash
curl -N -X POST http://127.0.0.1:8422/v1/chat/completions \
  -H "content-type: application/json" \
  -d '{"model":"local","stream":true,"messages":[{"role":"user","content":"hello"}]}'
```

`finish_reason` follows the terminal row. A completed run reports `stop` or
`length`. A user cancel reports `cancel`. A run stopped by off, an incomplete
stream or a backend error reports `error`. An off cancel never reports `stop`
or `length`. A cancelled stream with no finish chunk ends with `[DONE]` and no
`finish_reason`. An `error` terminal also carries `error_kind`.

`cancel` and `error` are not standard OpenAI finish reasons. Newton uses them
for non-standard terminal states. Standard clients should treat an unknown
finish reason as terminal.

The mock backend echoes words. It tests the scheduler, API, registry and
streaming path; it does not produce a real answer.

Use the real llama.cpp adapter:

```bat
build.cmd run -p newton-cli -- --llama-server llama-server --llama-cuda
build.cmd run -p newton-cli -- --llama-server llama-server --llama-vulkan
build.cmd run -p newton-cli -- --llama-server llama-server --llama-vulkan --llama-device Vulkan1
```

`llama-server` must be on PATH or given as a path. Add `--llama-cuda` only
when the binary is a CUDA build, or `--llama-vulkan` for a Vulkan build. Use
one, not both. `--llama-device <NAME>` passes `--device <NAME>` to llama.cpp
and pins one GPU. Vulkan sees two GPUs on this machine, so use
`--llama-device Vulkan1` to get the RTX A5000 instead of the Intel iGPU. Get
the names from `llama-server --list-devices`.

On this machine, CUDA is faster than Vulkan. In a llama-bench test with the
same model (Qwen4-35B-A3B-Uncensored, IQ2_XS), both builds read a 512-token
prompt at about the same speed, but CUDA generated about 68 tokens/s against
about 51 tokens/s on Vulkan. The launcher keeps CUDA first for this reason.

mmap is the default. `--llama-no-mmap` turns it
off. `--llama-mlock` adds `--mlock`; it is opt-in and can fail on Windows. The
adapter uses `--metrics` and the selected KV cache type. In strict mode it
checks the registered SHA-256 before it starts the process. It always waits for
`/health`.

The adapter was live-tested on Windows with llama.cpp b12977 (CPU) and the
3.7 MiB `tinymoe2m.F16.gguf` fixture. Load, chat, streaming, cancellation and
unload worked. A client abort wrote one `cancelled` outcome with 170 streamed
tokens, the upstream predicted-token count stopped, and unload left the ledger
empty. The 4-token gap between streamed tokens and the server's predicted count
is buffering, not a leak. The chat response reported `prompt_tokens: 50`, not
zero. A CPU-only run
recorded `peak_vram_mb: null` with `peak_measurement_source: none`. A changed
artifact returned HTTP 409 with both hashes and one `artifact_mismatch` outcome.
A forced 1B-token context returned HTTP 502 with
`error_kind = out_of_memory`, one failed outcome at `stage = backend_load`, and
an empty ledger. The installed server is
`tools/llama.cpp/b12977/llama-server.exe`. It is not on PATH.

Use the reference sidecar instead:

```bat
build.cmd build -p newton-mock-sidecar
build.cmd run -p newton-cli -- --sidecar target\debug\newton-mock-sidecar.exe --model C:\models\model.Q4_K_M.gguf
```

The sidecar path must be an executable that implements
[PROTOCOL.md](protocol/PROTOCOL.md).

## Profiles

A profile is behaviour, not weights:

```bash
curl -X POST http://127.0.0.1:8422/v1/newton/profiles \
  -H "content-type: application/json" \
  -d '{
    "id":"developer",
    "name":"Developer",
    "model_id":1,
    "variant":"native",
    "system_prompt":"You are a precise coding assistant.",
    "generation":{"temperature":0.2,"max_tokens":2048},
    "tool_permissions":["read_file"]
  }'
```

Then chat with `"profile_id":"developer"`.

A virtual model maps capabilities to models and profiles:

```bash
curl -X POST http://127.0.0.1:8422/v1/newton/virtual-models \
  -H "content-type: application/json" \
  -d '{
    "id":"hermes-prime",
    "name":"Hermes Prime",
    "bindings":[
      {"capability":"coding","model_id":1,"profile_id":"developer","priority":0},
      {"capability":"reasoning","model_id":1,"priority":0}
    ]
  }'

curl -X POST http://127.0.0.1:8422/v1/newton/resolve \
  -H "content-type: application/json" \
  -d '{"virtual_model_id":"hermes-prime","capability":"coding"}'
```

The loaded model must match the resolved profile. A profile for another model is
rejected with `409`; Newton does not silently switch models yet.

A native profile gets `variant_<model_id>_native` automatically. A non-native
profile must name a registered variant of the same model. Register one variant
file:

```bash
curl -X POST http://127.0.0.1:8422/v1/newton/models/1/variants \
  -H "content-type: application/json" \
  -d '{"path":"C:/models/model-abliterated.Q4_K_M.gguf","variant":"abliterated"}'
```

The response contains the `variant_id` and the content-addressed artifact. Put
that ID in the profile. `POST /v1/newton/load` with `"profile_id":"free"` then
loads the bytes of that variant: Newton verifies the variant path and hash, not
the native row.

There is no global "refusal off" switch. Behaviour comes from a different
artifact variant, not an engine flag. A backend may declare `refusal_control`
for a runtime policy, but Newton has no such switch today and does not invent
one. `refusal_policy` on a variant is a label, not a promise from the backend.

## Scheduler

`POST /v1/newton/schedule/preview` returns a `PlacementPlan` without reserving
it. `POST /v1/newton/load` admits the plan before loading. The ledger holds the
claim until unload.

- VRAM budget: 90% of free VRAM.
- RAM budget: 85% of available RAM.
- Planning reduces context, uses partial offload, or falls back to CPU before it
  rejects.
- An active KV cache is never placed on SSD.
- Reservations are estimates. A backend can still OOM; the error is shown, and
  the reservation is released.

`GET /v1/newton/scheduler` shows the snapshot, reservations and claimed bytes.

## Verified artifacts

Newton calculates a SHA-256 hash when it imports a GGUF file. It stores the hash
with the model record. A second file with the same bytes resolves to the same
record. A known path with different bytes is rejected at import.

Before `POST /v1/newton/load` unloads the current model, Newton checks the file.
The fast path trusts a cached hash only when the path, size and modification time
all match. Set `"strict_verify": true` (or `--strict-verify`) to force a full
SHA-256. A mismatch returns `409 artifact_mismatch` with `expected_sha256`,
`actual_sha256` and `path`. Newton's local check is the authority. The llama.cpp
adapter reports a hash only when it hashed the file in strict mode.

The frozen identity contract is in `newton-core::registry`. `ModelId` names the
logical model. `ArtifactId` names the exact bytes, derived from the hash as
`sha256:...`. `VariantId` names one model-and-artifact configuration. The store
has `logical_models`, `artifacts`, `variants` and `artifact_verification`
tables. Profiles carry `variant_id`; a native profile gets it automatically, and
a non-native profile must name a registered variant. The numeric `model_id`
stays for compatibility, so this is a staged migration, not a silent break.
New plan outcomes, MoE plans, restore events and scheduler reservations write
both `model_id` and `variant_id`. The store rejects an artifact, hash or variant
that does not agree with the model identity. Readers use `variant_id` first and
fall back to `model_id`. A
variant switch updates artifact, hash and variant in one row update. Old rows
keep their numeric `model_id`; on open, the migration recovers it from a
legacy plan signature when needed.

Use `POST /v1/newton/models/:id/reregister` to replace changed bytes:

```json
{"path":"C:/models/model.Q4_K_M.gguf","confirm":true,"migrate_profiles":false}
```

The old artifact row stays for provenance. A loaded model returns
`409 artifact_in_use`. Profiles also block the change with `409` unless
`migrate_profiles` is true. See [RFC 0007](docs/rfc-0007-model-registry.md).

## MoE policy

`newton-moe` holds the expert-cache contracts. It does not allocate VRAM or touch
expert tensors. A backend applies the cache; Newton plans and measures it.

- The load path reads `expert_count`, `expert_used_count`, the MoE layer count
  and per-layer expert sizes from the GGUF. It plans after the model
  reservation, using the free scheduler headroom and the history for that exact
  artifact. The planner uses the largest expert size.
- A MoE plan is a typed request. It is ledger-reserved only when the backend
  declares enforceable expert-cache accounting. Otherwise it is advisory and
  capped at zero ledger bytes. The backend must not exceed an advisory cap.
- Newton sends `newton.moe_plan` only when the backend declares
  `moe_expert_cache` and the plan is active. A disabled plan is local telemetry
  and is never sent. Mainline llama.cpp does not declare the capability, so it
  gets a local disabled plan with `backend_unsupported` and no
  `newton.moe_plan` key.
- The planner returns `Disabled`, `GlobalHot` or `GlobalAndLocal`.
- `ExpertCacheBudgetPolicy` is a parameter: 15% default, 5–40% bounds. The
  percentage applies to scheduler-approved headroom, not total installed VRAM.
  The plan is also capped by total expert bytes.
- Each load records the plan, its `budget_cap`, its enforcement mode and the
  bytes held in the ledger. `GET /v1/newton/moe/plans` lists these records.
  They do not claim that a backend applied the cache.
- `POST /v1/newton/moe/routes` adds routed-expert history for a model or
  variant artifact. The store is in memory, drops entries older than 24 hours
  on write, and keeps at most 100,000 entries per artifact. It resets on
  restart. No real backend reports routes yet.
- No history, stale history or no approved VRAM leaves the policy to the backend
  or selects the CPU cold path.
- Unknown expert size produces `UnknownExpertSize` and disables numeric
  budgeting. It is never treated as zero.
- Prefetch and `PredictedNextUse` eviction are not promised in v1. They need a
  backend-declared hook.
- `MoeTelemetry` is typed: hits, misses, upload bytes, prefetch counts, CPU/GPU
  expert runs and evictions.

The mock history store is process-local and decays. No backend returns
`MoeTelemetry` yet. See [RFC 0008](docs/rfc-0008-moe-policy.md).

## Speculative decoding (Step 2B)

Step 1 added the contract. Step 2A added combined-claim admission. Step 2B
moves plan and admission before the old model unloads, verifies the draft
artifact and loads it in the backend-declared order. No backend reports draft
counters yet; that telemetry is 2D.

> Speculative decoding is supported for load, chat and engine-off. 2D telemetry
> is still pending. A backend must still declare `speculative_decoding` and
> implement `load_draft_model`; the current llama.cpp adapter does not yet
> load a draft, so it rejects a speculative load before admission.

- `SpeculativePlan` names the draft artifact, its hash, its variant, its
  tokenizer identity, `draft_ngl`, `draft_ctx`, `max_draft_tokens`, the
  acceptance policy and `fallback_allowed`. `fallback_allowed` is false by
  default. Newton never turns speculative decoding off silently.
- `SpeculativeTelemetry` holds `draft_tokens`, `draft_accepted`,
  `draft_rejected`, `draft_acceptance_rate` and the draft tier bytes. Every
  field is optional. Unknown is `null`, never zero. The rate is derived from
  the counters, not trusted from the backend.
- `CombinedClaim` holds the target `ResourceClaim`, an optional `DraftClaim`
  and an optional `StreamingClaim`. **Draft bytes must never be stored in
  `expert_cache_bytes`.** Expert eviction must not be able to touch the draft
  model.
- `DraftClaim.kv_cache_bytes` is computed from draft GGUF metadata as
  `draft_ctx * draft_kv_per_token_bytes`. A caller-supplied byte number is not
  trusted. If the draft GGUF lacks `block_count`, `embedding_length`,
  `head_count`, `head_count_kv` or `context_length`, the cost is unknown.
  Admission rejects with `draft_kv_metadata_missing`; Newton never defaults to
  zero.
- The draft is VRAM-resident in v1. If it does not fit, the plan is rejected.
  Newton does not stream the draft per token.
- `BackendCapabilities.draft_model_separate_process` says the backend can run
  the draft in its own process. `speculative_decoding` stays the only
  speculative capability flag.

### Tokenizer identity

`TokenizerIdentity` stores `model_type`, `vocab_size`, `tokenizer_hash` and an
optional `special_tokens_hash`. Import reads `tokenizer.ggml.model`,
`tokenizer.ggml.tokens`, `tokenizer.ggml.token_type`, `tokenizer.ggml.merges`,
`tokenizer.ggml.bos_token_id`, `tokenizer.ggml.eos_token_id`,
`tokenizer.ggml.pad_token_id`, `tokenizer.ggml.unk_token_id`,
`tokenizer.ggml.added_tokens` and `tokenizer.ggml.vocab_size`.

Every field and both hashes come from the `tokenizer.ggml.*` keys. A
`per_layer_token_embd.weight` tensor (the PLE, a per-layer token embedding
table used by the Qwen4 builds) is model data, not tokenizer data. It never
enters `tokenizer_hash` or `special_tokens_hash`.

The hash is canonical and versioned. The stored value is `v1:<hex>`. The
version is compared first; a different version returns
`tokenizer_hash_version_mismatch`, not a generic hash mismatch. The
`newton-tokenizer-v1` byte format is:

```text
"newton-tokenizer-v1\0"
+ length-prefixed model_type (u32 little-endian)
+ u32 vocab_size
+ u32 token_count
+ for each token id in order: u32 length + bytes
+ u32 token_type_count
+ for each token type: u8
+ u32 merge_count
+ for each merge: u32 length + bytes
+ u32 added_token_count
+ for each added token sorted by id: u32 length + bytes + u32 id + u8 type
```

Every variable field is length-prefixed. Added tokens are sorted by id; the id
is the position in the token list, and an added token that is not in the list
sorts last. `tokenizer_hash` covers the token list, token types, merges and
added tokens.

`special_tokens_hash` is a separate `v1:<hex>` value. The
`newton-special-tokens-v1` format covers BOS, EOS, PAD and UNK, sorted by name.
Added tokens are not repeated there.

`vocab_size` always comes from the token list when it is present. A separate
`tokenizer.ggml.vocab_size` never overrides it; a disagreement adds
`vocab_size_mismatch` to the typed `tokenizer_warnings` JSON array and does not
block the import. If the token list is missing, the identity is `None`, the
warning is `token_list_missing`, and speculative decoding stays disabled with
`tokenizer_identity_missing`. The other typed codes are
`special_tokens_partial` and `tokenizer_identity_drift`. UI and autotune read
codes, not free text.

`draft_compatible` requires both identities and equal model type, vocabulary
size and token hash. The special-token rules are:

- both `None`: the field compares equal, but the identity is partial and
  speculative decoding is rejected with `tokenizer_identity_partial`;
- one `None`, one `Some`: `special_tokens_mismatch`;
- both `Some` and equal: compatible;
- both `Some` and different: `special_tokens_mismatch`.

The artifact row is the source of truth. The `models` row is a mirror for
legacy code and the UI. If they differ, the artifact wins and the claim
decision records `tokenizer_identity_drift`. Newton does not fix the model row
during a load. A missing model mirror is not a missing identity: compatibility
uses the artifact row and records the drift warning.

A hash without the `v1:` prefix is a legacy plain hash. Newton does not compare
it to a versioned hash. Speculative decoding is rejected with
`tokenizer_hash_version_unsupported`, even when both sides are legacy. A `v2:`
hash returns `tokenizer_hash_version_mismatch`. Re-import or an explicit
backfill (`ModelStore::set_artifact_tokenizer`) is required before a legacy row
can enable speculative decoding.

The `models` and `artifacts` tables have nullable tokenizer columns. The
migration does not backfill them. A legacy row stays usable for normal loads,
but speculative decoding is unavailable until a re-import or an explicit
backfill.

### Admission (Step 2A)

`claim_for` takes a `ClaimInput` built from the verified artifact rows and
returns a `ClaimDecision` with the full `CombinedClaim` and any warnings. The
target tokenizer comes from the artifact row; the model row is the mirror.

- With no speculative plan, `claim.draft` is `None`, `claim.streaming` is
  `None`, and the target claim is identical to the old claim.
- The function builds the whole claim before any reservation. It never reserves
  target bytes and then rejects the draft.
- Typed rejections are `speculative_unsupported`, `draft_artifact_mismatch`,
  `tokenizer_incompatible` (with the inner reason),
  `tokenizer_identity_missing`, `draft_out_of_memory`,
  `draft_kv_metadata_missing` and `out_of_memory`.
- `DraftClaim.kv_cache_bytes` is computed as
  `draft_ctx * draft_kv_per_token_bytes`. A caller number is not trusted.
- `PlacementPlan` carries `draft_claim` and `streaming_claim`. `admit` checks
  the target plus draft totals atomically, and the ledger holds the total.
  Draft bytes never enter `expert_cache_bytes`.
- `ClaimInput` carries the verified `target_artifact_sha256` and
  `draft_artifact_sha256`, plus the target and draft artifact tokenizer
  identities. Compatibility is tied to the verified bytes, not the path or the
  requested plan identity.
- `ClaimDecision.warnings` is persisted in the outcome `warnings_json` column as
  typed codes. A rejection outcome records `stage = admission`, the typed
  `error_kind`, `target_artifact_sha256` and `draft_artifact_sha256` when known,
  and takes no reservation. The ledger is unchanged and the old model stays
  loaded.

### Load order (Step 2B)

1. Resolve and fully verify the target artifact hash.
2. Resolve and fully verify the draft artifact hash.
3. Check tokenizer compatibility. Reject with a typed reason when it is
   missing or mismatched.
4. Build the target plan, the speculative plan and the combined claim.
5. Admit the combined claim atomically.
6. Only then unload the old model.
7. Load the draft first when `draft_model_separate_process` is true, then the
   target. A backend that needs the target first must document that order.
8. If a new load fails, stop any new backend, release the combined claim, try
   the existing restore path and record the typed failure.
9. If restore fails, record `restore_failed` and leave the ledger empty.

This order is implemented. The API resolves the draft by variant, artifact id
or SHA-256, verifies its bytes and reads its GGUF KV metadata. It plans and
checks the combined claim with the old reservation excluded, then calls
`admit_replacing`. The old reservation is released only after the backend
confirms the unload. A same-size swap therefore does not fail because the old
model still holds its own claim.

`available_excluding` returns the whole old combined claim: target VRAM and
RAM (including expert cache), draft VRAM and RAM, and the streaming slot. Draft
KV bytes are inside `draft_claim.vram_bytes`; Newton does not add them a second
time. After the swap, the ledger holds exactly one combined entry. The old
target and draft are released together, so no orphan draft claim remains. The
tests cover speculative-to-speculative, speculative-to-target-only and
target-only-to-speculative swaps.

2C removed the `speculative_not_ready` guard after the engine-off tests
passed. The typed outcome kind stays for historical rows; new loads do not
write it. A disabled plan is ignored and is not persisted.

`speculative_decoding` must be true on the backend. A backend with
`draft_model_separate_process = false` loads the target first, then the draft.
On a failed swap, Newton unloads any new draft and target, releases the combined
claim, restores the old artifact by hash, and reloads its draft when it had one.
A failed restore records `restore_failed` and leaves the ledger without a new
claim.

### Engine off with a draft (Step 2C, done)

`LoadedModel` stores `draft_handle`, `draft_backend`, `draft_artifact_id` and
`draft_plan`. A normal unload stops the draft first. Off cancels both runs,
waits the grace period, force-stops the draft tree and then the target tree,
and checks both. Reservations are released only after both are dead. If either
survives, off returns `500 engine_off_failed` with `backend_alive: true`, keeps
the model, draft, reservation and run rows, and sets state `error`. `on` stays
rejected while the state is `error`. A run that finishes normally records status
`ok`, outcome `ok`, stage `generate` and no error kind. A run stopped by
off records status `failed`, outcome `failed`, error kind `interrupted_by_engine_off`,
no cancel reason and stage `generate`; a load cancelled by off
keeps `engine_stopped`. A user cancel records `cancelled`, outcome `cancelled`,
`error_kind = null`, `cancel_reason = user` and stage `generate`. A stream that
ends with no `Finished` event and no cancel records `failed` with
`incomplete_stream` at stage `generate`.

All terminal chat writes use one resolver. The first commit writes the row; a
later signal returns that row and cannot rewrite it. Before commit, off
outranks a user cancel, which outranks a shutdown, which outranks a client
disconnect. A shutdown without off stores `cancelled` / `cancelled`,
`cancel_reason = shutdown`, `error_kind = null`, stage `generate` and finish
reason `cancel`. The cancel origin is typed: user, engine off, client
disconnect, shutdown or unknown. Unknown maps to `cancel_error` and logs a
warning. The timeout path uses the same resolver.

Old rows are migrated on open by schema versions 12, 13 and 14. Each migration is
transactional and runs once. A second open changes zero rows. Old chat, load and
restore rows with status `completed` become `ok` / `ok`. Old admission rejects
become `rejected` / `rejected`. Old off rows become `failed` / `failed` with
error kind `interrupted_by_engine_off` and no cancel reason. Version 14 clears a
legacy off cancel reason. Old cancel rows get
`error_kind = null` and finish reason `cancel`. A known user reason stays
`cancel_reason = user`; a row with no known cause gets `unknown`. An invariant
runs after every migration and fails the open if a split vocabulary remains.
`ADMISSION_ONLY_ERROR_KINDS` is the one source of truth for the invariant and
the write guard. A new admission reason must be added to that constant and to
the test that enumerates it.

Compatibility: clients that read status or outcome `completed` for chat must read
`ok`. Load and restore success also changes from `completed` to `ok`. The reason
for a failure is in `error_kind`. `cancelled` is neutral, not an error. The
`completed` input alias is deprecated. Newton never emits it.

Do not add `old_model_loaded` or `reservation_taken` as outcome columns. Derive
them from `GET /v1/newton/engine` and the scheduler ledger at render time.
Outcomes are a log, not a source of truth for current state.

## Failed restore

A failed swap attempts restore by artifact ID and expected hash, not by path. If
verification fails, Newton records `restore_failed` and leaves the ledger empty
rather than loading unverified bytes. The failed load response includes
`restore_failed: true`, the reason and the event route in its details.
`GET /v1/newton/restore-events` lists the old artifact ID, expected and actual
hashes, ledger state and reason.

Newton hashes the file before admission. A backend that can hash also returns
`artifact_sha256`; Newton rejects a mismatch. If the backend cannot hash, a small
time-of-check/time-of-use window remains. See RFC 0008.

For a speculative old model, restore is all-or-nothing speculative restore.
Newton verifies the old draft bytes before re-admission. If the draft bytes
changed, restore refuses the draft and the target, records `restore_failed`
with `draft_artifact_sha256`, `target_artifact_sha256` and
`error_kind = draft_artifact_mismatch` (or `draft_restore_failed`), and leaves
the ledger empty. It never restores the target alone: that would disable
speculative decoding without an explicit user decision. The non-speculative
restore path is unchanged.

## Autotune

`newton-autotune` is statistics-driven. It does not use machine learning. It
compares budget trials with one fixed score: throughput and hit rate add;
uploads, CPU time, VRAM pressure, latency and OOM events subtract. A minimum
sample count is required. Hysteresis stops a change on a small gain.

Every attempt records a plan outcome when it starts, with status `running`.
Later transitions set `ok`, `rejected`, `failed` or `cancelled` on the same row,
so cancelled runs, verification failures and backend exits cannot disappear.
The outcome column uses the same word as the status. A normal chat finish is
`ok`; a load or restore that reaches its active state is `ok`; an admission
reject is `rejected`. The
row links to `moe_plan_id` and `moe_cap_reason`, and it records `stage`:
`verification`, `admission`, `backend_load`, `active`, `generate`,
`inference` or `unload`. Thus an admission OOM and a backend-load OOM both
have `error_kind = out_of_memory` but different stages. `error_kind` also
records `engine_stopped`, `engine_off`, `interrupted_by_engine_off`,
`incomplete_stream`, `cancel_error`, `artifact_mismatch` or `restore_failed`.
A normal user cancel is not an error: its `error_kind` is null and
`cancel_reason = user`.

Peak VRAM and RAM use MB columns and stay null when no measured or
backend-reported source exists. `peak_measurement_source` is
`process_scoped`, `backend_reported`, `none` or `legacy_total_gpu`. The last
value marks rows written before process-scoped sampling; do not train on it.
`list_trusted_plan_outcomes` filters those rows out. On startup, a `running`
row left by a dead process becomes `failed` with `error_kind = interrupted`;
the last known `stage` is kept. `prompt_tokens` is null when the backend did not
report a count, never a silent zero. A failed restore also has its own
`restore_events` row.

Synthetic tests cover concentrated traffic, distributed traffic, temporal
locality, a workload change, noisy data, a flat curve and one OOM event. A flat
curve keeps the prior budget. Synthetic data requires `allow_synthetic = true`;
production defaults to false. Every metric carries a `MetricSource`; only
`Measured` and `BackendReported` may train policy. See
[RFC 0006](docs/rfc-0006-autotune-telemetry.md).

## Learning loop

RFC 0009 proves the loop with the mock backend. `MockBackend::execute_moe`
accepts an approved plan and returns `MoeTelemetry` plus a
`RuntimeResourceDelta`. The profiles are `DiminishingReturns`, `LinearThenFlat`,
`Flat` and `Degrading`. A fixed seed controls noise. A configured observation
can return OOM.

The only conversion to tuner input is `newton-moe::build_observation`. It rejects
synthetic data unless explicitly allowed, rejects estimated decision metrics,
and enforces the telemetry confidence floor. `AutoTuner` returns a
`BudgetDecision` with a reason and evidence. Every decision has non-empty
evidence.

The scenario tests are in `newton-autotune`. The end-to-end mock test is
`newton-backends/tests/moe_loop.rs`. Autotune has no source reference to
`MoeTelemetry` or `RuntimeResourceDelta`; a test enforces that rule.

## API

| Method | Path | Purpose |
|---|---|---|
| GET | `/health` | Liveness |
| GET | `/v1/models` | OpenAI model list |
| POST | `/v1/chat/completions` | Chat, stream or JSON |
| POST | `/v1/newton/cancel` | Cancel active generations and record cancelled outcomes |
| GET | `/v1/newton/engine` | Engine state, loaded model, active runs and reservations |
| POST | `/v1/newton/engine/on` | Start or keep the engine on |
| POST | `/v1/newton/engine/off` | Stop runs, unload the model and stop the engine |
| GET | `/v1/newton/hardware` | Hardware snapshot |
| GET | `/v1/newton/backends` | Capabilities, metrics, loaded model |
| GET | `/v1/newton/scheduler` | Reservations and memory ledger |
| POST | `/v1/newton/schedule/preview` | Plan without reserving |
| GET | `/v1/newton/models` | List imported models |
| POST | `/v1/newton/models` | Import `{"path": "..."}` |
| GET | `/v1/newton/models/:id/recommendation` | Legacy estimator |
| POST | `/v1/newton/models/:id/reregister` | Replace native artifact bytes; 409 when in use |
| POST | `/v1/newton/models/:id/variants` | Register an abliterated or custom variant artifact |
| GET | `/v1/newton/variants/:id` | Read a variant and its artifact |
| POST | `/v1/newton/load` | Plan, admit and load |
| POST | `/v1/newton/unload` | Unload and release |
| GET/POST | `/v1/newton/profiles` | List or upsert profiles |
| GET/DELETE | `/v1/newton/profiles/:id` | Read or delete |
| GET/POST | `/v1/newton/virtual-models` | List or upsert virtual models |
| GET/DELETE | `/v1/newton/virtual-models/:id` | Read or delete |
| POST | `/v1/newton/resolve` | Resolve a capability |
| GET | `/v1/newton/runs` | Recent inference telemetry |
| GET | `/v1/newton/plan-outcomes` | Recent plan signatures and outcomes |
| GET | `/v1/newton/moe/plans` | Recent MoE cache plans and cap hits |
| POST | `/v1/newton/moe/routes` | Add routed-expert history for an artifact |
| GET | `/v1/newton/restore-events` | Recent failed-restore events |
| GET | `/v1/newton/resource-delta` | Measured VRAM delta from the loaded backend, when available |
| GET | `/v1/newton/benchmarks` | Explicit benchmark rows |

`GET /v1/models` lists every imported model. When two artifacts share a name,
the id adds the registry number, for example
`Qwen4-35B-A3B-Uncensored (#2)`. A chat request that names another imported
model loads it first, when no run is active. A 35B model takes about 20-30
seconds to load.

The engine starts in the `on` state. `on` does not start a backend process. It
only permits loads; the next load starts the backend. The state table is:

| From | Request | Result |
|---|---|---|
| `on` | off | `stopping`, then `off`; graceful, then force-kill |
| `off` | on | `starting`, then `on` |
| `off` | off | `changed: false`, stay `off` |
| `on` | on | `changed: false`, stay `on` |
| `starting` | off | cancel the load, force-stop any spawned backend, go `off` |
| `starting` | on | `409 engine_starting` |
| `stopping` | on | `409 engine_stopping` |
| `stopping` | off | wait for the stop to resolve, then `off` |
| `error` | off | allowed; retry the stop, then `off` |
| `error` | on | `503 engine_error`; off first |

`starting` means a load is in progress. `on` during it is a conflict, not a
second start. `off` cancels the load token. A backend that spawns a process
must stop that process tree before it returns.

`POST /v1/newton/engine/off` cancels active runs with `engine_stopped`, then
unloads the model and releases its reservation. The response is:

```json
{
  "state": "off",
  "changed": true,
  "timed_out": false,
  "remaining_runs": 0,
  "engine_uptime_secs": 0,
  "process_uptime_secs": 900
}
```

`remaining_runs` counts only runs that are still `running`. `timed_out: true`
means the 5 second graceful wait expired and a force-kill was attempted. On a
successful force-kill, `state` is `off`, `remaining_runs` is 0 and the ledger is
empty. On a failed force-kill, off returns `500 engine_off_failed` with
`backend_alive: true`, `remaining_runs > 0`, the ledger retained and state
`error`. A graceful stop has `timed_out: false` and `remaining_runs: 0`.

If a run does not stop within 5 seconds, off force-stops the backend process
tree and waits for its exit. Runs that are still registered become `failed` with outcome `failed` and
error kind `interrupted_by_engine_off`, and only then are reservations
released. If the
backend survives the forced stop, off returns `500 engine_off_failed` with
`backend_alive: true`, the state becomes `error`, and the model, reservation and
run rows stay in place. Call off again to retry; on is rejected until off
succeeds.

`POST /v1/newton/engine/on` returns `state`, `changed`, `engine_uptime_secs` and
`process_uptime_secs`.

`GET /v1/newton/engine` reports `engine_uptime_secs` (time in `on` since the last
off, reset by off) and `process_uptime_secs` (lifetime of `newtond`).

A chat request rejected while the engine is off, starting or stopping writes an
admission outcome with `outcome: "rejected"`, `error_kind: "engine_off"` or
`"engine_stopped"`, no artifact, and returns its `outcome_id` in the error
details.

### Desktop shell and development CORS

`newtond` serves the shell at `/` (files in `newton-desktop/`). It uses the real
routes: the engine switch calls `/engine/on` and `/engine/off` and polls
`/engine`; cancel calls `/cancel` and reads `/plan-outcomes`; the page also shows
models, MoE plans and restore events.

For a UI on another local port during development, the API echoes the exact
`http://localhost:<port>` or `http://127.0.0.1:<port>` origin in
`Access-Control-Allow-Origin`, adds `Vary: Origin`, and allows `GET`, `POST` and
`Content-Type`. It never sends a wildcard or credentials. A host such as
`localhost.evil.example` is rejected. The shipped shell is same-origin and needs
no CORS.

There is no authentication. Keep the server on loopback.

## Workspace

```
app/                   Tauri window; starts newtond and loads the shell
newton-desktop/        embedded shell HTML, CSS and JS
crates/
  newton-core/          contract, capabilities, scheduler/profile types, wire types
  newton-hardware/      local probes
  newton-models/        GGUF metadata, SQLite, estimator, profiles, runs, hashing
  newton-scheduler/     admission control and memory placement ledger
  newton-moe/           MoE cache planning, history and telemetry contracts
  newton-autotune/      statistics-driven budget tuner and synthetic tests
  newton-backends/      registry, mock backend, mock MoE loop, sidecar client
  newton-api/           axum HTTP API, OpenAI compatibility, SSE, profiles
  newton-cli/           newtond
  newton-mock-sidecar/  protocol reference and integration test
```

Dependency rule: `newton-core` knows nothing about HTTP or any inference engine.
Backends implement its trait. The scheduler is a first-class core decision, not
an optional backend feature.

## Tests

```bat
build.cmd test --workspace
```

The catalog panel test runs Node (`node --test`) from cargo. Install Node 20 or
newer, or set `NODE_BIN` to the node binary. The test fails when Node is
missing; it does not skip.

The suite covers:

- GGUF header and metadata parsing.
- SQLite import, profiles, virtual models, runs and benchmarks.
- SHA-256 import, duplicate detection, changed-file rejection and load verification.
- KV-cache math and profile recommendations.
- Scheduler full offload, context reduction, CPU-only plans, overcommit and
  release, and the no-KV-on-SSD rule.
- Deterministic virtual-model resolution and profile/model mismatch.
- Mock backend streaming and cancellation.
- End-to-end sidecar handshake, load, streaming and shutdown.
- Capability defaults and protocol event mapping.
- MoE planning limits, advisory versus ledger-reserved plans, decayed and
  bounded expert history, typed telemetry and a real 3.7 MiB Mixtral fixture.
- Identity newtypes, per-metric sources and signed runtime deltas.
- Synthetic autotune scenarios, OOM rejection and hysteresis.
- Decision reasons, evidence, confidence gates and cooldown.
- End-to-end mock MoE loop with fixed profiles and OOM recovery.

Engine lifecycle tests:

- Graceful off cancels a run with `engine_stopped` and releases the ledger.
- Forced off against a real uncooperative process tree: the parent, the child
  and both ports are gone; `timed_out: true` and `remaining_runs: 0`.
- Failed force-kill: `500 engine_off_failed`, `backend_alive: true`, the ledger
  is retained and the state is `error`.
- Off during `starting` cancels the load and ends `off`.
- On during `starting` returns `409 engine_starting`.
- CORS echoes the exact loopback origin with `Vary: Origin` and rejects foreign
  hosts such as `localhost.evil.example`.

The sidecar test spawns `newton-mock-sidecar`. It does not test a real engine.
The scratch database under `target/test-tmp/` is ignored by `/target` and
`*.db`.

## Next

1. Install a CUDA `llama-server` and test a 0.5B Q4 GGUF: load, chat,
   cancellation, unload, OOM and hash mismatch.
2. Real MoE execution and `MoeTelemetry` in a backend that declares
   `moe_expert_cache_accounting`.
3. Replace numeric `model_id` in profiles and virtual models with registry IDs.
   Dual-write now and make new reads use `variant_id`.
4. Add NVML, ROCm and Metal hardware detection. `nvidia-smi` is acceptable for
   the mock only.
5. Learn placement from recorded `plan_outcomes`, including the MoE link.
6. Add real system-RAM sampling, scheduler feedback and queue priorities.

## Non-goals for this phase

Newton does not reimplement matrix multiplication, change a model's quantization
at runtime, remove refusals with a magic toggle, or move arbitrary layers between
memory tiers. Quantization and abliteration are offline preparation pipelines.
The backend implements memory placement; Newton plans and admits it.

## License

Newton is licensed under MIT OR Apache-2.0. The full texts are in
[LICENSE-MIT](LICENSE-MIT) and [LICENSE-APACHE](LICENSE-APACHE). You may use
either one.
