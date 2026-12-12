# Changelog

## Fixed

- A streamed chat that is still prefilling sends an SSE comment every 5
  seconds, not every 15. An agent client that reads nothing for a long first
  token dropped the connection, and the drop cancelled a run that was alive.
  The comment line is valid SSE and every parser skips it.
- A chat request that needs a model switch or a context grow while a
  generation is running now answers `429` with `Retry-After` and a typed body
  (`model_switch_in_progress`, `context_grow_required`). A `409` reads as
  fatal to an agent client; a `429` with `Retry-After` is the one error every
  framework retries. The deferral also records a canonical admission row.
- The launcher binds the engine to a Windows Job Object that kills the whole
  tree when the app dies, and `newtond` binds `llama-server` the same way. A
  `TerminateProcess` cannot run cleanup, so a plain kill used to orphan
  `llama-server` with the port and the GPU memory held. A close with active
  generation runs now asks first instead of killing in silence.
- The context floor rises on the real prompt-token count the backend reports,
  not only on the characters-over-three estimate, so a later load keeps the
  room a real prompt needed. Every outcome row records
  `prompt_tokens_cached`, the tokens the backend served from its slot cache,
  which is what separates a slow prefill from a cached one. `ttft_ms` already
  measured the prefill; the cached count says how much of it was fresh work.
- The chat request body sets `cache_prompt: true` explicitly. An agent
  resends the whole conversation every turn; the slot cache keeps the common
  prefix, so each turn prefills only the new suffix.
- A chat request without `max_tokens` gets the rest of the model's context
  instead of a fixed 8,192, and every cap stays under the context minus the
  prompt. An agent that writes a long file no longer stops at 8,192 with
  `finish_reason: length`, and a runaway generation cannot overrun the window.

## Fixed

- The desktop app no longer panics when the window cannot start. It stops the
  engine, writes the reason to `data/launcher.log` and shows a dialog. The cause
  here was a Low integrity label on `Newton.exe`, which makes WebView2 fail
  with `0x800700AA` ("The requested resource is in use").
- `build.cmd` sets the Medium integrity label on the `Newton.exe` it wrote, in
  `target\debug` or `target\release`, after every build that leaves the file in
  place. No set of arguments can leave a Low label that breaks the window.
  `build-desktop.cmd` no longer repeats the step.
- A failed build no longer ends with a bare `Access is denied` when the Newton
  app is open. `build.cmd` checks for a running `Newton.exe` and says to close
  the Newton window before the next build.

- Port ownership is PID aware. The last child PID, program path, model SHA-256
  and alias go to `data/backend-owner.json` and are cleared when the child
  stops. A load stops a stale server that is ours, and refuses a foreign one
  with `port_in_use_foreign_process` and its PID, binary and kill command.
- After the health check the server must echo the random `--alias` that carries
  the registered SHA-256; otherwise the load fails with
  `artifact_handshake_failed` and no model is marked loaded.
- On start, `newtond` stops a stale `llama-server` only when its PID matches
  the ledger and its program matches the configuration. Any other listener is
  refused with `orphan_server_detected` and a suggested kill command; Newton
  does not kill a process it cannot prove it started. Before this, an old test
  fixture server could answer for every model.
- A chat request that names another registered model loads it, so an agent app
  changes the engine's model on its own.
- Newton remembers the largest prompt it has read. A later model load keeps at
  least that context, so a long agent prompt no longer pays a reload after every
  model switch. Before this, a switch with a small prompt loaded 8,192 tokens,
  and the next long prompt reloaded the model.
- The OpenAI chat endpoint now carries tools. `tools` and `tool_choice` go to
  llama-server unchanged, a `tool` message can name the call it answers, and a
  call comes back as `message.tool_calls` in a normal reply and as a
  `tool_calls` delta in a stream, which carries the `index` a client needs to
  match pieces to a call. Before this, the schema was dropped without a word,
  so an agent request got prose and no call.
- The desktop app starts the model at the performance context (up to 32,768
  tokens) instead of the balanced 8,192. A long agent prompt no longer makes the
  engine reload the model in the middle of a request, and the answer keeps its
  room.
- New `--llama-no-thinking` flag passes `enable_thinking: false` to the model
  template. A thinking model wrote its plan into the reply, so an answer that
  should have taken 8 tokens took 95, and a client read the plan as noise. The
  desktop app sets the flag.
- A chat request without `max_tokens` now allows 8,192 answer tokens, up from
  512. Reasoning tokens count toward this cap, so long reasoning answers were
  cut off. A profile or the request can still set a lower cap.
- The desktop app always starts a real engine. It passes `--llama-server` with
  the first build it finds (CUDA, Vulkan, CPU), the newest GGUF in
  `data/models` with `--model`, and a free `--llama-port` when `8423` is busy.
  It no longer falls back to `--mock`, which echoes the prompt and gives no
  answer. Before this, a restart with no `llama-server` build started the mock
  backend, and a restart always started with no model loaded.
- The desktop app no longer inherits its own stdout, stderr and stdin into
  `newtond`. From a GUI launch those handles made `CreateProcess` fail with
  `os error 50` (`The request is not supported`), so no engine started at all.
  The engine now writes `data/newtond.log`, and the app writes its own start
  record to `data/launcher.log`.
- The desktop app watches `/health` in the background after it starts the
  engine, so the window opens at once. A child that exits is a failed start,
  and the app starts once more without `--model`, so a model that does not fit
  or does not load no longer leaves the window waiting forever. A live child is
  never stopped on a timer: it is a model that is still loading, and stopping
  it could leave its `llama-server` child holding the port and GPU memory while
  a retry started a second engine.

## Catalog (Phase 1)

- New `newton-model-catalog` crate: metadata only. Entries carry declared,
  derived and measured capability levels, a size budget with typed errors and a
  suggested eviction, replace-in-slot per logical model, and a hardlink-ready
  `catalog/blobs/<sha256>` layout.
- `GET /v1/newton/catalog` lists entries and the budget. `POST
  /v1/newton/catalog/:id/import` imports a local file through normal model
  admission and records `imported`.
- Curated Hugging Face discovery. `POST /v1/newton/catalog/discover` lists the
  most downloaded GGUF repos from Qwen, unsloth and bartowski, reads JSON
  metadata only, and adds one artifact set per repo: Q4 is preferred, shards are
  grouped, and companion files (mmproj, imatrix, MTP, LoRA) are ignored. No
  `.gguf` body is requested. Over-cap candidates are skipped with a suggested
  eviction.
- Discovery fetches Hub metadata before it takes the catalog lock, so the
  catalog stays readable while the network is slow. The fetch and store steps
  are separate functions.
- One discovery runs at a time. A second call while one is running returns
  HTTP 409 `discover_in_progress`, so a double click cannot double the Hub
  traffic. The slot reopens when the run ends.
- The discovery slot is owned by the fetch task, not the HTTP request. A
  cancelled request no longer frees the slot while its Hub calls still run.
- The Hub boundary is the `CatalogHub` trait, held on `AppState`. Tests inject
  `FakeHub`, so the full discover route (hold -> 409, drop -> 200) runs
  offline and proves no `.gguf` body is read and no model row is created.
- The catalog cap is metadata only (100 MiB). One row costs about 1 KiB, so a
  normal discovery never trips it. Weight size is a per-candidate verdict
  (`estimated_weight_bytes`, `fits_current_hardware`), not a batch reject. An oversized candidate is still recorded, with
  `catalog_large_candidate_warning`, and the run reports `partial`.
- Discovery pages through the Hub with a stored cursor. A truncated run
  leaves the cursor, and the next run continues from it. The run record keeps
  the cursor, seen/written/skipped counts and a typed truncation reason
  (`max_candidates`, `max_pages`, `deadline`). The real client backs off on
  HTTP 429 and has a 5 minute run deadline.
- The catalog UI reads `error.code`, not the message. Known codes map to
  labels; an unknown code shows the message with a warning badge and the raw
  code.
- Tests share one temp helper under `target/test-tmp`; no test uses the
  system temp directory.
- Header-derived capabilities and tokenizer identity are wired from metadata
  when present. A missing tokenizer hash stays `None` with `Unknown`; it is
  never guessed. `measured` stays empty in Phase 1.
- The Models sheet shows the catalog, including tokenizer status and capability
  sources. There is no auto-download, auto-import, probe or profile change.

## Desktop app

- The chat bar shows the loaded model: name, quantization and a state dot.
  Click it to open the Models sheet.
- Models sheet: search by name, quant or path; size in MB/GB; architecture,
  parameters, context, layers, experts, heads, license, SHA-256 and path; text,
  MoE, long-context and low-bit badges; and a fit line from the engine's own
  recommendation for the chosen profile (fits in VRAM, part GPU with N layers,
  CPU only when the backend has no GPU offload, or does not fit RAM). Load
  starts from the sheet.
- The sheet shows this PC's free VRAM, RAM and disk, the scheduler's claimed
  VRAM and RAM, and the accelerator.
- Model downloads: paste a direct `.gguf` URL. The file streams into
  `data/models` with progress, then is imported. `GET` and `POST`
  `/v1/newton/models/downloads` list and start downloads. Only `http` and
  `https` links are accepted; the file name cannot leave the folder and must
  end in `.gguf`.
- Focused tests cover the terminal guard: the app cookie, a foreign Origin, a
  cross-site fetch, a foreign Host, and the `Set-Cookie` on `/`.
- The terminal route is now Newton-page only. `GET /` sets a random,
  HttpOnly, SameSite=Strict `newton_terminal` cookie for the engine process.
  `POST /v1/newton/terminal/run` needs that cookie, an `Origin` equal to the
  engine's own origin, `Sec-Fetch-Site` not `cross-site` or `same-site`, and a
  loopback `Host`. A page from another site cannot read the cookie or pass the
  checks, and curl or an SDK gets `403 terminal_locked`. If the engine restarts,
  the page fetches `/` once to renew the cookie and retries.
- Temperature and Max tokens are back in the composer (0–2 and 1–32768; the
  defaults are 0.7 and 8,192). The chat sends the values you set.
- The chat header shows the loaded model's quantization and warns when it is a
  2-bit file, where text quality is poor.
- Assistant text that arrives as Windows-1252 mojibake ("â€™") is repaired for
  display; normal text is left unchanged.
- Chat is a ChatGPT-style workspace: a scrolling thread, user and assistant
  messages, streaming text, Markdown headings, lists and code blocks, and a
  composer that grows with the text.
- Enter sends; Shift+Enter adds a line. Stop cancels the run on the server.
- Attachments: Files, Folder (whole tree) and Image buttons plus drag and drop.
  Text files are added to the prompt (48 KiB per file, 96 KiB total). Images
  preview in the app and are named in the prompt; the engine chat message is
  text-only.
- Terminal pane: runs a command on this computer with
  `POST /v1/newton/terminal/run`, shows stdout, stderr, the exit code and the
  duration. Default timeout 30 s, output capped at 64 KiB. Arrow Up and Down
  walk the command history. Commands never run on their own: a shell block in a
  reply loads into the input, and only you press Run.
- Preview pane: renders HTML from the reply or a `.html` attachment in a
  sandboxed frame, shows text files, and shows images.
- The terminal and preview panes open when a reply contains a shell block or an
  HTML block, or from the Terminal, Preview and Files buttons.
- Connect tab: base URL, model name, "no API key" note, and copyable curl,
  Python (openai) and environment-variable snippets for other apps.
- `app/` adds a Tauri window. It starts `newtond.exe` when the API is down and
  loads the shell that `newtond` serves.
- `build-desktop.cmd` builds `newtond` and the window and updates the Desktop and
  Start Menu shortcuts.
- The shell now covers every engine route: import and load with profiles, strict
  verify, placement preview, recommendation, variants, reregister, unload,
  scheduler ledger, resource delta, profiles, virtual models, resolve, MoE
  routes, runs, benchmarks, plan outcomes, MoE plans and restore events.

## 2C terminal vocabulary

- One status and outcome vocabulary for plan rows: `ok`, `failed`, `cancelled`,
  `rejected`.
- A normal chat finish now stores status `ok` and outcome `ok`. Clients that saw
  status or outcome `completed` for chat now see `ok`.
- A load or restore that reaches its active state now stores `ok` / `ok`, not
  `completed` / `loaded`.
- An admission reject stores status `rejected` and outcome `rejected`. The typed
  reason stays in `error_kind`.
- `completed` is not written. It is a deprecated input alias only, not an
  emitted value. Old JSON with `completed` reads as `ok`.
- Cancelled rows carry a typed reason: `user`, `client_disconnect`, `shutdown`
  or `unknown`. Client disconnect no longer looks like a user cancel.
- Schema versions 12, 13 and 14 migrate old rows in transactions and record
  each version in `schema_migrations`. A second open changes zero rows.
- Version 13 clears the legacy `error_kind = cancelled`, fills unknown cancel
  reasons, and removes admission-only reasons from other stages.
- Version 14 clears a legacy `cancel_reason` on an off row. An off row is a
  failure and has no cancel reason.
- A shutdown without off stores `cancelled` / `cancelled` with
  `cancel_reason = shutdown`, `error_kind = null`, stage `generate` and finish
  reason `cancel`. Before commit, off outranks user, user outranks shutdown,
  and shutdown outranks client disconnect.
- `ADMISSION_ONLY_ERROR_KINDS` is the one source of truth for the invariant and
  the write guard. A test enumerates every kind and checks it is rejected
  outside admission and accepted inside admission.
- A canonical-vocabulary invariant runs after every migration and fails the open
  if a split row remains.
