# RFC 0002 — Phase 1 workspace and sidecar protocol

- Status: Implemented skeleton; partly extended by RFC 0003–0006 (scheduler,
  profiles, telemetry). Desktop UI and real llama.cpp adapter still pending.
- Date: 2026-12-08
- Owners: Newton Core

## 1. Summary

Phase 1 proves one path end to end:

> install → import a GGUF → see hardware → get a recommended configuration →
> chat locally with streaming → see tokens/sec and VRAM usage.

The repository is a Rust workspace with a separate sidecar process for inference.
The desktop shell is not part of this skeleton yet. The HTTP API is included so
the shell, scripts and OpenAI clients can use the same path.

## 2. Workspace layout

```
newton/
  Cargo.toml                 # workspace
  build.cmd                  # Windows: load MSVC env, then cargo
  docs/
    rfc-0001-inference-backend.md
    rfc-0002-phase1-skeleton.md
  protocol/
    PROTOCOL.md              # sidecar wire format
  crates/
    newton-core/             # trait, capabilities, hardware types, wire types
    newton-hardware/         # CPU, RAM, disk, NVIDIA detection
    newton-models/           # GGUF metadata, SQLite registry, estimator
    newton-backends/         # registry, mock backend, sidecar client
    newton-api/              # axum server, OpenAI and control routes
    newton-cli/              # newtond binary
    newton-mock-sidecar/     # reference sidecar + integration test
```

## 3. Crate responsibilities

| Crate | Owns | Must not own |
|---|---|---|
| `newton-core` | Contract, capability model, errors, hardware and wire types | Engine code, HTTP |
| `newton-hardware` | Local probes and a `HardwareInfo` snapshot | Model loading |
| `newton-models` | GGUF header parsing, SQLite registry, memory estimate | Inference |
| `newton-backends` | Backend selection, process isolation, transports | API decisions |
| `newton-api` | HTTP surface, SSE, request mapping | Engine flags |
| `newton-cli` | Process startup, backend wiring, logging | Inference logic |
| `newton-mock-sidecar` | Protocol reference and tests | Production inference |

Dependency direction is one way:

```
core <- hardware
core <- models
core <- backends
core + hardware + models + backends <- api
api + all <- cli
core <- mock-sidecar
```

`newton-core` has no dependency on any backend or HTTP framework. This is the
property that keeps the architecture backend-agnostic.

## 4. Sidecar protocol

The complete format is in `protocol/PROTOCOL.md`. The design points are:

- UTF-8 JSON, one object per line, over stdin/stdout.
- stderr is for logs. stdout must contain protocol frames only.
- Requests have a numeric `id`; responses repeat it.
- Generation events have no `id`; they carry `request_id`.
- The first request is `hello`; it returns the protocol version and capabilities.
- A version mismatch is a hard failure. Newton does not guess.
- `load` and `unload` are explicit. A model is never assumed to stay loaded.
- `cancel` is a fire-and-forget request. It must not block the stream.
- A sidecar exits on `shutdown` or when stdin closes.

Process isolation was chosen over FFI for Phase 1 because it contains crashes,
keeps GPU runtimes out of the UI process, and makes adapter development
independent of Newton Core releases.

## 5. HTTP API

All routes bind to `127.0.0.1` only. There is no authentication in Phase 1.

| Method | Path | Purpose |
|---|---|---|
| GET | `/health` | Liveness and protocol version |
| GET | `/v1/models` | OpenAI model list |
| POST | `/v1/chat/completions` | OpenAI chat, stream or JSON |
| GET | `/v1/newton/hardware` | CPU, RAM, GPU, disk snapshot |
| GET | `/v1/newton/backends` | Capabilities, metrics, loaded model |
| GET | `/v1/newton/models` | Registered local models |
| POST | `/v1/newton/models` | Import `{ "path": "..." }` |
| GET | `/v1/newton/models/:id/recommendation?profile=` | Estimate a config |
| POST | `/v1/newton/load` | `{ "model_id": 1, "profile": "balanced" }` |
| POST | `/v1/newton/unload` | Unload the current model |
| GET | `/v1/newton/benchmarks` | Stored benchmark rows |

The chat route always uses the currently loaded model. `model` in the OpenAI
request is accepted for compatibility and ignored in Phase 1.

## 6. Data model

SQLite is the persistent store. Tables:

- `models`: path (unique), name, format, architecture, parameter count,
  quantization, context length, block count, embedding length, head counts, key
  and value dimensions, file size, license, import time.
- `settings`: key/value pairs for the desktop app. No secret belongs here; API
  keys stay in the OS credential store or the environment.
- `benchmarks`: model id, time, tokens/sec, prompt and completion tokens, peak
  VRAM, configuration JSON.

GGUF import reads only the header and metadata. Tensor data is skipped, so a
multi-gigabyte model can be inspected quickly. The reader rejects implausible
lengths and nests to avoid unbounded allocation.

## 7. Auto-configuration

The estimator is in `newton-models/src/recommend.rs`.

```
required ≈ model_file_size
         + KV_cache
         + backend_overhead
         + safety_margin

KV_cache ≈ layers × kv_heads × (key_dim + value_dim) × context × bytes_per_element
```

Defaults for Phase 1: f16 KV cache, 2 bytes per element, backend overhead is 5%
of the file or 256 MiB, safety margin 512 MiB. VRAM budget is 90% of free VRAM
when the driver reports it.

| Profile | Context target | GPU behavior |
|---|---|---|
| Performance | up to 32k | all layers if they fit, else as many as fit |
| Balanced | up to 8k | partial offload if useful, 1 GiB reserve |
| Capacity | up to 4k | all RAM unless the full model fits with 2 GiB reserve |

Every result includes `fits_vram`, `fits_ram` and human-readable reasons. The API
returns it as a recommendation, not a guarantee. Manual override is mandatory in
the desktop UI.

## 8. Phase 1 exit criteria

| Criterion | Status |
|---|---|
| Workspace with core, backends, hardware, models, API | Done |
| Tauri 2 + React desktop shell | Not started |
| llama.cpp adapter | Transport done; adapter binary not included |
| Hardware detection dashboard | API done; UI not started |
| GGUF import and model list | Done |
| Local chat with streaming | Done through the mock and any sidecar |
| Basic auto-config | Done |
| SQLite settings and benchmark history | Schema and endpoints done; benchmark writer pending |
| OpenAI-compatible local API | Done |

End-to-end chat is verified with the reference sidecar. It does not prove
llama.cpp integration. That needs the real adapter and a real GGUF model.

## 9. Build and run

On Windows, use the helper. It loads the Visual Studio environment so Rust finds
the MSVC linker before Git's `link.exe`:

```bat
cd newton
build.cmd test
build.cmd run -p newton-cli -- --mock
```

Then:

```bash
curl http://127.0.0.1:8422/health
curl http://127.0.0.1:8422/v1/newton/hardware
curl -X POST http://127.0.0.1:8422/v1/newton/models \
  -H "content-type: application/json" \
  -d '{"path":"C:/models/model.Q4_K_M.gguf"}'
curl -X POST http://127.0.0.1:8422/v1/newton/load \
  -H "content-type: application/json" \
  -d '{"model_id":1,"profile":"balanced"}'
curl -X POST http://127.0.0.1:8422/v1/chat/completions \
  -H "content-type: application/json" \
  -d '{"model":"local","stream":true,"messages":[{"role":"user","content":"hello"}]}'
```

To use the reference sidecar instead of the in-process mock:

```bat
build.cmd build -p newton-mock-sidecar
build.cmd run -p newton-cli -- --sidecar target\debug\newton-mock-sidecar.exe --model <real.gguf>
```

The mock sidecar echoes the input. It exists to test the protocol, not to
generate useful text.

## 10. Not built in this skeleton

- The Tauri 2 + React shell.
- A llama.cpp sidecar executable. The client side of the protocol is done.
- PolyStrata, Candle and native backends.
- Memory (vector index), agents and tool sandboxing.
- Model download, offline quantization and abliteration pipelines.
- Auth, TLS, remote access and multi-user support.
- Benchmark execution. The table and read endpoint exist; no load benchmark runs
  after startup yet.

## 11. Risks

- **Backend flags leak.** Capability negotiation and `extra` validation must stay
  ahead of adapter growth.
- **Wrong auto-tuning.** A bad recommendation can crash a load or thrash RAM.
  Keep the reasons, allow overrides, and record real benchmark results.
- **Long sidecar startup.** CUDA initialization can exceed a 30 s handshake.
  Make the handshake timeout configurable before shipping llama.cpp.
- **Windows toolchain.** Git's `link.exe` can shadow MSVC. `build.cmd` and the
  dev-profile `debug = 0` workaround exist for the current machine; the workaround
  must be revisited when MSVC fixes D8050.
- **License tracking.** Abliterated and quantized redistributions need the model
  license stored and shown. The column exists; the UI and validation do not.
- **Scope creep.** A native engine can consume the project. Keep it a later
  optimization track.

## 12. Next steps

1. Implement the llama.cpp sidecar executable and run the integration test
   against a small real GGUF.
2. Add the Tauri 2 shell with three screens: hardware, models, chat.
3. Record a benchmark after load and show tokens/sec and peak VRAM.
4. Add manual override controls for GPU layers, context and threads.
5. Decide tokenizer/template ownership before the PolyStrata adapter.
