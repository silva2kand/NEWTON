# RFC 0001 — InferenceBackend contract and capability model

- Status: Draft, implemented in `newton-core`
- Date: 2026-12-08
- Owners: Newton Core

## 1. Summary

Newton Core owns orchestration, hardware awareness, model management, memory,
agents and the local API. Inference engines are replaceable backends. A backend
does one job: it loads a model file and produces tokens.

The first backends are adapters, not a new inference engine:

1. llama.cpp, through a process-isolated sidecar.
2. PolyStrata, through its own adapter.
3. Candle, for Rust-native experiments.
4. A native CUDA/C++ engine only for bottlenecks that the adapters cannot fix.

## 2. Goals

- One async, cancellable contract for every inference engine.
- Capability negotiation, so Newton never assumes a feature that is absent.
- Process isolation first; in-process FFI only when a measurement justifies it.
- The same contract works for local engines, remote engines and test doubles.
- The API and desktop app do not depend on a specific backend.

## 3. Non-goals

- Writing matrix multiplication kernels in Phase 1.
- Runtime quantization. A Q6 file does not become Q4 at load time; that is an
  offline model-preparation step.
- Removing refusals at runtime. Abliteration modifies weights offline.
- Moving arbitrary layers between VRAM, RAM and SSD. The backend does that; Newton
  only passes a supported configuration.
- Guaranteeing a configuration. The estimator returns a recommendation.

## 4. Contract

The implemented trait is in `crates/newton-core/src/backend.rs`:

```rust
#[async_trait]
pub trait InferenceBackend: Send + Sync {
    fn name(&self) -> &str;
    fn capabilities(&self) -> BackendCapabilities;
    fn metrics(&self) -> BackendMetrics;

    async fn detect_hardware(&self) -> Result<HardwareInfo>;
    async fn load_model(&self, config: ModelLoadConfig) -> Result<ModelHandle>;
    async fn generate(
        &self,
        handle: &ModelHandle,
        request: GenerationRequest,
        cancel: CancellationToken,
    ) -> Result<GenerationStream>;
    async fn unload_model(&self, handle: ModelHandle) -> Result<()>;
}
```

`generate` returns after the request is accepted. Tokens arrive through
`GenerationStream::recv()`. The events are `Started`, `Token`, `Finished` and
`Error`.

### 4.1 Request ownership

- `messages` carries roles and text. The backend applies the model's chat
  template in Phase 1. This keeps tokenizer details inside the engine that
  already owns them. A later RFC may move templates into Newton.
- `max_tokens`, `temperature`, `top_p`, `stop` and `seed` are requests, not
  guarantees. A backend may clamp values that its engine cannot honor and must
  report the effective values in metrics or logs.
- `ModelLoadConfig.extra` is a typed escape hatch for backend flags. It does not
  bypass capabilities: a backend must reject a flag it does not support.

## 5. Capability model

`BackendCapabilities` is serialized with the handshake, so the UI can explain why
a backend was or was not selected.

| Field | Meaning |
|---|---|
| `formats` | GGUF, SafeTensors, later others |
| `accelerators` | CPU, CUDA, ROCm, Vulkan, Metal |
| `gpu_layer_offload` | The backend can put some or all layers on the GPU |
| `kv_cache_placement` | VRAM, RAM and/or disk |
| `moe_expert_cache` | Expert weights can be cached across tokens |
| `speculative_decoding` | Draft-model or lookahead decoding exists |
| `vision` | Image input is supported |
| `audio` | Audio input is supported |
| `embeddings` | The backend can return embeddings |
| `streaming_cancellation` | A running generation can be stopped |
| `mmap` | Model files can be memory-mapped |
| `ssd_streaming` | Weights can be streamed from disk |
| `max_context_length` | Largest context the backend handles safely |

Selection is explicit. `BackendRegistry::select(format, accelerator)` filters by
format and accelerator, then scores the remaining backends. Mock backends lose
to real backends. If no backend supports the request, Newton returns a
`backend_unavailable` error instead of guessing.

## 6. Lifecycle

```
spawn (optional)
  -> handshake: protocol version + capabilities
  -> ready
  -> load_model(config) -> handle
  -> generate(handle, request, cancel) -> stream
  -> unload_model(handle)
  -> shutdown / process exit
```

- A backend can serve more than one load in the future, but Phase 1 unloads the
  previous model before loading a new one.
- `ModelHandle` is opaque. Newton stores it but must not parse it.
- A sidecar crash closes the stream. Pending calls fail with `backend_exited`.
- Dropping a `GenerationStream` cancels its `CancellationToken`.

## 7. Cancellation and backpressure

- Each generation gets its own `CancellationToken`.
- A backend must stop at the next safe point: after the current token, not in the
  middle of a tensor operation.
- The sidecar client sends a fire-and-forget `cancel` request when the token is
  cancelled. The stream still receives one final `Finished` event with reason
  `cancelled`.
- Event channels hold 64 items. A slow consumer slows the reader, not the
  engine. The API must consume promptly or drop the stream.

## 8. Errors

All failures use one structured type:

```json
{ "code": "timeout", "message": "sidecar did not answer 'load' in 600 s", "retryable": true }
```

| Code | Meaning | HTTP mapping |
|---|---|---|
| `bad_request` | Invalid arguments | 400 |
| `not_found` | Unknown handle or model | 404 |
| `cancelled` | Caller cancelled | 400 |
| `timeout` | No answer in time | 504 |
| `backend_exited` | Process or channel died | 503 |
| `backend_unavailable` | No capability match | 503 |
| `spawn_failed` | Sidecar did not start | 503 |
| `protocol_error` | Malformed wire message | 502 |
| `protocol_mismatch` | Unsupported protocol version | 502 |
| `load_failed`, `generation_failed` | Engine rejected the work | 502 |

Errors are data, not strings. The UI can show the message and decide whether a
retry makes sense.

## 9. Transport

Phase 1 uses a child process. Newton Core writes newline-delimited JSON to the
sidecar's stdin and reads responses and events from its stdout. Stderr is
diagnostic only.

Reasons:

- A crash or memory leak is contained.
- CUDA and ROCm libraries do not get loaded into the UI process.
- The adapter can be replaced without rebuilding Newton Core.
- Debugging is ordinary process debugging.

Concurrency is allowed. Each request has a numeric id. Generation events carry
the generation's string request id. The sidecar may answer other requests while a
generation streams.

The full wire format is in `protocol/PROTOCOL.md`.

## 10. Ownership

| Concern | Newton Core | Backend |
|---|---|---|
| Backend selection | yes | no |
| Hardware profile | yes | reports a view |
| Model files and metadata | yes | reads the file |
| Memory estimate | yes | may reject |
| Layer offload | passes config | implements it |
| KV cache | passes context/type | implements it |
| Tokenizer and chat template | Phase 1: backend | yes |
| Token streaming | consumes | produces |
| Cancellation | requests | stops the work |
| Crash handling | restarts or reports | contained |
| Auth and local API | yes | no |
| Model download, quantize, abliterate | offline pipeline | no |

## 11. Backend roadmap

1. **llama.cpp sidecar.** The fastest route to GGUF, CUDA, CPU and mmap. The
   transport and mock sidecar exist; the llama.cpp adapter must translate the
   protocol to llama.cpp and publish its real capabilities.
2. **PolyStrata adapter.** Second engine, same contract. Do not fork Newton Core
   for it.
3. **Candle.** Rust-native experiments. Keep it behind the same trait.
4. **Native engine.** Only after benchmarks show a gap that adapters cannot
   close. A native engine is an optimization track, not a Phase 1 deliverable.

## 12. Open questions

- Should Newton own chat templates and tokenization before the second backend?
- How are prompt tokens reported when the sidecar applies the template?
- Should metrics be pushed periodically instead of polled?
- How does a backend report per-GPU memory when it uses several GPUs?
- Do we need a capability for tool calling, or is that API-level only?

## 13. Acceptance criteria

- [x] An async, cancellable trait exists in `newton-core`.
- [x] Capabilities cross the process boundary in the handshake.
- [x] The registry rejects unsupported format/accelerator combinations.
- [x] A reference sidecar implements the protocol and streams tokens.
- [x] Dropping or cancelling a stream stops a generation.
- [ ] A real llama.cpp sidecar passes the same integration test.
- [ ] A capability change is covered by a compatibility test.
