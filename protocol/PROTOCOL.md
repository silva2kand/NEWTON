# Newton sidecar protocol v1

This is the contract between Newton Core and an inference process. It is
transport-independent in design but Phase 1 binds it to a child process.

## 1. Transport

- Newton starts the sidecar as a child process.
- Requests go to the child's **stdin**. Responses and events come from its
  **stdout**.
- Each message is one UTF-8 JSON object followed by `\n`.
- No message may contain a raw newline. JSON encoders escape them.
- **stdout is protocol only.** Logs, warnings and engine banners go to stderr.
- The sidecar must flush stdout after each message.
- stderr is read by Newton and logged at debug level.

The sidecar is killed when Newton exits. `shutdown` is the clean path.

## 2. Envelope

Request:

```json
{ "id": 1, "method": "load", "params": { "model_path": "C:/models/m.gguf" } }
```

Success response:

```json
{ "id": 1, "result": { "handle": "m-1" } }
```

Error response:

```json
{ "id": 1, "error": { "code": "bad_request", "message": "model_path is empty", "retryable": false } }
```

Rules:

- `id` is a positive integer, unique per Newton process for the life of the
  connection. Newton does not reuse ids.
- `params` may be `null` or an object.
- A response has exactly one of `result` or `error`.
- A sidecar may receive concurrent requests and must answer them in any order.
- The client sends `cancel` with `id: 0`. It ignores the response to it. Real
  requests never use id 0.

## 3. Handshake

The first request is always `hello`.

```json
{
  "id": 1,
  "method": "hello",
  "params": { "protocol_version": 1, "client": "newton/0.1.0" }
}
```

Result:

```json
{
  "id": 1,
  "result": {
    "name": "newton-mock-sidecar",
    "version": "0.1.0",
    "protocol_version": 1,
    "capabilities": {
      "formats": ["gguf"],
      "accelerators": ["cpu"],
      "gpu_layer_offload": false,
      "kv_cache_placement": ["ram", "disk"],
      "moe_expert_cache": false,
      "moe_expert_cache_accounting": false,
      "speculative_decoding": false,
      "vision": false,
      "audio": false,
      "embeddings": false,
      "streaming_cancellation": true,
      "mmap": true,
      "ssd_streaming": true,
      "max_context_length": 131072
    }
  }
}
```

- If `protocol_version` differs, Newton closes the process. No compatibility
  guessing.
- Capabilities are the source of truth for this process. Newton does not infer a
  feature from the engine name.
- The handshake timeout is set by the client. Phase 1 uses 15 s; the CLI allows
  30 s. CUDA initialization may need more; make it configurable before shipping.

## 4. Methods

### 4.1 `capabilities`

Returns the same object as `hello.result.capabilities`. It is optional after the
handshake but useful for diagnostics.

### 4.2 `hardware`

Returns the backend's view of the hardware it can use. This may differ from
Newton's local probe (for example, visible CUDA devices).

```json
{
  "id": 4,
  "result": {
    "cpu": { "brand": "AMD Ryzen", "logical_cores": 32, "physical_cores": 16, "arch": "x86_64" },
    "memory": { "total_bytes": 68719476736, "available_bytes": 34359738368 },
    "gpus": [
      {
        "vendor": "nvidia",
        "name": "NVIDIA GeForce RTX 4070",
        "vram_total_bytes": 12884901888,
        "vram_free_bytes": 11534336000,
        "driver": "566.36",
        "accelerators": ["cuda", "vulkan"]
      }
    ],
    "disks": [],
    "os": "windows x86_64"
  }
}
```

### 4.3 `load`

```json
{
  "id": 5,
  "method": "load",
  "params": {
    "model_path": "C:/models/model.Q4_K_M.gguf",
    "format": "gguf",
    "gpu_layers": 32,
    "context_length": 8192,
    "threads": 16,
    "kv_cache_type": "f16",
    "extra": { "flash_attn": true }
  }
}
```

Result:

```json
{ "id": 5, "result": { "handle": "m-1", "artifact_sha256": "abc123..." } }
```

- The backend must reject invalid or unsupported fields, including unsupported
  `extra` keys. Do not silently ignore them.
- `handle` is opaque to Newton and must be used in later calls.
- `artifact_sha256` is optional. Report it only when the sidecar verified the
  loaded bytes itself. When the request has `expected_sha256`, a sidecar that
  reports a different hash fails the load; Newton also compares the value with
  its registry. A sidecar that cannot hash omits the field.
- Newton sends a `newton.moe_plan` object in `extra` only when both conditions
  hold:
  1. the sidecar declares `moe_expert_cache: true`;
  2. the plan mode is `global_hot` or `global_and_local`.
  A disabled plan is local telemetry. Newton never sends a disabled plan. In
  particular, a sidecar that does not declare the capability never receives the
  key, and its local plan has `backend_unsupported` and zero ledger bytes. A
  sidecar that receives a plan must validate it and may reject it. Newton
  records the request as sent; it does not assume that the cache is active.
- `moe_expert_cache_accounting: true` means the sidecar enforces a hard
  expert-cache cap and will not exceed it. Only then does Newton reserve the
  plan budget in its memory ledger. Without it, the plan has
  `enforcement: "advisory"` and the ledger holds zero expert-cache bytes. The
  sidecar must accept an advisory plan as a cap it must not exceed.
- The field defaults to `false` when omitted. Do not set it unless the cap is
  enforced by the sidecar's allocator.
- Loading can take minutes. The Phase 1 client timeout is 600 s.
- A failed load returns an error and must not leave a partial model registered.
- Out-of-memory is a typed error with code `out_of_memory`. Include the shortfall
  in the message when it is known:

```json
{
  "id": 5,
  "error": {
    "code": "out_of_memory",
    "message": "not enough memory: need 8192 MiB, have 6144 MiB",
    "retryable": true
  }
}
```

### 4.4 `generate`

```json
{
  "id": 6,
  "method": "generate",
  "params": {
    "request_id": "gen-7",
    "handle": "m-1",
    "messages": [
      { "role": "system", "content": "You are terse." },
      { "role": "user", "content": "hello" }
    ],
    "max_tokens": 512,
    "temperature": 0.7,
    "top_p": 0.95,
    "stop": ["\n\n"],
    "seed": null
  }
}
```

Immediate acknowledgment:

```json
{ "id": 6, "result": { "accepted": true } }
```

- The ack means the request was accepted, not that it will succeed.
- `request_id` is a string unique to this generation. It appears in every event.
- The backend applies the model's chat template in protocol v1.
- Events may start before the ack is written. Newton buffers them by
  `request_id`.

### 4.5 `cancel`

```json
{ "id": 0, "method": "cancel", "params": { "request_id": "gen-7" } }
```

The sidecar must stop at the next safe point and still send a final
`generation.finished` with `finish_reason: "cancelled"` if the stream is still
open. `cancel` for an unknown or finished request is a no-op.

### 4.6 `unload`

```json
{ "id": 7, "method": "unload", "params": { "handle": "m-1" } }
```

Result: `{ "id": 7, "result": { "unloaded": true } }`.

### 4.7 `metrics`

Returns the backend's counters. Newton polls this for the dashboard.

```json
{
  "id": 8,
  "result": {
    "models_loaded": 1,
    "requests_total": 4,
    "tokens_total": 812,
    "last_tokens_per_sec": 31.4,
    "vram_used_bytes": 9126805504
  }
}
```

### 4.8 `shutdown`

```json
{ "id": 9, "method": "shutdown", "params": null }
```

The sidecar answers `{ "id": 9, "result": { "ok": true } }` and exits. Newton
kills it if it does not exit.

## 5. Events

Events are sent without consuming an `id`:

```json
{ "event": "generation.started", "request_id": "gen-7" }
```

```json
{ "event": "generation.token", "request_id": "gen-7", "token": "Hello", "index": 0 }
```

```json
{
  "event": "generation.finished",
  "request_id": "gen-7",
  "finish_reason": "stop",
  "prompt_tokens": 18,
  "completion_tokens": 42
}
```

```json
{
  "event": "generation.error",
  "request_id": "gen-7",
  "error": { "code": "generation_failed", "message": "CUDA out of memory", "retryable": true }
}
```

- `generation.started` is optional but recommended.
- `finish_reason` is `stop`, `length` or `cancelled`.
- Exactly one terminal event (`finished` or `error`) ends a stream.
- `prompt_tokens` and `completion_tokens` are optional integers; omitted values
  default to 0.
- Token text must be valid UTF-8. Split tokens at character boundaries.

## 6. Failure behavior

| Situation | Required behavior |
|---|---|
| Unknown method | Error `bad_request`, keep serving |
| Unknown handle | Error `not_found`, keep serving |
| Bad JSON | Log to stderr, do not write a protocol frame, keep serving |
| Engine crash | Process exits; Newton fails pending calls with `backend_exited` |
| stdout closes | Newton treats it as a crash |
| `hello` timeout | Newton kills the process |
| Version mismatch | Newton kills the process |
| Shutdown | Flush all frames, then exit 0 |

A sidecar must never write partial lines or non-protocol text to stdout. A
partial line is a protocol error and may desynchronize the reader.

## 7. Example session

```
C: {"id":1,"method":"hello","params":{"protocol_version":1,"client":"newton/0.1.0"}}
S: {"id":1,"result":{"name":"mock","version":"0.1.0","protocol_version":1,"capabilities":{...}}}
C: {"id":2,"method":"load","params":{"model_path":"m.gguf","format":"gguf"}}
S: {"id":2,"result":{"handle":"m-1"}}
C: {"id":3,"method":"generate","params":{"request_id":"gen-4","handle":"m-1","messages":[...],"max_tokens":8,"temperature":0.7,"top_p":0.95}}
S: {"event":"generation.started","request_id":"gen-4"}
S: {"id":3,"result":{"accepted":true}}
S: {"event":"generation.token","request_id":"gen-4","token":"Hello","index":0}
S: {"event":"generation.finished","request_id":"gen-4","finish_reason":"stop","prompt_tokens":4,"completion_tokens":1}
C: {"id":4,"method":"unload","params":{"handle":"m-1"}}
S: {"id":4,"result":{"unloaded":true}}
C: {"id":5,"method":"shutdown","params":null}
S: {"id":5,"result":{"ok":true}}
```

## 8. Version history

| Version | Changes |
|---|---|
| 1 | Initial contract: hello, capabilities, hardware, load, generate, cancel, unload, metrics, shutdown. Optional `artifact_sha256` in load results, typed `out_of_memory` errors and `moe_expert_cache_accounting` are additive; provider default false. |
