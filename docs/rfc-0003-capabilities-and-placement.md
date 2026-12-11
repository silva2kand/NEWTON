# RFC 0003 — Backend capabilities and the PlacementPlan contract

- Status: Implemented
- Date: 2026-12-08
- Owners: Newton Core, Resource Scheduler

## 1. Summary

Newton decides **where and when** work runs. The backend decides **how** it runs.
A backend can only receive a plan built from capabilities it declared. No
component may claim a capability that the backend has not declared.

This RFC also settles two naming and policy corrections:

1. The memory component is the **Memory Placement and Admission Manager**, not a
   "unified memory manager". It plans and reserves; it does not own physical
   memory.
2. SSD is valid for model storage and mmap-backed weights. It is **not** valid
   for an active KV cache. The scheduler rejects such a plan.

## 2. Capability fields

`BackendCapabilities` is negotiated at the sidecar handshake and kept in
memory. New fields are additive and default to `false`, so older sidecars stay
readable.

| Field | Meaning |
|---|---|
| `formats` | `gguf`, `safetensors` |
| `accelerators` | `cpu`, `cuda`, `rocm`, `vulkan`, `metal` |
| `gpu_layer_offload` | Some or all layers can run on a GPU |
| `cpu_offload` | Weights can remain or fall back to CPU |
| `managed_memory` | CUDA managed memory or an equivalent is available |
| `kv_cache_control` | Context size and KV cache type are configurable |
| `kv_cache_placement` | Tiers the backend can use for KV |
| `moe_expert_cache` | Expert weights can be cached across tokens |
| `speculative_decoding` | A draft model or lookahead is available |
| `vision`, `audio`, `embeddings` | Input or output modes |
| `streaming_cancellation` | A running generation can stop |
| `mmap`, `ssd_streaming` | File-backed weights are possible |
| `max_context_length` | Largest safe context |

Newton does not infer a capability from the engine name. A feature that is not
declared is treated as unsupported, even if a different backend has it.

## 3. Plan contract

```rust
pub struct PlacementPlan {
    pub backend: String,
    pub model_id: i64,
    pub profile_id: Option<String>,
    pub gpu_layers: u32,
    pub total_layers: u32,
    pub context_tokens: u32,
    pub threads: u32,
    pub mmap: bool,
    pub managed_memory: bool,
    pub speculative_decoding: bool,
    pub kv_cache_bytes: u64,
    pub kv_on_ssd_bytes: u64, // must be zero
    pub claim: ResourceClaim, // vram_bytes + ram_bytes
    pub warnings: Vec<String>,
}
```

`claim` is a reservation, not an allocation. The scheduler promises it against
a budget and the backend may still reject the load.

The backend must:

- validate every field against its capabilities;
- reject unsupported `extra` flags;
- reject a KV cache placement on SSD;
- report the actual configuration in logs or metrics;
- return a structured error if it cannot honor the plan.

Newton must not silently rewrite a failed plan into a different one. It can ask
for a new plan and show the change to the user.

## 4. Placement policy

- GPU layers are counted, not guessed per tensor.
- The weight and KV costs of a layer split at the same ratio.
- VRAM carries runtime overhead and a 512 MiB safety margin when it holds any
  layers.
- A CPU-only plan carries the overhead and safety margin in RAM.
- `mmap` does not remove the RAM claim in Phase 1. File-backed pages are still
  counted conservatively because the OS can evict them unpredictably.
- `managed_memory` is reported but not requested. The scheduler sets it to
  `false` until a backend proves it can enforce the placement.

## 5. Reserved vs. actual

The scheduler ledger is not a hardware allocator. It cannot stop another
process from taking VRAM. To keep the scheduler honest:

- Admission checks the current reservations and the startup snapshot.
- The API returns the plan and the reservation id.
- The backend's OOM error is surfaced unchanged.
- A failed load releases its reservation.
- The desktop UI must show `fits_vram = false` plans as proposals, not promises.

## 6. Acceptance criteria

- [x] Capabilities include CPU offload, managed memory and KV control.
- [x] Plans carry a VRAM/RAM claim and a zero-SSD KV rule.
- [x] The scheduler rejects a KV cache on SSD.
- [x] The registry selects only backends that declare a compatible format and
      accelerator.
- [ ] A real llama.cpp adapter reports honest capabilities.
- [ ] Multi-GPU capability reporting.
