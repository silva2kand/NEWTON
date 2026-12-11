# RFC 0005 — Model virtualisation, profiles and the resolver

- Status: Implemented contract and registry; routing to a non-loaded model is
  not automatic yet
- Date: 2026-12-08
- Owners: Newton Core, Intelligence layer

## 1. Summary

A user talks to one identity, for example **Hermes Prime**. Newton routes a
capability to a concrete model and a behaviour profile. The user does not need
to know which model is running.

Four layers stay distinct:

| Layer | Responsibility |
|---|---|
| Model | The weights file and its metadata |
| Variant | Original, abliterated or custom weights |
| Profile | Behaviour, prompt, generation defaults and permissions |
| Runtime | Backend and placement chosen by the scheduler |

## 2. Profiles, not refusal switches

Newton does **not** expose a global "refusal off" switch. A refusal is a
property of weights, template, runtime steering or model variant. A fake toggle
would lie.

Instead, a profile carries behaviour:

```rust
pub struct ModelProfile {
    pub id: String,
    pub name: String,
    pub model_id: i64,
    pub variant_id: Option<String>,
    pub variant: ModelVariant,
    pub system_prompt: String,
    pub generation: GenerationSettings,
    pub runtime: RuntimeSettings,
    pub metadata: BTreeMap<String, Value>,
    pub tool_permissions: Vec<String>,
}
```

- `variant` labels the weights family. It is descriptive: Newton does not
  inspect the file to prove the label. `variant_id` names the registry variant
  and therefore the exact artifact. A native profile gets the native variant
  automatically. A non-native profile must name a registered variant; the load
  then verifies and loads that artifact. Switching variants is a different
  load, not an instant toggle.
- `system_prompt` and `generation` are applied to a chat request when the user
  selects the profile.
- `metadata` is opaque. It can describe a behaviour setting, but Newton does not
  treat it as an engine switch. A backend must declare enforcement; otherwise
  the setting is only descriptive.
- `runtime` is a hint. The Resource Scheduler has final authority. A profile
  cannot reserve memory or override admission.

Prepared variants are an offline pipeline: download, prepare, validate, register.
Runtime steering is deferred until a backend declares support for it.

## 3. Virtual models

```rust
pub struct VirtualModel {
    pub id: String,
    pub name: String,
    pub bindings: Vec<CapabilityBinding>,
}

pub struct CapabilityBinding {
    pub capability: Capability,
    pub model_id: i64,
    pub profile_id: Option<String>,
    pub priority: u32,
}
```

Capabilities are `chat.general`, `reasoning`, `coding`, `vision`, `ocr`, `asr`,
`tts` and `memory`. Lower `priority` wins. Ties keep list order.

Example:

```
VirtualModel "hermes-prime"
  chat.general -> Bonsai        (profile "original")
  reasoning    -> DeepSeek      (profile "research")
  coding       -> Qwen Coder    (profile "developer")
  vision       -> Mirage        (profile "default")
  asr          -> Whisper       (profile "transcription")
  memory       -> Newton Memory (no profile)
```

The registry is explicit. There is no scoring model that silently chooses a
different model.

## 4. Resolver

`resolve_binding(virtual_model, capability, profiles)` returns exactly one of:

- a binding with its model id and optional profile;
- `NoBinding`;
- `ProfileNotFound`;
- `ModelMismatch` when a profile belongs to another model.

The resolver is deterministic and debuggable. It never loads a model by itself.

Chat applies a resolved profile only when the profile's model is the loaded
model. If it targets a different model, the API returns `409` and says which
model is loaded. Automatic model switching is Phase 3; it needs scheduler and
queue integration.

When a profile is applied:

- its non-empty system prompt is prepended to the message list;
- `max_tokens`, `temperature`, `top_p` and `stop` are used only when the request
  omits them;
- the run record stores the profile id;
- the response still reports the real model name.

## 5. API

| Method | Path | Purpose |
|---|---|---|
| GET/POST | `/v1/newton/profiles` | List or upsert profiles |
| GET/DELETE | `/v1/newton/profiles/:id` | Read or delete a profile |
| GET/POST | `/v1/newton/virtual-models` | List or upsert virtual models |
| GET/DELETE | `/v1/newton/virtual-models/:id` | Read or delete |
| POST | `/v1/newton/resolve` | Resolve a capability |

Chat accepts `profile_id`, or `virtual_model_id` plus `capability`.

## 6. Open questions

- Profile inheritance (`original` -> `developer` overrides).
- Fallback chains when the first binding is not loaded.
- Per-capability model loading and eviction policy.
- How tool permissions are enforced by the tool sandbox.
- Which backend capability proves that a metadata behaviour setting is applied.

## 7. Acceptance criteria

- [x] Profiles are separate from variants and backends.
- [x] Profiles and virtual models persist in SQLite.
- [x] Resolution is deterministic and tested.
- [x] Chat applies a profile prompt and generation defaults.
- [x] A profile for another model is rejected, not silently swapped.
- [ ] Automatic multi-model loading and fallback.
- [ ] Tool permission enforcement.
