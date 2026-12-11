# RFC 0007 — Model Registry and Verified Artifacts

- Status: **identity and verification contracts frozen; hash, fast path, re-register and profile-to-variant selection implemented; numeric profile IDs remain**
- Date: 2026-12-08
- Depends on: RFC 0003 (capabilities), RFC 0005 (profiles)

## 1. Decision

The registry is the only component that answers **what model is this?**.
Profiles, the scheduler and backends use a registry identity. They do not
identify a model by a file name.

The identity contract is frozen in `newton-core::registry`:

```rust
pub struct ModelId(pub String);
pub struct ArtifactId(pub String);
pub struct VariantId(pub String);

pub struct RegisteredModel {
    pub id: ModelId,
    pub display_name: String,
    pub architecture: String,
    pub parameter_count: Option<u64>,
    pub license: Option<String>,
    pub backend_compatibility: Vec<String>,
}

pub struct ModelArtifact {
    pub id: ArtifactId,
    pub sha256: String,
    pub path: String,
    pub size_bytes: u64,
    pub format: ModelFormat,
    pub verified_at: Option<u64>,
    pub provenance: ModelProvenance,
}

pub struct ModelProvenance {
    pub source: String,
    pub download_url: Option<String>,
    pub imported_at: u64,
    pub original_filename: String,
}

pub struct RegisteredVariant {
    pub id: VariantId,
    pub model_id: ModelId,
    pub artifact_id: ArtifactId,
    pub variant: ModelVariant,
}
```

Database row numbers never appear in these contracts.

| Identity | Represents | Changes when |
|---|---|---|
| `ModelId` | Logical model | A different model is registered |
| `ArtifactId` | Exact verified bytes | The bytes change |
| `VariantId` | Named model configuration | The variant definition changes |

`ArtifactId::from_sha256` makes the artifact ID content-addressed, for example
`sha256:abc123`. A logical model has no path or hash. A variant links one model
to one artifact. Profiles carry `variant_id`; a load request that names a
profile resolves that variant to its artifact. The numeric `model_id` remains
in profiles and virtual models for compatibility, so the migration is staged.

## 2. Verification flow

```
IMPORT
  -> calculate SHA-256 in Newton
  -> reject a path whose registered hash differs
  -> reuse an existing artifact with the same hash
  -> store the expected hash
LOAD
  -> apply the verification policy
  -> FAST: size, modification time, file identity
  -> FULL: recalculate SHA-256
  -> reject on mismatch
  -> backend loads the verified path
  -> backend confirms the artifact ID it loaded
```

### Verification levels

| Level | Checks | Meaning |
|---|---|---|
| Fast | Size, modification time, file identity | Detects ordinary changes. Not cryptographic proof. |
| Full | SHA-256 against the registered digest | Establishes the exact bytes. |

A process can rewrite a file and restore its metadata, so the fast path is an
optimisation, not an integrity guarantee. `VerificationPolicy` defaults to
`Full`. The load path uses a cached `(path, size, mtime, sha256)` record. Set
`strict_verify` to force a full hash. The cache cannot detect a rewrite that
restores both size and modification time.

Newton does not trust a hash reported by a backend. The backend can confirm
which registered artifact it loaded, but the local check is the authority.

> Newton never executes an artifact whose identity it cannot establish to the
> required verification level.

## 3. Target database structure

| Table | Responsibility |
|---|---|
| `logical_models` | Logical model identity |
| `artifacts` | Physical files, SHA-256, size, mtime, format |
| `variants` | Artifact-to-variant relationship |
| `artifact_verification` | Last verified size, mtime and hash |
| `plan_outcomes` | MoE plan signature and measured outcome |
| `model_provenance` | Source, URL, import and conversion history (planned) |
| `model_licenses` | Licence text and identifiers (planned) |
| `backend_compatibility` | Verified backend/runtime pairs (planned) |
| `profile_bindings` | Profile to registered artifact binding (planned) |

The target artifact layout is content-addressed:

```
models/
  registry.db
  artifacts/ab/abc123....gguf
  manifests/bonsai27b.json
```

Replacing a file changes its hash and therefore creates a different artifact.
A profile cannot silently point at different weights.

## 4. Current implementation (Phase 1 subset)

- The `models` table stores `sha256` next to the existing metadata.
- `import_gguf` calculates SHA-256 with `sha2` and stores it.
- A second file with identical bytes is deduplicated to the first record.
- A known path with different bytes is rejected at import.
- `ModelStore::verify_artifact_cached` uses a stored size, modification time and
  hash. `strict_verify` forces a full hash. A mismatch is a typed error with the
  expected hash, actual hash and path.
- `POST /v1/newton/load` verifies before it unloads the current model or admits
  a reservation. A mismatch returns `409 artifact_mismatch`.
- `POST /v1/newton/models/:id/reregister` replaces bytes, keeps the old artifact
  row for provenance, and returns `409 artifact_in_use` for a loaded model or a
  native profile. A profile bound to an abliterated or custom variant does not
  block the change.
- `logical_models`, `artifacts`, `variants` and `artifact_verification` tables
  exist and are backfilled from `models`.
- `POST /v1/newton/models/:id/variants` registers an abliterated or custom
  artifact. It is hashed, stored as its own artifact row, and linked as a
  variant. `GET /v1/newton/variants/:id` returns the variant and artifact.
- Profiles carry `variant_id`. Native profiles get the native variant
  automatically. A non-native profile must name a registered variant of the
  same logical model, or the upsert is rejected. `POST /v1/newton/load` with
  `profile_id` verifies and loads the bytes of that variant, not the native row.
- Re-register updates only the native variant. Profiles bound to abliterated or
  custom variants keep their artifact and do not block the change.
- `plan_outcomes` has a recording API. A finished run stores the plan signature,
  outcome, time to first token and throughput. Peak memory stays null unless a
  backend reports it.
- `ModelId`, `ArtifactId`, `VariantId`, `RegisteredModel`, `ModelArtifact`,
  `RegisteredVariant` and `ModelProvenance` are frozen in `newton-core`.
- `VerificationLevel`, `ArtifactFingerprint` and `VerificationPolicy` are
  frozen.

Not implemented yet:

- String registry IDs in profiles and virtual models. Profiles still keep the
  numeric row ID next to `variant_id`.
- Persisted provenance (`source`, URL, original file name).
- Backend compatibility records.
- Content-addressed storage and shard manifests.
- Downloads, updates and signatures.

## 5. Acceptance criteria

| Criterion | State |
|---|---|
| Import a GGUF model | Done |
| Calculate SHA-256 independently | Done |
| Register metadata and provenance | Partial: metadata and hash are stored; provenance contract only |
| Detect duplicate artifacts | Done by SHA-256 |
| Register multiple variants of one logical model | Done (abliterated and custom) |
| Bind profiles to registered artifacts | Done through `variant_id`; numeric `model_id` remains |
| Fast validation and configurable full verification | Done (size + mtime cache; strict flag) |
| Re-register changed bytes | Done; old artifact preserved |
| Detect files modified after registration | Done |
| Reject mismatched artifacts at load | Done and live-checked on the mock backend |
| Track backend compatibility | Contract only |
| Preserve identity across restarts | Done for ID, path and hash |
| Record plan outcomes | Done (signature, outcome, TTFT, throughput) |

## 6. Non-goals

- No hash check on every token. Verification is at import and load.
- No remote registry or trust-on-first-use service.
- No automatic file replacement. A changed file is a new artifact.
- No claim that the file matches a licence or variant without evidence.
