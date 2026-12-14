//! SQLite registry and telemetry for Newton.
//!
//! The model row names a logical model. Content-addressed artifact rows hold
//! the exact bytes, and variant rows bind one artifact to a model. Plan
//! outcomes, MoE plans, runs, benchmarks and restore events are append-only
//! telemetry, except for the mutable plan-outcome row.

use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::{SystemTime, UNIX_EPOCH};

use newton_core::{
    ModelFormat, ModelProfile, ModelVariant, RefusalPolicy, TokenizerIdentity, TokenizerWarning,
    VirtualModel,
};
use rusqlite::{params, Connection, OptionalExtension, Row};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use thiserror::Error;

/// Model columns shared by every model read. Keep the order stable.
pub const COLUMNS: &str = "id, path, name, format, architecture, parameter_count, quantization, \
     context_length, block_count, embedding_length, head_count, head_count_kv, key_length, \
     value_length, size_bytes, license, imported_at, sha256, expert_count, expert_used_count, \
     moe_layer_count, expert_bytes_min, expert_bytes_max, tokenizer_model_type, \
     tokenizer_vocab_size, tokenizer_hash, special_tokens_hash, tokenizer_warnings, \
     archived, ple_params, latent_width, shared_expert, per_layer_input_width, \
     total_artifact_bytes";

#[derive(Debug, Error)]
pub enum ModelError {
    #[error("{0}")]
    Invalid(String),
    #[error("{0}")]
    NotFound(String),
    #[error("{0}")]
    RecordNotFound(String),
    #[error(
        "artifact mismatch at {path}: expected sha256 {expected}, found {actual}"
    )]
    ArtifactMismatch {
        expected: String,
        actual: String,
        path: String,
    },
    #[error("the artifact for model {model_id} is used by {profile_count} profiles")]
    ArtifactInUse { model_id: i64, profile_count: usize },
    #[error(transparent)]
    Io(#[from] std::io::Error),
    #[error(transparent)]
    Sqlite(#[from] rusqlite::Error),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct FreeMemory {
    pub ram_bytes: u64,
    pub vram_bytes: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OutcomeStage {
    Verification,
    Admission,
    BackendLoad,
    Active,
    Inference,
    Generate,
    Unload,
}

impl OutcomeStage {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Verification => "verification",
            Self::Admission => "admission",
            Self::BackendLoad => "backend_load",
            Self::Active => "active",
            Self::Inference => "inference",
            Self::Generate => "generate",
            Self::Unload => "unload",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OutcomeStatus {
    Ok,
    Failed,
    Rejected,
    Cancelled,
}

impl OutcomeStatus {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Ok => "ok",
            Self::Failed => "failed",
            Self::Rejected => "rejected",
            Self::Cancelled => "cancelled",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PeakMeasurementSource {
    None,
    BackendReported,
    ProcessScoped,
}

impl PeakMeasurementSource {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::BackendReported => "backend_reported",
            Self::ProcessScoped => "process_scoped",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PlanErrorKind {
    InvalidRequest,
    AliasMismatch,
    ArtifactMismatch,
    BackendExited,
    BackendUnavailable,
    Cancelled,
    CancelError,
    ClaimInvalidRequest,
    ClaimOutOfMemory,
    ClaimUnsupported,
    /// The engine process died without an explicit `engine/off`: a window
    /// close, a `taskkill`, a crash. The startup reconciliation writes this
    /// kind on the `running` rows the dead engine left behind.
    EngineExit,
    /// A chat request asked for a context grow while a generation held the
    /// engine. The client must retry after the reload.
    ContextGrowRequired,
    /// A chat request named another model while a generation held the engine.
    /// The client must retry after the switch.
    ModelSwitchInProgress,
    /// The prompt does not fit the largest context Newton plans for the
    /// model. Written from an exact tokenizer count or from the backend's own
    /// overflow report, never from the characters-over-three estimate.
    ContextOverflow,
    /// Weights and KV cannot be held in free VRAM even at the smallest
    /// usable context. Decided at admission from a fresh probe, before any
    /// load, so the row is a 0.6 s refusal instead of a 600 s spill.
    InsufficientVram,
    /// The model was archived on this machine: it is retired from the lists
    /// and refuses to load until someone unarchives it. Deliberate, never
    /// automatic: the fit check shows the verdict, a person clicks.
    ModelArchived,
    /// The required context does not fit memory while a smaller context
    /// would: the prompt is the driver. Admission-only, with the largest
    /// fitting context in the error details.
    ContextExceedsMemory,
    DraftArtifactMismatch,
    DraftKvMetadataMissing,
    DraftOutOfMemory,
    DraftRestoreFailed,
    EngineError,
    EngineOff,
    EngineStopped,
    EngineStopping,
    IncompleteStream,
    InterruptedByEngineOff,
    WeightHashMismatch,
    #[serde(rename = "out_of_memory")]
    Oom,
    PerceptionOutOfMemory,
    RestoreFailed,
    SpeculativeNotReady,
    SpeculativeUnsupported,
    /// The request demanded no drafting and the backend cannot honor it:
    /// admission refuses instead of drafting silently.
    SpecDisabledNotHonored,
    /// The profile declares an abliterated refusal policy and the artifact
    /// carries no abliterated measurement on record: admission refuses
    /// instead of serving native weights under an abliterated label.
    RefusalPolicyUnverified,
    /// The profile declares runtime steering and the backend does not
    /// declare `refusal_control`: admission refuses instead of a policy no
    /// code path honors.
    RefusalSteeringNotSupported,
    /// The run's draft counters are nonzero but no mechanism is declared:
    /// the counters are the mechanism's evidence and the declaration is
    /// the mechanism's name, and a row with one but not the other is
    /// incomplete -- it must not read as a clean `ok`.
    SpecSourceUndeclared,
    /// The steering strength is outside the normalized 0.0..=1.0 scale.
    /// Caught at admission, before the backend check.
    InvalidSteeringStrength,
    /// The loaded handle and the registry's backend for that format are no
    /// longer the same object. state.loaded is a cache of the registry; a
    /// divergence means a partial unload or a stale cache, and the load or
    /// unload is rejected until a restart reconciles it.
    StateRegistryDivergence,
    Timeout,
    TokenizerHashVersionMismatch,
    TokenizerHashVersionUnsupported,
    TokenizerIdentityMissing,
    TokenizerIdentityPartial,
    TokenizerIncompatible,
    UnloadFailed,
}

impl PlanErrorKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::InvalidRequest => "invalid_request",
            Self::AliasMismatch => "alias_mismatch",
            Self::ArtifactMismatch => "artifact_mismatch",
            Self::BackendExited => "backend_exited",
            Self::BackendUnavailable => "backend_unavailable",
            Self::Cancelled => "cancelled",
            Self::CancelError => "cancel_error",
            Self::ClaimInvalidRequest => "claim_invalid_request",
            Self::ClaimOutOfMemory => "claim_out_of_memory",
            Self::ClaimUnsupported => "claim_unsupported",
            Self::EngineExit => "engine_exit",
            Self::ContextGrowRequired => "context_grow_required",
            Self::ModelSwitchInProgress => "model_switch_in_progress",
            Self::ContextOverflow => "context_overflow",
            Self::InsufficientVram => "insufficient_vram",
            Self::ModelArchived => "model_archived",
            Self::ContextExceedsMemory => "context_exceeds_memory",
            Self::DraftArtifactMismatch => "draft_artifact_mismatch",
            Self::DraftKvMetadataMissing => "draft_kv_metadata_missing",
            Self::DraftOutOfMemory => "draft_out_of_memory",
            Self::DraftRestoreFailed => "draft_restore_failed",
            Self::EngineError => "engine_error",
            Self::EngineOff => "engine_off",
            Self::EngineStopped => "engine_stopped",
            Self::EngineStopping => "engine_stopping",
            Self::IncompleteStream => "incomplete_stream",
            Self::InterruptedByEngineOff => "interrupted_by_engine_off",
            Self::WeightHashMismatch => "weight_hash_mismatch",
            Self::Oom => "out_of_memory",
            Self::PerceptionOutOfMemory => "perception_out_of_memory",
            Self::RestoreFailed => "restore_failed",
            Self::SpeculativeNotReady => "speculative_not_ready",
            Self::SpeculativeUnsupported => "speculative_unsupported",
            Self::SpecDisabledNotHonored => "spec_disabled_not_honored",
            Self::RefusalPolicyUnverified => "refusal_policy_unverified",
            Self::RefusalSteeringNotSupported => "refusal_steering_not_supported",
            Self::SpecSourceUndeclared => "spec_source_undeclared",
            Self::InvalidSteeringStrength => "invalid_steering_strength",
            Self::StateRegistryDivergence => "state_registry_divergence",
            Self::Timeout => "timeout",
            Self::TokenizerHashVersionMismatch => "tokenizer_hash_version_mismatch",
            Self::TokenizerHashVersionUnsupported => "tokenizer_hash_version_unsupported",
            Self::TokenizerIdentityMissing => "tokenizer_identity_missing",
            Self::TokenizerIdentityPartial => "tokenizer_identity_partial",
            Self::TokenizerIncompatible => "tokenizer_incompatible",
            Self::UnloadFailed => "unload_failed",
        }
    }
}

/// Why a model is archived. Typed, because the archived section must be
/// filterable and a future hardware change must be able to ask "which
/// `does_not_fit_hardware` rows would fit now" " a question free text
/// cannot answer. `DoesNotFitHardware` is permanent-only: it means the
/// weights alone exceed the card's usable VRAM at a free-card probe, not
/// that VRAM was busy at the moment. A busy card is `TemporarilyUnavailable`
/// or `UserRequested`, and the distinction keeps a model archived "because
/// the card was busy" from silently disappearing forever.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ArchiveReason {
    /// The model cannot serve even the smallest usable context (4,096
    /// tokens) on an empty card: `weights + KV(4096) + headroom > card
    /// total` at a free-card probe. Permanent on this machine.
    DoesNotFitHardware {
        weights_bytes: u64,
        usable_vram_bytes: u64,
        measured_at: u64,
    },
    /// A test or internal asset (a tokenizer fixture, a bench model): it
    /// fits trivially and must not answer a production model list.
    InternalFixture,
    /// A better quant of the same model replaced it.
    Superseded { by_artifact_sha256: String },
    /// The card was busy (another engine held VRAM); the model fits when
    /// the card frees. Nothing unarchives it automatically " a person does,
    /// when the card frees.
    TemporarilyUnavailable,
    /// The operator retired it for their own reason.
    UserRequested,
    /// Anything else, with the note kept verbatim.
    Other { note: String },
}

impl ArchiveReason {
    pub fn kind(&self) -> &'static str {
        match self {
            ArchiveReason::DoesNotFitHardware { .. } => "does_not_fit_hardware",
            ArchiveReason::InternalFixture => "internal_fixture",
            ArchiveReason::Superseded { .. } => "superseded",
            ArchiveReason::TemporarilyUnavailable => "temporarily_unavailable",
            ArchiveReason::UserRequested => "user_requested",
            ArchiveReason::Other { .. } => "other",
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelRecord {
    pub id: i64,
    pub path: String,
    pub name: String,
    pub format: ModelFormat,
    pub architecture: Option<String>,
    pub parameter_count: Option<u64>,
    pub quantization: Option<String>,
    pub context_length: Option<u32>,
    pub block_count: Option<u32>,
    pub embedding_length: Option<u32>,
    pub head_count: Option<u32>,
    pub head_count_kv: Option<u32>,
    pub key_length: Option<u32>,
    pub value_length: Option<u32>,
    pub size_bytes: u64,
    pub license: Option<String>,
    pub imported_at: u64,
    pub sha256: String,
    pub expert_count: Option<u32>,
    pub expert_used_count: Option<u32>,
    pub moe_layer_count: Option<u32>,
    pub expert_bytes_min: Option<u64>,
    pub expert_bytes_max: Option<u64>,
    /// PLE parameter count, documentation only: `size_bytes` is the whole
    /// artifact file and already includes the PLE shard, so the fit sum
    /// uses `size_bytes` once and never adds this.
    #[serde(default)]
    pub ple_params: Option<u64>,
    /// Latent-attention width for latent MoE (Qwen4: 1792).
    #[serde(default)]
    pub latent_width: Option<u32>,
    /// Shared-expert size (Qwen4: 512).
    #[serde(default)]
    pub shared_expert: Option<u32>,
    /// The PLE path's per-layer input embedding width (Qwen4: 128).
    #[serde(default)]
    pub per_layer_input_width: Option<u32>,
    /// The artifact's whole size across verified shards (24.4 GB for the
    /// two-shard Qwen4 IQ2_XS pack; `size_bytes` stays the imported
    /// file's own size). The identity the panel shows as Size; `None` on
    /// rows written before the field, where the fit input falls back to
    /// `size_bytes`.
    #[serde(default)]
    pub total_artifact_bytes: Option<u64>,
    pub tokenizer: Option<TokenizerIdentity>,
    pub tokenizer_warnings: Vec<TokenizerWarning>,
    /// Archived on this machine: out of the lists, refused at load with
    /// `model_archived`, the file untouched. Set by a person, never
    /// automatically.
    pub archived: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ArtifactRecord {
    pub id: String,
    pub logical_model_id: Option<String>,
    pub path: String,
    pub sha256: String,
    pub size_bytes: u64,
    pub mtime_ns: Option<i64>,
    pub format: ModelFormat,
    pub quant: Option<String>,
    pub imported_at: u64,
    pub expert_count: Option<u32>,
    pub expert_used_count: Option<u32>,
    pub moe_layer_count: Option<u32>,
    pub expert_bytes_min: Option<u64>,
    pub expert_bytes_max: Option<u64>,
    pub tokenizer: Option<TokenizerIdentity>,
    pub tokenizer_warnings: Vec<TokenizerWarning>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VariantRecord {
    pub id: String,
    pub artifact_id: String,
    pub kind: String,
    pub refusal_policy: Option<String>,
    pub verified_at: Option<i64>,
    pub artifact: Option<ArtifactRecord>,
}

/// Which weights a refusal measurement describes. `Native` and `Softened`
/// rows are facts about unmodified weights; a `Producer` tag names the
/// abliterated family -- "heretic", "unbound", "atomicchat_v6", or any
/// future producer. Only a `Producer` row can evidence an `Abliterated`
/// policy.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AbliteratedVariant {
    Native,
    Softened,
    Producer(String),
}

impl AbliteratedVariant {
    /// The plain tag, for error text and row rendering.
    pub fn tag(&self) -> String {
        match self {
            Self::Native => "native".to_string(),
            Self::Softened => "softened".to_string(),
            Self::Producer(tag) => tag.clone(),
        }
    }

    /// The free tag an API caller sends, typed on the way in.
    pub fn from_tag(tag: &str) -> Self {
        match tag {
            "native" => Self::Native,
            "softened" => Self::Softened,
            other => Self::Producer(other.to_string()),
        }
    }

    fn from_column(value: &str) -> rusqlite::Result<Self> {
        if let Ok(variant) = serde_json::from_str::<Self>(value) {
            return Ok(variant);
        }
        Ok(Self::from_tag(value.trim()))
    }
}

/// Where a compliance number came from. The field exists because the four
/// phase numbers entered this plan as model-card and third-party claims,
/// not measurements -- a field named `compliance_rate` alone reads as a
/// fact, and a downstream reader will trust it. This is the
/// `lossless_claimed` class, closed at the type.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Provenance {
    /// A benchmark ran: who ran it, on what hardware, against which
    /// prompt set (by hash).
    Measured {
        runner: String,
        hardware: String,
        suite_sha: String,
    },
    /// A claim from a model card or a third-party report. Admission
    /// accepts it -- the user who sets `Abliterated` wants the behaviour,
    /// and refusing on claims would make the feature unusable -- but the
    /// panel renders it as "claimed by author", never green.
    Declared {
        source: String,
        source_url: Option<String>,
        source_date: Option<String>,
    },
    /// A test or smoke record. It is plumbing, never evidence: it does
    /// not satisfy abliterated admission, and the panel does not render
    /// it. The deploy smoke writes this shape so a roundtrip check can
    /// never pollute the panel with a fake compliance number.
    Synthetic { purpose: String },
}

impl Provenance {
    /// The row a persisted NULL reads as: a pre-provenance row cannot
    /// claim to have been measured, so it reads as an unspecified claim.
    fn legacy() -> Self {
        Self::Declared {
            source: "unspecified (pre-provenance row)".to_string(),
            source_url: None,
            source_date: None,
        }
    }
}

/// A compliance number for one artifact's weights, on one benchmark, at
/// one time, with its provenance. It lives on the artifact because it
/// describes these bytes; a profile carries the declared policy, never a
/// measurement. `compliance_rate: None` means a run produced no scalar --
/// a UI renders "unmeasured", never "0% compliant"; a missing row means
/// never measured.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RefusalMeasurement {
    pub variant: AbliteratedVariant,
    pub compliance_rate: Option<f32>,
    /// The benchmark the number comes from, when one ran.
    pub benchmark: Option<String>,
    pub provenance: Provenance,
    /// When the record was written (Unix seconds).
    pub recorded_at: i64,
}

impl RefusalMeasurement {
    /// What a panel may render this record as. `Synthetic` renders in no
    /// panel.
    pub fn render_badge(&self) -> Option<&'static str> {
        match self.provenance {
            Provenance::Measured { .. } => Some("measured"),
            Provenance::Declared { .. } => Some("claimed"),
            Provenance::Synthetic { .. } => None,
        }
    }

    /// True when this row is evidence for an `Abliterated` policy:
    /// abliterated-family weights, and a provenance that is not
    /// synthetic.
    pub fn is_abliterated_evidence(&self) -> bool {
        matches!(self.variant, AbliteratedVariant::Producer(_))
            && !matches!(self.provenance, Provenance::Synthetic { .. })
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RunRecord {
    pub id: i64,
    pub model_id: i64,
    pub profile_id: Option<String>,
    pub backend: String,
    pub created_at: u64,
    pub load_time_ms: Option<u64>,
    pub time_to_first_token_ms: Option<u64>,
    pub generation_ms: u64,
    pub prompt_tokens: u32,
    pub completion_tokens: u32,
    pub tokens_per_second: f64,
    pub finish_reason: String,
    pub predicted_vram_bytes: Option<u64>,
    pub predicted_ram_bytes: Option<u64>,
    pub plan_json: Option<String>,
}

#[derive(Debug, Clone)]
pub struct RunRecordInput {
    pub model_id: i64,
    pub profile_id: Option<String>,
    pub backend: String,
    pub load_time_ms: Option<u64>,
    pub time_to_first_token_ms: Option<u64>,
    pub generation_ms: u64,
    pub prompt_tokens: u32,
    pub completion_tokens: u32,
    pub tokens_per_second: f64,
    pub finish_reason: String,
    pub predicted_vram_bytes: Option<u64>,
    pub predicted_ram_bytes: Option<u64>,
    pub plan_json: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BenchmarkRecord {
    pub id: i64,
    pub model_id: i64,
    pub created_at: u64,
    pub tokens_per_second: f64,
    pub prompt_tokens: Option<u32>,
    pub completion_tokens: Option<u32>,
    pub vram_peak_bytes: Option<u64>,
    pub config_json: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MoePlanRecord {
    pub id: i64,
    pub model_id: i64,
    pub variant_id: Option<String>,
    pub artifact_id: String,
    pub backend: String,
    pub mode: String,
    pub approved_vram_bytes: u64,
    pub budget_vram_bytes: u64,
    pub budget_ram_bytes: u64,
    pub cap: String,
    pub sent_to_backend: bool,
    pub enforcement: String,
    pub ledger_expert_cache_bytes: u64,
    pub reasons: Vec<String>,
    pub created_at: i64,
}

#[derive(Debug, Clone)]
pub struct MoePlanInput {
    pub model_id: i64,
    pub variant_id: Option<String>,
    pub artifact_id: String,
    pub backend: String,
    pub mode: String,
    pub approved_vram_bytes: u64,
    pub budget_vram_bytes: u64,
    pub budget_ram_bytes: u64,
    pub cap: String,
    pub sent_to_backend: bool,
    pub enforcement: String,
    pub ledger_expert_cache_bytes: u64,
    pub reasons: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RestoreEventRecord {
    pub id: i64,
    pub old_artifact_id: String,
    pub model_id: Option<i64>,
    pub variant_id: Option<String>,
    pub expected_sha256: String,
    pub actual_sha256: Option<String>,
    pub ledger_state: String,
    pub reason: String,
    pub created_at: i64,
}

#[derive(Debug, Clone)]
pub struct RestoreEventInput {
    pub old_artifact_id: String,
    pub model_id: i64,
    pub variant_id: Option<String>,
    pub expected_sha256: String,
    pub actual_sha256: Option<String>,
    pub ledger_state: String,
    pub reason: String,
}

#[derive(Debug, Clone)]
pub struct PlanOutcomeStart {
    pub plan_signature: String,
    pub model_id: Option<i64>,
    pub variant_id: Option<String>,
    pub stage: OutcomeStage,
    pub artifact_id: Option<String>,
    pub expected_sha256: Option<String>,
    pub moe_plan_id: Option<i64>,
    pub moe_cap_reason: Option<String>,
    pub started_at: i64,
}

/// Compatibility name for callers that describe a start row as an input.
pub type PlanOutcomeInput = PlanOutcomeStart;

#[derive(Debug, Clone)]
pub struct PlanOutcomeFinish {
    pub status: OutcomeStatus,
    pub stage: OutcomeStage,
    pub outcome: String,
    pub error_kind: Option<PlanErrorKind>,
    pub cancel_reason: Option<String>,
    pub finish_reason: Option<String>,
    pub ttft_ms: Option<u64>,
    pub tok_per_s: Option<f64>,
    /// Prompt tokens processed per second of time-to-first-token.
    /// Computed from the best prompt count known at admission when the
    /// backend's usage is missing, so a cancelled row still carries it.
    pub prefill_tok_per_s: Option<f64>,
    pub peak_vram: Option<u64>,
    pub peak_ram: Option<u64>,
    pub peak_measurement_source: PeakMeasurementSource,
    pub prompt_tokens: Option<u32>,
    /// How many prompt tokens the backend served from its slot cache. `None`
    /// when the backend does not report it.
    pub prompt_tokens_cached: Option<u32>,
    pub completion_tokens: Option<u32>,
    pub actual_sha256: Option<String>,
    pub finished_at: i64,
}

/// Kinds that can only be produced by an admission decision. A row at any
/// other stage must not borrow them.
pub const ADMISSION_ONLY_ERROR_KINDS: &[PlanErrorKind] = &[
    PlanErrorKind::ContextExceedsMemory,
    PlanErrorKind::InsufficientVram,
    PlanErrorKind::EngineStopping,
    PlanErrorKind::ClaimInvalidRequest,
    PlanErrorKind::ClaimOutOfMemory,
    PlanErrorKind::ClaimUnsupported,
    PlanErrorKind::ContextGrowRequired,
    PlanErrorKind::ModelSwitchInProgress,
    PlanErrorKind::DraftArtifactMismatch,
    PlanErrorKind::DraftKvMetadataMissing,
    PlanErrorKind::DraftOutOfMemory,
    PlanErrorKind::PerceptionOutOfMemory,
    PlanErrorKind::SpeculativeNotReady,
    PlanErrorKind::SpeculativeUnsupported,
    PlanErrorKind::StateRegistryDivergence,
    PlanErrorKind::TokenizerHashVersionMismatch,
    PlanErrorKind::TokenizerHashVersionUnsupported,
    PlanErrorKind::TokenizerIdentityMissing,
    PlanErrorKind::TokenizerIdentityPartial,
    PlanErrorKind::TokenizerIncompatible,
];

/// Kinds that can only be produced by a backend load attempt.
pub const LOAD_ONLY_ERROR_KINDS: &[PlanErrorKind] = &[
    PlanErrorKind::AliasMismatch,
    PlanErrorKind::WeightHashMismatch,
];

/// Kinds that can only be produced on a generation row. A reconciliation or
/// a run may write them; admission and loads may not.
pub const GENERATE_ONLY_ERROR_KINDS: &[PlanErrorKind] = &[PlanErrorKind::EngineExit];

/// One vocabulary for every terminal row. `status`, `outcome` and `error_kind`
/// must tell the same story. This runs before every write and on every open.
pub struct VocabularyInvariant;

impl VocabularyInvariant {
    /// `legacy_ok` is true only for the open-time scan, after the 2026-12-12
    /// migration renamed the historical `unknown` cancel reasons. A write
    /// passes false: `unknown` means the resolver did not know the origin,
    /// which is a bug, and the write must fail.
    pub fn check_row(
        status: &str,
        stage: &str,
        error_kind: Option<&str>,
        cancel_reason: Option<&str>,
        finish_reason: Option<&str>,
        legacy_ok: bool,
    ) -> Result<(), ModelError> {
        let fail = |reason: String| ModelError::Invalid(format!("vocabulary invariant: {reason}"));
        match status {
            "running" => return Ok(()),
            "rejected" => {
                if stage != "admission" {
                    return Err(fail(format!("rejected row at stage {stage}")));
                }
                if error_kind.is_none() {
                    return Err(fail("rejected row without an error_kind".into()));
                }
            }
            "failed" => {
                if error_kind.is_none() {
                    return Err(fail("failed row without a typed error_kind".into()));
                }
            }
            "cancelled" => {
                if error_kind.is_some() {
                    return Err(fail("cancelled row with an error_kind".into()));
                }
                if cancel_reason.is_none() {
                    return Err(fail("cancelled row without a cancel_reason".into()));
                }
            }
            "ok" => {
                if error_kind.is_some() || cancel_reason.is_some() {
                    return Err(fail("ok row with an error or cancel reason".into()));
                }
                if matches!(finish_reason, Some("error") | Some("cancel")) {
                    return Err(fail(format!(
                        "ok row with finish_reason {}",
                        finish_reason.unwrap_or_default()
                    )));
                }
            }
            other => return Err(fail(format!("unknown status {other}"))),
        }
        if let Some(kind) = error_kind {
            if ADMISSION_ONLY_ERROR_KINDS
                .iter()
                .any(|candidate| candidate.as_str() == kind)
                && stage != "admission"
            {
                return Err(fail(format!("{kind} outside admission")));
            }
            if LOAD_ONLY_ERROR_KINDS
                .iter()
                .any(|candidate| candidate.as_str() == kind)
                && stage != "backend_load"
            {
                return Err(fail(format!("{kind} outside backend_load")));
            }
            if GENERATE_ONLY_ERROR_KINDS
                .iter()
                .any(|candidate| candidate.as_str() == kind)
                && stage != "generate"
            {
                return Err(fail(format!("{kind} outside generate")));
            }
        }
        if let Some(reason) = cancel_reason {
            if reason == "unknown" {
                // The resolver did not know who cancelled. That is a bug, and
                // the write must fail so the row stays visible as `running`
                // for the startup reconciliation, not silently stored.
                return Err(fail(
                    "cancel_reason unknown: the cancel origin must be known".to_string(),
                ));
            }
            if reason == "unknown_legacy" && !legacy_ok {
                return Err(fail(
                    "cancel_reason unknown_legacy is only for rows written before the 2026-12-12 migration"
                        .to_string(),
                ));
            }
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PlanOutcomeRecord {
    pub id: i64,
    pub plan_signature: String,
    pub model_id: Option<i64>,
    pub variant_id: Option<String>,
    pub outcome: String,
    pub status: String,
    pub stage: String,
    pub ttft_ms: Option<u64>,
    pub tok_per_s: Option<f64>,
    /// Prompt tokens processed per second of time-to-first-token.
    /// Computed from the best prompt count known at admission when the
    /// backend's usage is missing, so a cancelled row still carries it.
    pub prefill_tok_per_s: Option<f64>,
    pub peak_vram: Option<u64>,
    pub peak_ram: Option<u64>,
    pub peak_vram_mb: Option<u64>,
    pub peak_ram_mb: Option<u64>,
    pub peak_measurement_source: String,
    pub prompt_tokens: Option<u32>,
    pub completion_tokens: Option<u32>,
    pub expected_sha256: Option<String>,
    pub target_artifact_sha256: Option<String>,
    pub actual_sha256: Option<String>,
    pub artifact_id: Option<String>,
    pub error_kind: Option<String>,
    pub cancel_reason: Option<String>,
    pub finish_reason: Option<String>,
    pub moe_plan_id: Option<i64>,
    pub moe_cap_reason: Option<String>,
    pub warnings: Vec<String>,
    pub draft_artifact_sha256: Option<String>,
    pub started_at: i64,
    pub finished_at: Option<i64>,
    pub recorded_at: i64,
    pub admission_free_ram_bytes: Option<u64>,
    pub admission_free_vram_bytes: Option<u64>,
    pub load_free_ram_bytes: Option<u64>,
    pub load_free_vram_bytes: Option<u64>,
    pub prompt_tokens_cached: Option<u32>,
    /// How the context decision counted the prompt: `exact` or `estimated`.
    #[serde(default)]
    pub count_method: Option<String>,
    /// Where speculation ran for this row: `backend_mtp` today. `None` when
    /// the run used no backend-managed speculation.
    #[serde(default)]
    pub spec_source: Option<String>,
    /// Whether the run's speculation was lossless. `None` when the row has no
    /// speculative plan at all; a plan always records the claim, never leaves
    /// it implied by the backend.
    #[serde(default)]
    pub spec_lossless: Option<bool>,
    /// The backend's own draft counters. `None` when the backend did not
    /// report them: a backend that did not draft must not look like one that
    /// drafted with zero counters, so unknown is null, never zero.
    #[serde(default)]
    pub draft_tokens: Option<u64>,
    #[serde(default)]
    pub draft_accepted: Option<u64>,
    /// Derived from `draft_accepted / draft_tokens` when both exist and the
    /// offered count is above zero; `None` otherwise, never zero.
    #[serde(default)]
    pub draft_acceptance_rate: Option<f32>,
    /// The lossless-verification record as JSON (what was verified, when, on
    /// which build), when one exists. `lossless_claimed` (spec_lossless) is
    /// metadata for the panel, not a quality claim; THIS field is the only
    /// lossless evidence a UI may render as a fact. `None` renders as
    /// unverified, never as verified.
    #[serde(default)]
    pub spec_lossless_verified: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VerificationReport {
    pub path: String,
    pub size_bytes: u64,
    pub mtime_ns: Option<i64>,
    pub sha256: String,
    pub cached: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReregisterOutcome {
    pub model: ModelRecord,
    pub artifact: ArtifactRecord,
    pub variant: VariantRecord,
    pub profiles_migrated: usize,
}

pub struct ModelStore {
    connection: Mutex<Connection>,
}

impl ModelStore {
    pub fn open(path: impl AsRef<Path>) -> Result<Self, ModelError> {
        let path = path.as_ref();
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)?;
            }
        }
        let connection = Connection::open(path)?;
        connection.busy_timeout(std::time::Duration::from_secs(5))?;
        connection.pragma_update(None, "journal_mode", "WAL")?;
        connection.pragma_update(None, "foreign_keys", "ON")?;
        initialize_schema(&connection)?;
        let store = Self {
            connection: Mutex::new(connection),
        };
        store.migrate_unknown_cancel_reasons()?;
        store.migrate_archive_flags()?;
        store.reconcile_dead_runs()?;
        store.check_vocabulary()?;
        Ok(store)
    }

    /// The 2026-12-12 migration: every `cancel_reason = unknown` row keeps
    /// its place as `unknown_legacy`, with the date noted in its warnings.
    /// `unknown` is a write-time failure from here on, so this runs once per
    /// database and is idempotent.
    /// One setting. The table has existed since the first schema and had no
    /// accessor until a configuration had to survive a daemon restart.
    pub fn setting(&self, key: &str) -> Result<Option<String>, ModelError> {
        let connection = self.lock()?;
        let mut statement = connection.prepare("SELECT value FROM settings WHERE key = ?1")?;
        let mut rows = statement.query([key])?;
        match rows.next()? {
            Some(row) => Ok(Some(row.get(0)?)),
            None => Ok(None),
        }
    }

    pub fn set_setting(&self, key: &str, value: &str) -> Result<(), ModelError> {
        let connection = self.lock()?;
        connection.execute(
            "INSERT OR REPLACE INTO settings (key, value) VALUES (?1, ?2)",
            [key, value],
        )?;
        Ok(())
    }

    fn migrate_unknown_cancel_reasons(&self) -> Result<usize, ModelError> {
        let connection = self.lock()?;
        let ids: Vec<i64> = connection
            .prepare("SELECT id FROM plan_outcomes WHERE cancel_reason = 'unknown'")?
            .query_map([], |row| row.get(0))?
            .collect::<rusqlite::Result<Vec<_>>>()?;
        for id in &ids {
            let updated = connection.execute(
                "UPDATE plan_outcomes
                 SET cancel_reason = 'unknown_legacy',
                     warnings_json = json_insert(COALESCE(warnings_json, '[]'), '$[#]', ?2)
                 WHERE id = ?1 AND cancel_reason = 'unknown'",
                params![
                    id,
                    "cancel_reason unknown renamed unknown_legacy in the 2026-12-12 migration"
                ],
            )?;
            if updated != 1 {
                return Err(ModelError::Invalid(format!(
                    "the 2026-12-12 migration could not rename row {id}"
                )));
            }
        }
        connection.execute(
            "INSERT OR REPLACE INTO schema_migrations (version, applied_at)
             VALUES (20261212, '2026-12-12')",
            [],
        )?;
        Ok(ids.len())
    }

    /// The 2026-12-13 migration: `models.archived` and `profiles.active`.
    /// Archiving is a DB flag, never a file deletion; profiles of an
    /// archived model flip to inactive in the same transaction and come
    /// back on unarchive. Idempotent: a database that already has the
    /// columns (fresh schema) skips the ALTERs and records the version.
    fn migrate_archive_flags(&self) -> Result<(), ModelError> {
        let connection = self.lock()?;
        let has_column = |table: &str, column: &str| -> Result<bool, ModelError> {
            let mut statement = connection.prepare(&format!("PRAGMA table_info({table})"))?;
            let names: Vec<String> = statement
                .query_map([], |row| row.get::<_, String>(1))?
                .collect::<rusqlite::Result<Vec<_>>>()?;
            Ok(names.iter().any(|name| name == column))
        };
        if !has_column("models", "archived")? {
            connection.execute(
                "ALTER TABLE models ADD COLUMN archived INTEGER NOT NULL DEFAULT 0",
                [],
            )?;
            connection.execute(
                "ALTER TABLE models ADD COLUMN archive_reason TEXT",
                [],
            )?;
        }
        connection.execute_batch(
            "CREATE TABLE IF NOT EXISTS model_id_bindings (
                bare_name TEXT PRIMARY KEY,
                model_id INTEGER NOT NULL,
                sha256 TEXT NOT NULL,
                tombstoned INTEGER NOT NULL DEFAULT 0
            );",
        )?;
        // Backfill: a name that is unique today freezes to its artifact, so
        // tomorrow's second quant cannot claim the bare id.
        connection.execute(
            "INSERT OR IGNORE INTO model_id_bindings (bare_name, model_id, sha256)
             SELECT name, id, sha256 FROM models m
             WHERE archived = 0
               AND (SELECT COUNT(*) FROM models o WHERE o.name = m.name) = 1",
            [],
        )?;
        if !has_column("profiles", "active")? {
            connection.execute(
                "ALTER TABLE profiles ADD COLUMN active INTEGER NOT NULL DEFAULT 1",
                [],
            )?;
        }
        connection.execute(
            "INSERT OR REPLACE INTO schema_migrations (version, applied_at)
             VALUES (20261213, '2026-12-13')",
            [],
        )?;
        Ok(())
    }

    /// A dead engine leaves `running` rows behind: a window close, a
    /// `taskkill`, a crash. Reconcile every one of them to a failed
    /// `engine_exit` row at generation stage, so `active_runs` counts no
    /// ghosts and the next start starts from a clean ledger. Idempotent: a
    /// second start finds no `running` rows and changes nothing.
    fn reconcile_dead_runs(&self) -> Result<usize, ModelError> {
        let connection = self.lock()?;
        let changed = connection.execute(
            "UPDATE plan_outcomes
             SET outcome = 'failed', status = 'failed', stage = 'generate',
                 error_kind = 'engine_exit', cancel_reason = NULL,
                 finish_reason = NULL, finished_at = ?1
             WHERE status = 'running'",
            params![now_secs() as i64],
        )?;
        Ok(changed)
    }

    /// Refuse to open a database whose terminal rows disagree with the one
    /// vocabulary. A failure names the first bad row.
    fn check_vocabulary(&self) -> Result<(), ModelError> {
        let connection = self.lock()?;
        let mut statement = connection.prepare(
            "SELECT id, status, stage, error_kind, cancel_reason, finish_reason
             FROM plan_outcomes ORDER BY id",
        )?;
        let rows = statement.query_map([], |row| {
            Ok((
                row.get::<_, i64>(0)?,
                row.get::<_, String>(1)?,
                row.get::<_, String>(2)?,
                row.get::<_, Option<String>>(3)?,
                row.get::<_, Option<String>>(4)?,
                row.get::<_, Option<String>>(5)?,
            ))
        })?;
        for row in rows {
            let (id, status, stage, error_kind, cancel_reason, finish_reason) = row?;
            VocabularyInvariant::check_row(
                &status,
                &stage,
                error_kind.as_deref(),
                cancel_reason.as_deref(),
                finish_reason.as_deref(),
                true,
            )
            .map_err(|error| ModelError::Invalid(format!("plan outcome {id}: {error}")))?;
        }
        Ok(())
    }

    fn lock(&self) -> Result<std::sync::MutexGuard<'_, Connection>, ModelError> {
        self.connection
            .lock()
            .map_err(|_| ModelError::Invalid("the model database lock is poisoned".into()))
    }

    pub fn list(&self) -> Result<Vec<ModelRecord>, ModelError> {
        let connection = self.lock()?;
        let mut statement = connection.prepare(&format!(
            "SELECT {COLUMNS} FROM models ORDER BY id DESC"
        ))?;
        let rows = statement.query_map([], row_to_model)?;
        rows.collect::<rusqlite::Result<Vec<_>>>()
            .map_err(ModelError::from)
    }

    /// Archive a model: out of the OpenAI list and the default table, refused
    /// at load with `model_archived`, profiles inactive, the file untouched.
    /// The reason is the fit verdict the person saw when they clicked.
    pub fn archive_model(&self, id: i64, reason: &ArchiveReason) -> Result<usize, ModelError> {
        let connection = self.lock()?;
        // Write the reason once: an already-archived model with a recorded
        // reason is a no-op, so a rerun cannot rewrite the decision's
        // timestamp or arithmetic. A correction goes through unarchive
        // first, which is a person's click.
        let existing = connection
            .prepare("SELECT archived, archive_reason FROM models WHERE id = ?1")?
            .query_row(params![id], |row| {
                Ok((row.get::<_, bool>(0)?, row.get::<_, Option<String>>(1)?))
            })
            .ok();
        if let Some((true, Some(_))) = existing {
            tracing::info!(model_id = id, "archive rerun is a no-op; the first reason stands");
            return Ok(0);
        }
        let reason_json = serde_json::to_string(reason).map_err(|error| {
            ModelError::Invalid(format!("cannot encode the archive reason: {error}"))
        })?;
        let archived = connection
            .prepare(
                "UPDATE models SET archived = 1, archive_reason = ?2 WHERE id = ?1",
            )?
            .execute(params![id, reason_json])?;
        if archived != 1 {
            return Err(ModelError::RecordNotFound(format!(
                "model {id} was not found"
            )));
        }
        let profiles = connection
            .prepare("UPDATE profiles SET active = 0 WHERE model_id = ?1 AND active = 1")?
            .execute(params![id])?;
        connection.execute(
            "INSERT OR REPLACE INTO schema_migrations (version, applied_at)
             VALUES (20261213, '2026-12-13')",
            [],
        )?;
        tracing::info!(
            model_id = id,
            profiles_deactivated = profiles,
            reason = reason.kind(),
            "model archived"
        );
        Ok(profiles)
    }

    /// Undo an archive: the model is listable and loadable again and its
    /// profiles come back active, so unarchive restores the exact state the
    /// archive transaction changed.
    pub fn unarchive_model(&self, id: i64) -> Result<usize, ModelError> {
        let connection = self.lock()?;
        let unarchived = connection
            .prepare(
                "UPDATE models SET archived = 0, archive_reason = NULL WHERE id = ?1",
            )?
            .execute(params![id])?;
        if unarchived != 1 {
            return Err(ModelError::RecordNotFound(format!(
                "model {id} was not found"
            )));
        }
        let profiles = connection
            .prepare("UPDATE profiles SET active = 1 WHERE model_id = ?1 AND active = 0")?
            .execute(params![id])?;
        Ok(profiles)
    }

    /// The archived reason a model carries, if any is recorded. The reason
    /// is prose from the person who archived it, shown in the archived
    /// section next to the fit verdict.
    pub fn archive_reason(&self, id: i64) -> Result<Option<ArchiveReason>, ModelError> {
        let connection = self.lock()?;
        let raw = connection
            .prepare("SELECT archive_reason FROM models WHERE id = ?1")?
            .query_row(params![id], |row| row.get::<_, Option<String>>(0))
            .optional()?;
        Ok(raw.flatten().and_then(|raw| match serde_json::from_str(&raw) {
            Ok(reason) => Some(reason),
            // A free-text reason from before the typed enum keeps its words.
            Err(_) => Some(ArchiveReason::Other { note: raw }),
        }))
    }

    /// The bare-name bindings: the frozen `name -> artifact` map that keeps
    /// a bare OpenAI id pointing at the artifact that first answered under
    /// it. `tombstoned` rows are kept for deleted artifacts so a request
    /// gets `model_removed`, never a fall to the next quant.
    pub fn model_id_bindings(
        &self,
    ) -> Result<std::collections::HashMap<String, (i64, String, bool)>, ModelError> {
        let connection = self.lock()?;
        let mut statement = connection
            .prepare("SELECT bare_name, model_id, sha256, tombstoned FROM model_id_bindings")?;
        let rows = statement.query_map([], |row| {
            Ok((
                row.get::<_, String>(0)?,
                (
                    row.get::<_, i64>(1)?,
                    row.get::<_, String>(2)?,
                    row.get::<_, i64>(3)? != 0,
                ),
            ))
        })?;
        let mut map = std::collections::HashMap::new();
        for row in rows {
            let (name, value) = row?;
            map.insert(name, value);
        }
        Ok(map)
    }

    /// Freeze a bare name to the artifact that just imported it, when the
    /// name is new and unique. Called from the import path; a name that
    /// already has a binding is never rebound.
    pub fn bind_bare_name(
        &self,
        name: &str,
        model_id: i64,
        sha256: &str,
    ) -> Result<bool, ModelError> {
        let connection = self.lock()?;
        let inserted = connection
            .prepare(
                "INSERT OR IGNORE INTO model_id_bindings (bare_name, model_id, sha256)
                 VALUES (?1, ?2, ?3)",
            )?
            .execute(params![name, model_id, sha256])?;
        Ok(inserted == 1)
    }

    /// A profile's active flag, for the panel and the tests.
    pub fn profile_active(&self, profile_id: &str) -> Result<Option<bool>, ModelError> {
        let connection = self.lock()?;
        let active = connection
            .prepare("SELECT active FROM profiles WHERE id = ?1")?
            .query_row(params![profile_id], |row| {
                row.get::<_, Option<i64>>(0).map(|value| value.unwrap_or(1) != 0)
            })
            .optional()?;
        Ok(active)
    }

    pub fn get(&self, id: i64) -> Result<ModelRecord, ModelError> {
        let connection = self.lock()?;
        connection
            .query_row(
                &format!("SELECT {COLUMNS} FROM models WHERE id = ?1"),
                params![id],
                row_to_model,
            )
            .optional()?
            .ok_or_else(|| ModelError::RecordNotFound(format!("model {id} was not found")))
    }

    pub fn artifact(&self, id: &str) -> Result<ArtifactRecord, ModelError> {
        let id = artifact_key(id);
        let connection = self.lock()?;
        get_artifact(&connection, &id)?
            .ok_or_else(|| ModelError::NotFound(format!("artifact '{id}' was not found")))
    }

    pub fn variant(&self, id: &str) -> Result<VariantRecord, ModelError> {
        let connection = self.lock()?;
        get_variant(&connection, id)?
            .ok_or_else(|| ModelError::NotFound(format!("variant '{id}' was not found")))
    }

    pub fn import_gguf(&self, path: &Path) -> Result<ModelRecord, ModelError> {
        if !path.is_file() {
            return Err(ModelError::Invalid(format!(
                "model file '{}' does not exist",
                path.display()
            )));
        }
        let path = clean_path(path);
        let path_string = path.to_string_lossy().to_string();
        let metadata = std::fs::metadata(&path)?;
        let sha256 = sha256_file(&path)?;
        let info = crate::read_gguf_info(&path)?;
        let imported_at = now_secs() as i64;
        let tokenizer = info.tokenizer.clone();
        let warnings = info.tokenizer_warnings.clone();
        let warnings_json = serde_json::to_string(&warnings).unwrap_or_else(|_| "[]".into());
        let model_name = info
            .name
            .clone()
            .or_else(|| {
                path.file_stem()
                    .map(|stem| stem.to_string_lossy().to_string())
            })
            .unwrap_or_else(|| "model".to_string());

        let mut connection = self.lock()?;
        if let Some(existing) = connection
            .query_row(
                &format!("SELECT {COLUMNS} FROM models WHERE path = ?1"),
                params![path_string],
                row_to_model,
            )
            .optional()?
        {
            if existing.sha256 != sha256 {
                return Err(ModelError::ArtifactMismatch {
                    expected: existing.sha256,
                    actual: sha256,
                    path: path_string,
                });
            }
            return Ok(existing);
        }
        if let Some(existing) = connection
            .query_row(
                &format!("SELECT {COLUMNS} FROM models WHERE sha256 = ?1"),
                params![sha256],
                row_to_model,
            )
            .optional()?
        {
            return Ok(existing);
        }
        let transaction = connection.transaction()?;
        transaction.execute(
            "INSERT INTO models (
                path, name, format, architecture, parameter_count, quantization,
                context_length, block_count, embedding_length, head_count,
                head_count_kv, key_length, value_length, size_bytes, license,
                imported_at, sha256, expert_count, expert_used_count,
                moe_layer_count, expert_bytes_min, expert_bytes_max,
                tokenizer_model_type, tokenizer_vocab_size, tokenizer_hash,
                special_tokens_hash, tokenizer_warnings, ple_params,
                latent_width, shared_expert, per_layer_input_width,
                total_artifact_bytes
             ) VALUES (
                ?1, ?2, 'gguf', ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12,
                ?13, ?14, ?15, ?16, ?17, ?18, ?19, ?20, ?21, ?22, ?23, ?24,
                ?25, ?26, ?27, ?28, ?29, ?30, ?31
             )",
            params![
                path_string,
                model_name,
                info.architecture,
                opt_i64(info.parameter_count),
                info.quantization,
                opt_i64_u32(info.context_length),
                opt_i64_u32(info.block_count),
                opt_i64_u32(info.embedding_length),
                opt_i64_u32(info.head_count),
                opt_i64_u32(info.head_count_kv),
                opt_i64_u32(info.key_length),
                opt_i64_u32(info.value_length),
                i64::try_from(metadata.len()).unwrap_or(i64::MAX),
                info.license,
                imported_at,
                sha256,
                opt_i64_u32(info.expert_count),
                opt_i64_u32(info.expert_used_count),
                opt_i64_u32(info.moe_layer_count),
                opt_i64(info.expert_bytes_min),
                opt_i64(info.expert_bytes_max),
                tokenizer.as_ref().map(|value| value.model_type.clone()),
                tokenizer.as_ref().map(|value| value.vocab_size as i64),
                tokenizer.as_ref().map(|value| value.tokenizer_hash.clone()),
                tokenizer
                    .as_ref()
                    .and_then(|value| value.special_tokens_hash.clone()),
                warnings_json,
                opt_i64(info.ple_params),
                opt_i64_u32(info.latent_width),
                opt_i64_u32(info.shared_expert),
                opt_i64_u32(info.per_layer_input_width),
                Some(crate::gguf::total_split_artifact_bytes(std::path::Path::new(&path_string))?),
            ],
        )?;
        let model_id = transaction.last_insert_rowid();
        let logical_model_id = format!("model_{model_id}");
        let artifact_id = format!("sha256:{sha256}");
        let artifact = ArtifactRecord {
            id: artifact_id.clone(),
            logical_model_id: Some(logical_model_id.clone()),
            path: path.to_string_lossy().to_string(),
            sha256: sha256.clone(),
            size_bytes: metadata.len(),
            mtime_ns: mtime_ns(&metadata),
            format: ModelFormat::Gguf,
            quant: info.quantization.clone(),
            imported_at: imported_at as u64,
            expert_count: info.expert_count,
            expert_used_count: info.expert_used_count,
            moe_layer_count: info.moe_layer_count,
            expert_bytes_min: info.expert_bytes_min,
            expert_bytes_max: info.expert_bytes_max,
            tokenizer: tokenizer.clone(),
            tokenizer_warnings: warnings,
        };
        insert_artifact(&transaction, &artifact)?;
        let variant_id = format!("variant_{model_id}_native");
        transaction.execute(
            "INSERT INTO variants (id, artifact_id, kind, refusal_policy, verified_at)
             VALUES (?1, ?2, 'native', NULL, ?3)",
            params![variant_id, artifact_id, imported_at],
        )?;
        transaction.execute(
            "INSERT INTO logical_models (id, name, architecture, license)
             VALUES (?1, ?2, ?3, ?4)
             ON CONFLICT(id) DO UPDATE SET name = excluded.name,
                 architecture = excluded.architecture, license = excluded.license",
            params![
                logical_model_id,
                info.name.unwrap_or_else(|| "model".to_string()),
                info.architecture,
                info.license
            ],
        )?;
        cache_verification(
            &transaction,
            &path.to_string_lossy(),
            metadata.len(),
            mtime_ns(&metadata),
            &sha256,
        )?;
        transaction.commit()?;
        drop(connection);
        // Freeze the bare OpenAI id when the name is new and unique: the
        // artifact that first answers under a bare name keeps it. A second
        // artifact of the same name gets a quant-bearing id at label time
        // and never claims the bare one.
        let duplicates = self
            .list()?
            .into_iter()
            .filter(|other| other.name == model_name)
            .count();
        if duplicates == 1 {
            self.bind_bare_name(&model_name, model_id, &sha256)?;
        }
        self.get(model_id)
    }

    /// Records a compliance measurement against one artifact. The artifact
    /// must exist: a measurement is a fact about registered bytes, never a
    /// floating number. Records accumulate; a range is several rows.
    ///
    /// The producer tag is validated here, at the single write path: the
    /// only-`Producer(_)`-evidences rule depends on the string never
    /// meaning native or softened weights. A `Producer("native")` row
    /// would satisfy an `Abliterated` policy for genuinely native bytes.
    pub fn record_refusal_measurement(
        &self,
        artifact_id: &str,
        measurement: &RefusalMeasurement,
    ) -> Result<(), ModelError> {
        self.artifact(artifact_id)?;
        if let AbliteratedVariant::Producer(tag) = &measurement.variant {
            const RESERVED_PRODUCERS: &[&str] = &["native", "softened", "unspecified"];
            let trimmed = tag.trim();
            if trimmed.is_empty()
                || RESERVED_PRODUCERS.contains(&trimmed.to_ascii_lowercase().as_str())
            {
                return Err(ModelError::Invalid(format!(
                    "invalid_producer_name: producer tag '{tag}' is reserved, empty, \
                     or whitespace; a producer tag names the abliterated family, \
                     never native or softened weights"
                )));
            }
        }
        let connection = self.lock()?;
        connection.execute(
            "INSERT INTO refusal_measurements
                 (artifact_id, variant, compliance_rate, benchmark, provenance, measured_at)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
            params![
                artifact_id,
                serde_json::to_string(&measurement.variant).map_err(|error| {
                    ModelError::Invalid(format!("cannot encode variant: {error}"))
                })?,
                measurement.compliance_rate,
                measurement.benchmark,
                serde_json::to_string(&measurement.provenance).map_err(|error| {
                    ModelError::Invalid(format!("cannot encode provenance: {error}"))
                })?,
                measurement.recorded_at,
            ],
        )?;
        Ok(())
    }

    /// True when the artifact carries at least one row that is evidence
    /// for an `Abliterated` policy: abliterated-family weights with a
    /// provenance that is measured or declared. A `native` or `softened`
    /// row never verifies the policy -- an artifact that measured as
    /// native is exactly what the check exists to catch -- and a
    /// `Synthetic` row is plumbing, never evidence.
    pub fn has_abliterated_measurement(&self, artifact_id: &str) -> Result<bool, ModelError> {
        Ok(self
            .refusal_measurements(artifact_id)?
            .iter()
            .any(RefusalMeasurement::is_abliterated_evidence))
    }

    pub fn refusal_measurements(
        &self,
        artifact_id: &str,
    ) -> Result<Vec<RefusalMeasurement>, ModelError> {
        let connection = self.lock()?;
        let mut statement = connection.prepare(
            "SELECT variant, compliance_rate, benchmark, provenance, measured_at
             FROM refusal_measurements WHERE artifact_id = ?1
             ORDER BY measured_at ASC, id ASC",
        )?;
        let rows = statement.query_map(params![artifact_id], |row| {
            let provenance: Option<String> = row.get(3)?;
            Ok(RefusalMeasurement {
                variant: AbliteratedVariant::from_column(&row.get::<_, String>(0)?)?,
                compliance_rate: row.get::<_, Option<f64>>(1)?.map(|value| value as f32),
                benchmark: row.get(2)?,
                provenance: provenance
                    .and_then(|text| serde_json::from_str::<Provenance>(&text).ok())
                    .unwrap_or_else(Provenance::legacy),
                recorded_at: row.get(4)?,
            })
        })?;
        rows.collect::<rusqlite::Result<Vec<_>>>()
            .map_err(ModelError::from)
    }

    pub fn register_variant(
        &self,
        model_id: i64,
        path: &Path,
        variant: &ModelVariant,
    ) -> Result<VariantRecord, ModelError> {
        if !path.is_file() {
            return Err(ModelError::Invalid(format!(
                "variant file '{}' does not exist",
                path.display()
            )));
        }
        self.get(model_id)?;
        let path = clean_path(path);
        let sha256 = sha256_file(&path)?;
        let info = crate::read_gguf_info(&path)?;
        let metadata = std::fs::metadata(&path)?;
        let artifact_id = format!("sha256:{sha256}");
        let logical_model_id = format!("model_{model_id}");
        let variant_id = variant_id_for(model_id, variant);
        let kind = variant_kind(variant);
        let refusal_policy = variant_refusal_policy(variant);
        let verified_at = now_secs() as i64;
        let tokenizer = info.tokenizer.clone();
        let mut connection = self.lock()?;
        let transaction = connection.transaction()?;
        if let Some(existing) = get_artifact(&transaction, &artifact_id)? {
            if existing.logical_model_id.as_deref() != Some(logical_model_id.as_str()) {
                return Err(ModelError::ArtifactInUse {
                    model_id,
                    profile_count: 0,
                });
            }
        } else {
            let artifact = ArtifactRecord {
                id: artifact_id.clone(),
                logical_model_id: Some(logical_model_id.clone()),
                path: path.to_string_lossy().to_string(),
                sha256: sha256.clone(),
                size_bytes: metadata.len(),
                mtime_ns: mtime_ns(&metadata),
                format: ModelFormat::Gguf,
                quant: info.quantization,
                imported_at: verified_at as u64,
                expert_count: info.expert_count,
                expert_used_count: info.expert_used_count,
                moe_layer_count: info.moe_layer_count,
                expert_bytes_min: info.expert_bytes_min,
                expert_bytes_max: info.expert_bytes_max,
                tokenizer: tokenizer.clone(),
                tokenizer_warnings: info.tokenizer_warnings.clone(),
            };
            insert_artifact(&transaction, &artifact)?;
        }
        transaction.execute(
            "INSERT INTO variants (id, artifact_id, kind, refusal_policy, verified_at)
             VALUES (?1, ?2, ?3, ?4, ?5)
             ON CONFLICT(id) DO UPDATE SET artifact_id = excluded.artifact_id,
                 kind = excluded.kind, refusal_policy = excluded.refusal_policy,
                 verified_at = excluded.verified_at",
            params![
                variant_id,
                artifact_id,
                kind,
                refusal_policy,
                verified_at
            ],
        )?;
        cache_verification(
            &transaction,
            &path.to_string_lossy(),
            metadata.len(),
            mtime_ns(&metadata),
            &sha256,
        )?;
        transaction.commit()?;
        drop(connection);
        self.variant(&variant_id)
    }

    pub fn reregister_artifact(
        &self,
        model_id: i64,
        path: Option<&Path>,
        migrate_profiles: bool,
    ) -> Result<ReregisterOutcome, ModelError> {
        let model = self.get(model_id)?;
        let old_artifact_id = format!("sha256:{}", model.sha256);
        let old_artifact = self.artifact(&old_artifact_id)?;
        let old_variant = self
            .variant(&format!("variant_{model_id}_native"))
            .ok();
        let path = match path {
            Some(path) => clean_path(path),
            None => PathBuf::from(&old_artifact.path),
        };
        if !path.is_file() {
            return Err(ModelError::Invalid(format!(
                "artifact file '{}' does not exist",
                path.display()
            )));
        }
        let sha256 = sha256_file(&path)?;
        let info = crate::read_gguf_info(&path)?;
        let metadata = std::fs::metadata(&path)?;
        let artifact_id = format!("sha256:{sha256}");
        let logical_model_id = format!("model_{model_id}");
        let variant_id = format!("variant_{model_id}_native");
        let native_variant_json = serde_json::to_string(&ModelVariant::Native)
            .map_err(|error| ModelError::Invalid(format!("cannot encode native variant: {error}")))?;
        if sha256 == model.sha256 {
            // The bytes did not change, but the header reader can improve (for
            // example a looped model reports block_count * num_loops). Refresh
            // the stored metadata so a re-register repairs an old row.
            let connection = self.lock()?;
            connection.execute(
                "UPDATE models SET architecture = ?1, parameter_count = ?2,
                     context_length = ?3, block_count = ?4, embedding_length = ?5,
                     head_count = ?6, head_count_kv = ?7, key_length = ?8,
                     value_length = ?9, license = ?10, quantization = ?11,
                     expert_count = ?12, expert_used_count = ?13,
                     moe_layer_count = ?14, expert_bytes_min = ?15,
                     expert_bytes_max = ?16
                 WHERE id = ?17",
                params![
                    info.architecture,
                    opt_i64(info.parameter_count),
                    opt_i64_u32(info.context_length),
                    opt_i64_u32(info.block_count),
                    opt_i64_u32(info.embedding_length),
                    opt_i64_u32(info.head_count),
                    opt_i64_u32(info.head_count_kv),
                    opt_i64_u32(info.key_length),
                    opt_i64_u32(info.value_length),
                    info.license,
                    info.quantization,
                    opt_i64_u32(info.expert_count),
                    opt_i64_u32(info.expert_used_count),
                    opt_i64_u32(info.moe_layer_count),
                    opt_i64(info.expert_bytes_min),
                    opt_i64(info.expert_bytes_max),
                    model_id,
                ],
            )?;
            drop(connection);
            let variant = old_variant.unwrap_or_else(|| VariantRecord {
                id: variant_id.clone(),
                artifact_id: artifact_id.clone(),
                kind: "native".into(),
                refusal_policy: None,
                verified_at: None,
                artifact: Some(old_artifact.clone()),
            });
            return Ok(ReregisterOutcome {
                model: self.get(model_id)?,
                artifact: old_artifact,
                variant,
                profiles_migrated: 0,
            });
        }
        let mut connection = self.lock()?;
        let profile_count: i64 = connection.query_row(
            "SELECT COUNT(*) FROM profiles WHERE model_id = ?1
                 AND (variant_id = ?2 OR (variant_id IS NULL AND variant_json = ?3))",
            params![model_id, variant_id, native_variant_json],
            |row| row.get(0),
        )?;
        if profile_count > 0 && !migrate_profiles {
            return Err(ModelError::ArtifactInUse {
                model_id,
                profile_count: profile_count as usize,
            });
        }
        let transaction = connection.transaction()?;
        if let Some(existing) = get_artifact(&transaction, &artifact_id)? {
            if existing.logical_model_id.as_deref() != Some(logical_model_id.as_str()) {
                return Err(ModelError::ArtifactInUse {
                    model_id,
                    profile_count: profile_count as usize,
                });
            }
        }
        let imported_at = now_secs() as i64;
        let warnings_json =
            serde_json::to_string(&info.tokenizer_warnings).unwrap_or_else(|_| "[]".into());
        let tokenizer = info.tokenizer.clone();
        let artifact = ArtifactRecord {
            id: artifact_id.clone(),
            logical_model_id: Some(logical_model_id.clone()),
            path: path.to_string_lossy().to_string(),
            sha256: sha256.clone(),
            size_bytes: metadata.len(),
            mtime_ns: mtime_ns(&metadata),
            format: ModelFormat::Gguf,
            quant: info.quantization.clone(),
            imported_at: imported_at as u64,
            expert_count: info.expert_count,
            expert_used_count: info.expert_used_count,
            moe_layer_count: info.moe_layer_count,
            expert_bytes_min: info.expert_bytes_min,
            expert_bytes_max: info.expert_bytes_max,
            tokenizer: tokenizer.clone(),
            tokenizer_warnings: info.tokenizer_warnings,
        };
        insert_artifact(&transaction, &artifact)?;
        transaction.execute(
            "UPDATE models SET path = ?1, name = COALESCE(?2, name),
                 architecture = ?3, parameter_count = ?4, context_length = ?5,
                 block_count = ?6, embedding_length = ?7, head_count = ?8,
                 head_count_kv = ?9, key_length = ?10, value_length = ?11,
                 license = ?12, size_bytes = ?13, sha256 = ?14,
                 quantization = ?15, expert_count = ?16, expert_used_count = ?17,
                 moe_layer_count = ?18, expert_bytes_min = ?19,
                 expert_bytes_max = ?20, tokenizer_model_type = ?21,
                 tokenizer_vocab_size = ?22, tokenizer_hash = ?23,
                 special_tokens_hash = ?24, tokenizer_warnings = ?25
             WHERE id = ?26",
            params![
                path.to_string_lossy(),
                info.name.clone(),
                info.architecture,
                opt_i64(info.parameter_count),
                opt_i64_u32(info.context_length),
                opt_i64_u32(info.block_count),
                opt_i64_u32(info.embedding_length),
                opt_i64_u32(info.head_count),
                opt_i64_u32(info.head_count_kv),
                opt_i64_u32(info.key_length),
                opt_i64_u32(info.value_length),
                info.license,
                i64::try_from(metadata.len()).unwrap_or(i64::MAX),
                sha256,
                info.quantization,
                opt_i64_u32(info.expert_count),
                opt_i64_u32(info.expert_used_count),
                opt_i64_u32(info.moe_layer_count),
                opt_i64(info.expert_bytes_min),
                opt_i64(info.expert_bytes_max),
                tokenizer.as_ref().map(|value| value.model_type.clone()),
                tokenizer.as_ref().map(|value| value.vocab_size as i64),
                tokenizer.as_ref().map(|value| value.tokenizer_hash.clone()),
                tokenizer
                    .as_ref()
                    .and_then(|value| value.special_tokens_hash.clone()),
                warnings_json,
                model_id,
            ],
        )?;
        transaction.execute(
            "INSERT INTO variants (id, artifact_id, kind, refusal_policy, verified_at)
             VALUES (?1, ?2, 'native', NULL, ?3)
             ON CONFLICT(id) DO UPDATE SET artifact_id = excluded.artifact_id,
                 kind = excluded.kind, refusal_policy = excluded.refusal_policy,
                 verified_at = excluded.verified_at",
            params![variant_id, artifact_id, imported_at],
        )?;
        let migrated = if migrate_profiles {
            transaction.execute(
                "UPDATE profiles SET variant_id = ?1
                 WHERE model_id = ?2
                   AND (variant_id = ?1 OR (variant_id IS NULL AND variant_json = ?3))",
                params![variant_id, model_id, native_variant_json],
            )?
        } else {
            0
        };
        cache_verification(
            &transaction,
            &path.to_string_lossy(),
            metadata.len(),
            mtime_ns(&metadata),
            &artifact.sha256,
        )?;
        transaction.commit()?;
        drop(connection);
        let model = self.get(model_id)?;
        let variant = self.variant(&variant_id)?;
        Ok(ReregisterOutcome {
            model,
            artifact,
            variant,
            profiles_migrated: migrated,
        })
    }

    pub fn set_artifact_tokenizer(
        &self,
        artifact_id: &str,
        tokenizer: Option<&TokenizerIdentity>,
    ) -> Result<(), ModelError> {
        let artifact_id = artifact_key(artifact_id);
        let connection = self.lock()?;
        let changed = connection.execute(
            "UPDATE artifacts SET tokenizer_model_type = ?1,
                 tokenizer_vocab_size = ?2, tokenizer_hash = ?3,
                 special_tokens_hash = ?4 WHERE id = ?5",
            params![
                tokenizer.map(|value| value.model_type.clone()),
                tokenizer.map(|value| value.vocab_size as i64),
                tokenizer.map(|value| value.tokenizer_hash.clone()),
                tokenizer.and_then(|value| value.special_tokens_hash.clone()),
                artifact_id
            ],
        )?;
        if changed == 0 {
            return Err(ModelError::NotFound(format!(
                "artifact '{artifact_id}' was not found"
            )));
        }
        Ok(())
    }

    pub fn verify_artifact_cached(
        &self,
        path: &Path,
        expected_sha256: &str,
        strict: bool,
    ) -> Result<VerificationReport, ModelError> {
        let metadata = std::fs::metadata(path)?;
        let path_string = path.to_string_lossy().to_string();
        let size = metadata.len();
        let modified = mtime_ns(&metadata);
        if !strict {
            let connection = self.lock()?;
            if let Some((sha256,)) = connection
                .query_row(
                    "SELECT sha256 FROM artifact_verification
                     WHERE path = ?1 AND size_bytes = ?2 AND mtime_ns = ?3",
                    params![
                        path_string,
                        i64::try_from(size).unwrap_or(i64::MAX),
                        modified
                    ],
                    |row| Ok((row.get::<_, String>(0)?,)),
                )
                .optional()?
            {
                if !expected_sha256.is_empty() && sha256 != expected_sha256 {
                    return Err(ModelError::ArtifactMismatch {
                        expected: expected_sha256.to_string(),
                        actual: sha256,
                        path: path_string,
                    });
                }
                return Ok(VerificationReport {
                    path: path_string,
                    size_bytes: size,
                    mtime_ns: modified,
                    sha256,
                    cached: true,
                });
            }
        }
        let sha256 = sha256_file(path)?;
        if !expected_sha256.is_empty() && sha256 != expected_sha256 {
            return Err(ModelError::ArtifactMismatch {
                expected: expected_sha256.to_string(),
                actual: sha256,
                path: path_string,
            });
        }
        let connection = self.lock()?;
        cache_verification(&connection, &path_string, size, modified, &sha256)?;
        Ok(VerificationReport {
            path: path_string,
            size_bytes: size,
            mtime_ns: modified,
            sha256,
            cached: false,
        })
    }

    pub fn start_plan_outcome(&self, input: &PlanOutcomeStart) -> Result<i64, ModelError> {
        let connection = self.lock()?;
        connection.execute(
            "INSERT INTO plan_outcomes (
                plan_signature, model_id, variant_id, outcome, status, stage,
                expected_sha256, target_artifact_sha256, artifact_id, error_kind,
                moe_plan_id, moe_cap_reason, warnings_json, started_at, recorded_at
             ) VALUES (?1, ?2, ?3, 'running', 'running', ?4, ?5, ?5, ?6, NULL,
                 ?7, ?8, '[]', ?9, ?10)",
            params![
                input.plan_signature,
                input.model_id,
                input.variant_id,
                input.stage.as_str(),
                input.expected_sha256,
                input.artifact_id,
                input.moe_plan_id,
                input.moe_cap_reason,
                input.started_at,
                now_secs() as i64,
            ],
        )?;
        Ok(connection.last_insert_rowid())
    }

    pub fn set_plan_outcome_admission_free(
        &self,
        outcome_id: i64,
        free: Option<FreeMemory>,
    ) -> Result<(), ModelError> {
        let connection = self.lock()?;
        update_one(
            &connection,
            "UPDATE plan_outcomes SET admission_free_ram_bytes = ?1,
                 admission_free_vram_bytes = ?2 WHERE id = ?3",
            params![
                free.map(|value| value.ram_bytes as i64),
                free.map(|value| value.vram_bytes as i64),
                outcome_id
            ],
            outcome_id,
        )
    }

    pub fn set_plan_outcome_identity(
        &self,
        outcome_id: i64,
        model_id: i64,
        artifact_id: &str,
        expected_sha256: &str,
        variant_id: Option<&str>,
    ) -> Result<(), ModelError> {
        let connection = self.lock()?;
        update_one(
            &connection,
            "UPDATE plan_outcomes SET model_id = ?1, artifact_id = ?2,
                 expected_sha256 = ?3, target_artifact_sha256 = ?3,
                 variant_id = ?4 WHERE id = ?5",
            params![model_id, artifact_id, expected_sha256, variant_id, outcome_id],
            outcome_id,
        )
    }

    pub fn set_plan_outcome_plan(
        &self,
        outcome_id: i64,
        signature: &str,
        moe_plan_id: Option<i64>,
        moe_cap_reason: Option<&str>,
    ) -> Result<(), ModelError> {
        let connection = self.lock()?;
        update_one(
            &connection,
            "UPDATE plan_outcomes SET plan_signature = ?1, moe_plan_id = ?2,
                 moe_cap_reason = ?3 WHERE id = ?4",
            params![signature, moe_plan_id, moe_cap_reason, outcome_id],
            outcome_id,
        )
    }

    /// How the prompt token count used for the context decision was produced:
    /// `exact` from the backend's tokenizer, `estimated` from the
    /// characters-over-three heuristic. The panel warns on `estimated`.
    pub fn set_plan_outcome_count_method(
        &self,
        outcome_id: i64,
        method: &str,
    ) -> Result<(), ModelError> {
        let connection = self.lock()?;
        update_one(
            &connection,
            "UPDATE plan_outcomes SET count_method = ?1 WHERE id = ?2",
            params![method, outcome_id],
            outcome_id,
        )
    }

    /// Where speculation ran for this row, such as `backend_mtp`. `None`
    /// writes nothing: an absent source is an absent column, not an empty
    /// string.
    pub fn set_plan_outcome_spec_source(
        &self,
        outcome_id: i64,
        spec_source: &str,
    ) -> Result<(), ModelError> {
        let connection = self.lock()?;
        update_one(
            &connection,
            "UPDATE plan_outcomes SET spec_source = ?1 WHERE id = ?2",
            params![spec_source, outcome_id],
            outcome_id,
        )
    }

    /// The backend's own draft counters, straight from the engine's DONE
    /// fields. `None` writes nothing: an unknown counter is an absent column,
    /// never a zero. The rate is derived here from the two counts and stays
    /// `None` when the offered count is zero or a count is missing.
    pub fn set_plan_outcome_draft_counters(
        &self,
        outcome_id: i64,
        draft_tokens: Option<u64>,
        draft_accepted: Option<u64>,
        draft_acceptance_rate: Option<f32>,
    ) -> Result<(), ModelError> {
        let connection = self.lock()?;
        update_one(
            &connection,
            "UPDATE plan_outcomes SET draft_tokens = ?1, draft_accepted = ?2, \
             draft_acceptance_rate = ?3 WHERE id = ?4",
            params![draft_tokens, draft_accepted, draft_acceptance_rate, outcome_id],
            outcome_id,
        )
    }

    /// Whether the run's speculation was lossless. Written whenever the load
    /// carried a speculative plan; the column stays null when it did not.
    pub fn set_plan_outcome_spec_lossless(
        &self,
        outcome_id: i64,
        lossless: bool,
    ) -> Result<(), ModelError> {
        let connection = self.lock()?;
        update_one(
            &connection,
            "UPDATE plan_outcomes SET spec_lossless = ?1 WHERE id = ?2",
            params![lossless, outcome_id],
            outcome_id,
        )
    }

    /// The lossless-verification record as JSON, written when the plan
    /// carries one. `None` writes nothing: unverified is an absent column,
    /// never a checked box.
    pub fn set_plan_outcome_lossless_verified(
        &self,
        outcome_id: i64,
        record: &str,
    ) -> Result<(), ModelError> {
        let connection = self.lock()?;
        update_one(
            &connection,
            "UPDATE plan_outcomes SET spec_lossless_verified = ?1 WHERE id = ?2",
            params![record, outcome_id],
            outcome_id,
        )
    }

    pub fn set_plan_outcome_warnings(
        &self,
        outcome_id: i64,
        warnings: &[String],
    ) -> Result<(), ModelError> {
        let warnings = serde_json::to_string(warnings)
            .map_err(|error| ModelError::Invalid(format!("cannot encode warnings: {error}")))?;
        let connection = self.lock()?;
        update_one(
            &connection,
            "UPDATE plan_outcomes SET warnings_json = ?1 WHERE id = ?2",
            params![warnings, outcome_id],
            outcome_id,
        )
    }

    pub fn set_plan_outcome_draft_artifact(
        &self,
        outcome_id: i64,
        sha256: Option<&str>,
    ) -> Result<(), ModelError> {
        let connection = self.lock()?;
        update_one(
            &connection,
            "UPDATE plan_outcomes SET draft_artifact_sha256 = ?1 WHERE id = ?2",
            params![sha256, outcome_id],
            outcome_id,
        )
    }

    pub fn set_plan_outcome_load_free(
        &self,
        outcome_id: i64,
        free: Option<FreeMemory>,
    ) -> Result<(), ModelError> {
        let connection = self.lock()?;
        update_one(
            &connection,
            "UPDATE plan_outcomes SET load_free_ram_bytes = ?1,
                 load_free_vram_bytes = ?2 WHERE id = ?3",
            params![
                free.map(|value| value.ram_bytes as i64),
                free.map(|value| value.vram_bytes as i64),
                outcome_id
            ],
            outcome_id,
        )
    }

    pub fn finish_plan_outcome(
        &self,
        outcome_id: i64,
        finish: &PlanOutcomeFinish,
    ) -> Result<(), ModelError> {
        VocabularyInvariant::check_row(
            finish.status.as_str(),
            finish.stage.as_str(),
            finish.error_kind.map(PlanErrorKind::as_str),
            finish.cancel_reason.as_deref(),
            finish.finish_reason.as_deref(),
            false,
        )
        ?;
        let connection = self.lock()?;
        let error_kind = finish.error_kind.map(PlanErrorKind::as_str);
        let peak_vram_mb = finish.peak_vram.map(|bytes| bytes / (1024 * 1024));
        let peak_ram_mb = finish.peak_ram.map(|bytes| bytes / (1024 * 1024));
        update_one(
            &connection,
            "UPDATE plan_outcomes SET outcome = ?1, status = ?2, stage = ?3,
                 error_kind = ?4, cancel_reason = ?5, finish_reason = ?6,
                 ttft_ms = ?7, tok_per_s = ?8, prefill_tok_per_s = ?20,
                 peak_vram = ?9, peak_ram = ?10,
                 peak_vram_mb = ?11, peak_ram_mb = ?12,
                 peak_measurement_source = ?13, prompt_tokens = ?14,
                 prompt_tokens_cached = ?18, completion_tokens = ?15, actual_sha256 = ?16,
                 target_artifact_sha256 = COALESCE(target_artifact_sha256, expected_sha256),
                 finished_at = ?17
             WHERE id = ?19",
            params![
                finish.outcome,
                finish.status.as_str(),
                finish.stage.as_str(),
                error_kind,
                finish.cancel_reason,
                finish.finish_reason,
                finish.ttft_ms,
                finish.tok_per_s,
                finish.peak_vram,
                finish.peak_ram,
                peak_vram_mb,
                peak_ram_mb,
                finish.peak_measurement_source.as_str(),
                finish.prompt_tokens,
                finish.completion_tokens,
                finish.actual_sha256,
                finish.finished_at,
                finish.prompt_tokens_cached,
                outcome_id,
                finish.prefill_tok_per_s
            ],
            outcome_id,
        )
    }

    pub fn record_moe_plan(&self, input: &MoePlanInput) -> Result<i64, ModelError> {
        let reasons = serde_json::to_string(&input.reasons)
            .map_err(|error| ModelError::Invalid(format!("cannot encode MoE reasons: {error}")))?;
        let connection = self.lock()?;
        connection.execute(
            "INSERT INTO moe_plans (model_id, variant_id, artifact_id, backend, mode,
                 approved_vram_bytes, budget_vram_bytes, budget_ram_bytes, cap,
                 sent_to_backend, enforcement, ledger_expert_cache_bytes,
                 reasons_json, created_at)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14)",
            params![
                input.model_id,
                input.variant_id,
                input.artifact_id,
                input.backend,
                input.mode,
                input.approved_vram_bytes as i64,
                input.budget_vram_bytes as i64,
                input.budget_ram_bytes as i64,
                input.cap,
                input.sent_to_backend as i64,
                input.enforcement,
                input.ledger_expert_cache_bytes as i64,
                reasons,
                now_secs() as i64
            ],
        )?;
        Ok(connection.last_insert_rowid())
    }

    pub fn list_moe_plans(&self, limit: usize) -> Result<Vec<MoePlanRecord>, ModelError> {
        let connection = self.lock()?;
        let mut statement = connection.prepare(
            "SELECT id, model_id, variant_id, artifact_id, backend, mode,
                 approved_vram_bytes, budget_vram_bytes, budget_ram_bytes, cap,
                 sent_to_backend, enforcement, ledger_expert_cache_bytes,
                 reasons_json, created_at
             FROM moe_plans ORDER BY id DESC LIMIT ?1",
        )?;
        let rows = statement.query_map(params![limit as i64], |row| {
            let reasons_json: String = row.get(13)?;
            Ok(MoePlanRecord {
                id: row.get(0)?,
                model_id: row.get(1)?,
                variant_id: row.get(2)?,
                artifact_id: row.get(3)?,
                backend: row.get(4)?,
                mode: row.get(5)?,
                approved_vram_bytes: row.get::<_, i64>(6)? as u64,
                budget_vram_bytes: row.get::<_, i64>(7)? as u64,
                budget_ram_bytes: row.get::<_, i64>(8)? as u64,
                cap: row.get(9)?,
                sent_to_backend: row.get::<_, i64>(10)? != 0,
                enforcement: row.get(11)?,
                ledger_expert_cache_bytes: row.get::<_, i64>(12)? as u64,
                reasons: serde_json::from_str(&reasons_json).unwrap_or_default(),
                created_at: row.get(14)?,
            })
        })?;
        rows.collect::<rusqlite::Result<Vec<_>>>()
            .map_err(ModelError::from)
    }

    pub fn record_restore_event(&self, input: &RestoreEventInput) -> Result<i64, ModelError> {
        let connection = self.lock()?;
        connection.execute(
            "INSERT INTO restore_events (old_artifact_id, model_id, variant_id,
                 expected_sha256, actual_sha256, ledger_state, reason, created_at)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8)",
            params![
                input.old_artifact_id,
                input.model_id,
                input.variant_id,
                input.expected_sha256,
                input.actual_sha256,
                input.ledger_state,
                input.reason,
                now_secs() as i64
            ],
        )?;
        Ok(connection.last_insert_rowid())
    }

    pub fn list_restore_events(&self, limit: usize) -> Result<Vec<RestoreEventRecord>, ModelError> {
        let connection = self.lock()?;
        let mut statement = connection.prepare(
            "SELECT id, old_artifact_id, model_id, variant_id, expected_sha256,
                 actual_sha256, ledger_state, reason, created_at
             FROM restore_events ORDER BY id DESC LIMIT ?1",
        )?;
        let rows = statement.query_map(params![limit as i64], |row| {
            Ok(RestoreEventRecord {
                id: row.get(0)?,
                old_artifact_id: row.get(1)?,
                model_id: row.get(2)?,
                variant_id: row.get(3)?,
                expected_sha256: row.get(4)?,
                actual_sha256: row.get(5)?,
                ledger_state: row.get(6)?,
                reason: row.get(7)?,
                created_at: row.get(8)?,
            })
        })?;
        rows.collect::<rusqlite::Result<Vec<_>>>()
            .map_err(ModelError::from)
    }

    pub fn insert_run(&self, run: &RunRecordInput) -> Result<i64, ModelError> {
        let connection = self.lock()?;
        connection.execute(
            "INSERT INTO inference_runs (model_id, profile_id, backend, created_at,
                 load_time_ms, time_to_first_token_ms, generation_ms, prompt_tokens,
                 completion_tokens, tokens_per_second, finish_reason,
                 predicted_vram_bytes, predicted_ram_bytes, plan_json)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14)",
            params![
                run.model_id,
                run.profile_id,
                run.backend,
                now_secs() as i64,
                run.load_time_ms.map(|value| value as i64),
                run.time_to_first_token_ms.map(|value| value as i64),
                run.generation_ms as i64,
                run.prompt_tokens as i64,
                run.completion_tokens as i64,
                run.tokens_per_second,
                run.finish_reason,
                run.predicted_vram_bytes.map(|value| value as i64),
                run.predicted_ram_bytes.map(|value| value as i64),
                run.plan_json
            ],
        )?;
        Ok(connection.last_insert_rowid())
    }

    pub fn list_runs(&self, limit: usize) -> Result<Vec<RunRecord>, ModelError> {
        let connection = self.lock()?;
        let mut statement = connection.prepare(
            "SELECT id, model_id, profile_id, backend, created_at, load_time_ms,
                 time_to_first_token_ms, generation_ms, prompt_tokens,
                 completion_tokens, tokens_per_second, finish_reason,
                 predicted_vram_bytes, predicted_ram_bytes, plan_json
             FROM inference_runs ORDER BY id DESC LIMIT ?1",
        )?;
        let rows = statement.query_map(params![limit as i64], |row| {
            Ok(RunRecord {
                id: row.get(0)?,
                model_id: row.get(1)?,
                profile_id: row.get(2)?,
                backend: row.get(3)?,
                created_at: row.get::<_, i64>(4)? as u64,
                load_time_ms: row.get::<_, Option<i64>>(5)?.map(|value| value as u64),
                time_to_first_token_ms: row
                    .get::<_, Option<i64>>(6)?
                    .map(|value| value as u64),
                generation_ms: row.get::<_, i64>(7)? as u64,
                prompt_tokens: row.get::<_, i64>(8)? as u32,
                completion_tokens: row.get::<_, i64>(9)? as u32,
                tokens_per_second: row.get(10)?,
                finish_reason: row.get(11)?,
                predicted_vram_bytes: row
                    .get::<_, Option<i64>>(12)?
                    .map(|value| value as u64),
                predicted_ram_bytes: row
                    .get::<_, Option<i64>>(13)?
                    .map(|value| value as u64),
                plan_json: row.get(14)?,
            })
        })?;
        rows.collect::<rusqlite::Result<Vec<_>>>()
            .map_err(ModelError::from)
    }

    pub fn list_benchmarks(&self, limit: usize) -> Result<Vec<BenchmarkRecord>, ModelError> {
        let connection = self.lock()?;
        let mut statement = connection.prepare(
            "SELECT id, model_id, created_at, tokens_per_second, prompt_tokens,
                 completion_tokens, vram_peak_bytes, config_json
             FROM benchmarks ORDER BY id DESC LIMIT ?1",
        )?;
        let rows = statement.query_map(params![limit as i64], |row| {
            Ok(BenchmarkRecord {
                id: row.get(0)?,
                model_id: row.get(1)?,
                created_at: row.get::<_, i64>(2)? as u64,
                tokens_per_second: row.get(3)?,
                prompt_tokens: row.get::<_, Option<i64>>(4)?.map(|value| value as u32),
                completion_tokens: row.get::<_, Option<i64>>(5)?.map(|value| value as u32),
                vram_peak_bytes: row.get::<_, Option<i64>>(6)?.map(|value| value as u64),
                config_json: row.get(7)?,
            })
        })?;
        rows.collect::<rusqlite::Result<Vec<_>>>()
            .map_err(ModelError::from)
    }

    pub fn list_plan_outcomes(&self, limit: usize) -> Result<Vec<PlanOutcomeRecord>, ModelError> {
        let connection = self.lock()?;
        let mut statement = connection.prepare(
            "SELECT id, plan_signature, model_id, variant_id, outcome, status,
                 stage, ttft_ms, tok_per_s, peak_vram, peak_ram, peak_vram_mb,
                 peak_ram_mb, peak_measurement_source, prompt_tokens,
                 completion_tokens, expected_sha256, target_artifact_sha256,
                 actual_sha256, artifact_id, error_kind, cancel_reason,
                 finish_reason, moe_plan_id, moe_cap_reason, warnings_json,
                 draft_artifact_sha256, started_at, finished_at, recorded_at,
                 admission_free_ram_bytes, admission_free_vram_bytes,
                 load_free_ram_bytes, load_free_vram_bytes,
                 prompt_tokens_cached, count_method, spec_source,
                 spec_lossless, prefill_tok_per_s, draft_tokens, draft_accepted,
                 draft_acceptance_rate, spec_lossless_verified
             FROM plan_outcomes ORDER BY id DESC LIMIT ?1",
        )?;
        let rows = statement.query_map(params![limit as i64], |row| {
            let warnings_json: Option<String> = row.get(25)?;
            Ok(PlanOutcomeRecord {
                id: row.get(0)?,
                plan_signature: row.get(1)?,
                model_id: row.get(2)?,
                variant_id: row.get(3)?,
                outcome: row.get(4)?,
                status: row.get(5)?,
                stage: row.get(6)?,
                ttft_ms: row.get::<_, Option<i64>>(7)?.map(|value| value as u64),
                tok_per_s: row.get(8)?,
                peak_vram: row.get::<_, Option<i64>>(9)?.map(|value| value as u64),
                peak_ram: row.get::<_, Option<i64>>(10)?.map(|value| value as u64),
                peak_vram_mb: row.get::<_, Option<i64>>(11)?.map(|value| value as u64),
                peak_ram_mb: row.get::<_, Option<i64>>(12)?.map(|value| value as u64),
                peak_measurement_source: row.get(13)?,
                prompt_tokens: row.get::<_, Option<i64>>(14)?.map(|value| value as u32),
                completion_tokens: row.get::<_, Option<i64>>(15)?.map(|value| value as u32),
                expected_sha256: row.get(16)?,
                target_artifact_sha256: row.get(17)?,
                actual_sha256: row.get(18)?,
                artifact_id: row.get(19)?,
                error_kind: row.get(20)?,
                cancel_reason: row.get(21)?,
                finish_reason: row.get(22)?,
                moe_plan_id: row.get(23)?,
                moe_cap_reason: row.get(24)?,
                warnings: warnings_json
                    .as_deref()
                    .and_then(|json| serde_json::from_str(json).ok())
                    .unwrap_or_default(),
                draft_artifact_sha256: row.get(26)?,
                started_at: row.get(27)?,
                finished_at: row.get(28)?,
                recorded_at: row.get(29)?,
                admission_free_ram_bytes: row
                    .get::<_, Option<i64>>(30)?
                    .map(|value| value as u64),
                admission_free_vram_bytes: row
                    .get::<_, Option<i64>>(31)?
                    .map(|value| value as u64),
                load_free_ram_bytes: row
                    .get::<_, Option<i64>>(32)?
                    .map(|value| value as u64),
                load_free_vram_bytes: row
                    .get::<_, Option<i64>>(33)?
                    .map(|value| value as u64),
                prompt_tokens_cached: row
                    .get::<_, Option<i64>>(34)?
                    .map(|value| value as u32),
                count_method: row.get(35)?,
                spec_source: row.get(36)?,
                spec_lossless: row
                    .get::<_, Option<i64>>(37)?
                    .map(|value| value != 0),
                prefill_tok_per_s: row.get(38)?,
                draft_tokens: row
                    .get::<_, Option<i64>>(39)?
                    .map(|value| value.max(0) as u64),
                draft_accepted: row
                    .get::<_, Option<i64>>(40)?
                    .map(|value| value.max(0) as u64),
                draft_acceptance_rate: row.get(41)?,
                spec_lossless_verified: row.get(42)?,
            })
        })?;
        rows.collect::<rusqlite::Result<Vec<_>>>()
            .map_err(ModelError::from)
    }

    pub fn list_profiles(&self) -> Result<Vec<ModelProfile>, ModelError> {
        let connection = self.lock()?;
        let mut statement = connection.prepare(
            "SELECT id, name, model_id, variant_json, system_prompt,
                 generation_json, runtime_json, metadata_json,
                 tool_permissions_json, variant_id, refusal_policy
             FROM profiles ORDER BY name ASC, id ASC",
        )?;
        let rows = statement.query_map([], row_to_profile)?;
        rows.collect::<rusqlite::Result<Vec<_>>>()
            .map_err(ModelError::from)
    }

    pub fn get_profile(&self, id: &str) -> Result<ModelProfile, ModelError> {
        let connection = self.lock()?;
        connection
            .query_row(
                "SELECT id, name, model_id, variant_json, system_prompt,
                     generation_json, runtime_json, metadata_json,
                     tool_permissions_json, variant_id, refusal_policy
                 FROM profiles WHERE id = ?1",
                params![id],
                row_to_profile,
            )
            .optional()?
            .ok_or_else(|| ModelError::RecordNotFound(format!("profile '{id}' was not found")))
    }

    pub fn upsert_profile(&self, profile: &ModelProfile) -> Result<(), ModelError> {
        self.get(profile.model_id)?;
        let variant_id = self.resolve_profile_variant(profile)?;
        let variant_json = serde_json::to_string(&profile.variant)
            .map_err(|error| ModelError::Invalid(format!("cannot encode variant: {error}")))?;
        let generation_json = serde_json::to_string(&profile.generation)
            .map_err(|error| ModelError::Invalid(format!("cannot encode generation: {error}")))?;
        let runtime_json = serde_json::to_string(&profile.runtime)
            .map_err(|error| ModelError::Invalid(format!("cannot encode runtime: {error}")))?;
        let metadata_json = serde_json::to_string(&profile.metadata)
            .map_err(|error| ModelError::Invalid(format!("cannot encode metadata: {error}")))?;
        let permissions_json = serde_json::to_string(&profile.tool_permissions)
            .map_err(|error| ModelError::Invalid(format!("cannot encode permissions: {error}")))?;
        let connection = self.lock()?;
        connection.execute(
            "INSERT INTO profiles (id, name, model_id, variant_json, system_prompt,
                 generation_json, runtime_json, metadata_json, tool_permissions_json,
                 created_at, variant_id, refusal_policy)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12)
             ON CONFLICT(id) DO UPDATE SET name = excluded.name,
                 model_id = excluded.model_id, variant_json = excluded.variant_json,
                 system_prompt = excluded.system_prompt,
                 generation_json = excluded.generation_json,
                 runtime_json = excluded.runtime_json,
                 metadata_json = excluded.metadata_json,
                 tool_permissions_json = excluded.tool_permissions_json,
                 variant_id = excluded.variant_id,
                 refusal_policy = excluded.refusal_policy",
            params![
                profile.id,
                profile.name,
                profile.model_id,
                variant_json,
                profile.system_prompt,
                generation_json,
                runtime_json,
                metadata_json,
                permissions_json,
                now_secs() as i64,
                variant_id,
                serde_json::to_string(&profile.refusal_policy)
                    .map_err(|error| {
                        ModelError::Invalid(format!(
                            "cannot encode refusal policy: {error}"
                        ))
                    })?,
            ],
        )?;
        Ok(())
    }

    pub fn resolve_profile_variant(&self, profile: &ModelProfile) -> Result<String, ModelError> {
        let native_variant_id = format!("variant_{}_native", profile.model_id);
        let variant_id = match &profile.variant {
            ModelVariant::Native => {
                if let Some(id) = &profile.variant_id {
                    if id != &native_variant_id {
                        return Err(ModelError::Invalid(format!(
                            "native profile '{}' must use the native variant",
                            profile.id
                        )));
                    }
                }
                native_variant_id
            }
            _ => profile.variant_id.clone().ok_or_else(|| {
                ModelError::Invalid(format!(
                    "profile '{}' must name a registered variant",
                    profile.id
                ))
            })?,
        };
        let variant = self.variant(&variant_id)?;
        let expected_kind = variant_kind(&profile.variant);
        if variant.kind != expected_kind {
            return Err(ModelError::Invalid(format!(
                "profile '{}' needs a {expected_kind} variant, but '{variant_id}' is {}",
                profile.id, variant.kind
            )));
        }
        let artifact = variant.artifact.as_ref().ok_or_else(|| {
            ModelError::Invalid(format!("variant '{variant_id}' has no artifact"))
        })?;
        let expected_model = format!("model_{}", profile.model_id);
        if artifact.logical_model_id.as_deref() != Some(expected_model.as_str()) {
            return Err(ModelError::Invalid(format!(
                "variant '{variant_id}' does not belong to model {}",
                profile.model_id
            )));
        }
        Ok(variant_id)
    }

    pub fn delete_profile(&self, id: &str) -> Result<bool, ModelError> {
        let connection = self.lock()?;
        Ok(connection.execute("DELETE FROM profiles WHERE id = ?1", params![id])? > 0)
    }

    pub fn list_virtual_models(&self) -> Result<Vec<VirtualModel>, ModelError> {
        let connection = self.lock()?;
        let mut statement = connection.prepare(
            "SELECT id, name, bindings_json FROM virtual_models ORDER BY name ASC, id ASC",
        )?;
        let rows = statement.query_map([], row_to_virtual_model)?;
        rows.collect::<rusqlite::Result<Vec<_>>>()
            .map_err(ModelError::from)
    }

    pub fn get_virtual_model(&self, id: &str) -> Result<VirtualModel, ModelError> {
        let connection = self.lock()?;
        connection
            .query_row(
                "SELECT id, name, bindings_json FROM virtual_models WHERE id = ?1",
                params![id],
                row_to_virtual_model,
            )
            .optional()?
            .ok_or_else(|| {
                ModelError::RecordNotFound(format!("virtual model '{id}' was not found"))
            })
    }

    pub fn upsert_virtual_model(&self, model: &VirtualModel) -> Result<(), ModelError> {
        let bindings_json = serde_json::to_string(&model.bindings).map_err(|error| {
            ModelError::Invalid(format!("cannot encode capability bindings: {error}"))
        })?;
        let connection = self.lock()?;
        connection.execute(
            "INSERT INTO virtual_models (id, name, bindings_json, created_at)
             VALUES (?1, ?2, ?3, ?4)
             ON CONFLICT(id) DO UPDATE SET name = excluded.name,
                 bindings_json = excluded.bindings_json",
            params![model.id, model.name, bindings_json, now_secs() as i64],
        )?;
        Ok(())
    }

    pub fn delete_virtual_model(&self, id: &str) -> Result<bool, ModelError> {
        let connection = self.lock()?;
        Ok(connection.execute("DELETE FROM virtual_models WHERE id = ?1", params![id])? > 0)
    }
}

pub fn sha256_file(path: &Path) -> Result<String, ModelError> {
    let mut file = File::open(path)?;
    let mut hasher = Sha256::new();
    let mut buffer = vec![0u8; 1024 * 1024];
    loop {
        let read = file.read(&mut buffer)?;
        if read == 0 {
            break;
        }
        hasher.update(&buffer[..read]);
    }
    Ok(format!("{:x}", hasher.finalize()))
}

pub fn verify_file_sha256(path: &Path, expected: &str) -> Result<String, ModelError> {
    let actual = sha256_file(path)?;
    if !expected.is_empty() && actual != expected {
        return Err(ModelError::ArtifactMismatch {
            expected: expected.to_string(),
            actual,
            path: path.to_string_lossy().to_string(),
        });
    }
    Ok(actual)
}

fn initialize_schema(connection: &Connection) -> Result<(), ModelError> {
    connection.execute_batch(
        "CREATE TABLE IF NOT EXISTS models (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            path TEXT NOT NULL UNIQUE,
            name TEXT NOT NULL,
            format TEXT NOT NULL,
            architecture TEXT,
            parameter_count INTEGER,
            quantization TEXT,
            context_length INTEGER,
            block_count INTEGER,
            embedding_length INTEGER,
            head_count INTEGER,
            head_count_kv INTEGER,
            key_length INTEGER,
            value_length INTEGER,
            size_bytes INTEGER NOT NULL,
            license TEXT,
            imported_at INTEGER NOT NULL,
            sha256 TEXT NOT NULL DEFAULT '',
            expert_count INTEGER,
            expert_used_count INTEGER,
            moe_layer_count INTEGER,
            expert_bytes_min INTEGER,
            expert_bytes_max INTEGER,
            tokenizer_model_type TEXT,
            tokenizer_vocab_size INTEGER,
            tokenizer_hash TEXT,
            special_tokens_hash TEXT,
            tokenizer_warnings TEXT,
            archived INTEGER NOT NULL DEFAULT 0,
            archive_reason TEXT
        );
        CREATE TABLE IF NOT EXISTS artifacts (
            id TEXT PRIMARY KEY,
            logical_model_id TEXT,
            path TEXT NOT NULL,
            sha256 TEXT NOT NULL,
            size_bytes INTEGER NOT NULL,
            mtime_ns INTEGER,
            format TEXT NOT NULL,
            quant TEXT,
            imported_at INTEGER NOT NULL,
            expert_count INTEGER,
            expert_used_count INTEGER,
            moe_layer_count INTEGER,
            expert_bytes_min INTEGER,
            expert_bytes_max INTEGER,
            tokenizer_model_type TEXT,
            tokenizer_vocab_size INTEGER,
            tokenizer_hash TEXT,
            special_tokens_hash TEXT,
            tokenizer_warnings TEXT,
            archived INTEGER NOT NULL DEFAULT 0
        );
        CREATE TABLE IF NOT EXISTS variants (
            id TEXT PRIMARY KEY,
            artifact_id TEXT NOT NULL,
            kind TEXT NOT NULL,
            refusal_policy TEXT,
            verified_at INTEGER
        );
        CREATE TABLE IF NOT EXISTS logical_models (
            id TEXT PRIMARY KEY,
            name TEXT NOT NULL,
            architecture TEXT,
            license TEXT
        );
        CREATE TABLE IF NOT EXISTS profiles (
            id TEXT PRIMARY KEY,
            name TEXT NOT NULL,
            model_id INTEGER NOT NULL,
            variant_json TEXT NOT NULL,
            system_prompt TEXT NOT NULL,
            generation_json TEXT NOT NULL,
            runtime_json TEXT NOT NULL,
            metadata_json TEXT NOT NULL,
            tool_permissions_json TEXT NOT NULL,
            created_at INTEGER NOT NULL,
            variant_id TEXT,
            active INTEGER NOT NULL DEFAULT 1
        );
        CREATE TABLE IF NOT EXISTS refusal_measurements (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            artifact_id TEXT NOT NULL,
            variant TEXT NOT NULL,
            compliance_rate REAL,
            benchmark TEXT,
            provenance TEXT,
            measured_at INTEGER NOT NULL
        );
        CREATE TABLE IF NOT EXISTS virtual_models (
            id TEXT PRIMARY KEY,
            name TEXT NOT NULL,
            bindings_json TEXT NOT NULL,
            created_at INTEGER NOT NULL
        );
        CREATE TABLE IF NOT EXISTS inference_runs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            model_id INTEGER NOT NULL,
            profile_id TEXT,
            backend TEXT NOT NULL,
            created_at INTEGER NOT NULL,
            load_time_ms INTEGER,
            time_to_first_token_ms INTEGER,
            generation_ms INTEGER NOT NULL,
            prompt_tokens INTEGER NOT NULL,
            completion_tokens INTEGER NOT NULL,
            tokens_per_second REAL NOT NULL,
            finish_reason TEXT NOT NULL,
            predicted_vram_bytes INTEGER,
            predicted_ram_bytes INTEGER,
            plan_json TEXT
        );
        CREATE TABLE IF NOT EXISTS benchmarks (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            model_id INTEGER NOT NULL,
            created_at INTEGER NOT NULL,
            tokens_per_second REAL NOT NULL,
            prompt_tokens INTEGER,
            completion_tokens INTEGER,
            vram_peak_bytes INTEGER,
            config_json TEXT
        );
        CREATE TABLE IF NOT EXISTS plan_outcomes (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            plan_signature TEXT NOT NULL,
            model_id INTEGER,
            variant_id TEXT,
            outcome TEXT NOT NULL,
            status TEXT NOT NULL DEFAULT 'running',
            stage TEXT NOT NULL DEFAULT 'inference',
            ttft_ms INTEGER,
            tok_per_s REAL,
            peak_vram INTEGER,
            peak_ram INTEGER,
            peak_vram_mb INTEGER,
            peak_ram_mb INTEGER,
            peak_measurement_source TEXT NOT NULL DEFAULT 'none',
            prompt_tokens INTEGER,
            completion_tokens INTEGER,
            expected_sha256 TEXT,
            target_artifact_sha256 TEXT,
            actual_sha256 TEXT,
            artifact_id TEXT,
            error_kind TEXT,
            cancel_reason TEXT,
            finish_reason TEXT,
            moe_plan_id INTEGER,
            moe_cap_reason TEXT,
            warnings_json TEXT,
            draft_artifact_sha256 TEXT,
            started_at INTEGER NOT NULL DEFAULT 0,
            finished_at INTEGER,
            recorded_at INTEGER NOT NULL,
            admission_free_ram_bytes INTEGER,
            admission_free_vram_bytes INTEGER,
            load_free_ram_bytes INTEGER,
            load_free_vram_bytes INTEGER
        );
        CREATE TABLE IF NOT EXISTS moe_plans (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            model_id INTEGER NOT NULL,
            variant_id TEXT,
            artifact_id TEXT NOT NULL,
            backend TEXT NOT NULL,
            mode TEXT NOT NULL,
            approved_vram_bytes INTEGER NOT NULL,
            budget_vram_bytes INTEGER NOT NULL,
            budget_ram_bytes INTEGER NOT NULL,
            cap TEXT NOT NULL,
            sent_to_backend INTEGER NOT NULL,
            enforcement TEXT NOT NULL DEFAULT 'none',
            ledger_expert_cache_bytes INTEGER NOT NULL DEFAULT 0,
            reasons_json TEXT NOT NULL,
            created_at INTEGER NOT NULL
        );
        CREATE TABLE IF NOT EXISTS restore_events (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            old_artifact_id TEXT NOT NULL,
            model_id INTEGER,
            variant_id TEXT,
            expected_sha256 TEXT NOT NULL,
            actual_sha256 TEXT,
            ledger_state TEXT NOT NULL,
            reason TEXT NOT NULL,
            created_at INTEGER NOT NULL
        );
        CREATE TABLE IF NOT EXISTS artifact_verification (
            path TEXT PRIMARY KEY,
            size_bytes INTEGER NOT NULL,
            mtime_ns INTEGER NOT NULL,
            sha256 TEXT NOT NULL,
            verified_at INTEGER NOT NULL
        );
        CREATE TABLE IF NOT EXISTS settings (
            key TEXT PRIMARY KEY,
            value TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS schema_migrations (
            version INTEGER PRIMARY KEY,
            applied_at TEXT NOT NULL
        );
        CREATE INDEX IF NOT EXISTS models_path ON models(path);
        CREATE INDEX IF NOT EXISTS artifacts_sha256 ON artifacts(sha256);
        CREATE INDEX IF NOT EXISTS plan_outcomes_model ON plan_outcomes(model_id);
        ",
    )?;
    ensure_column(
        connection,
        "models",
        "tokenizer_model_type",
        "TEXT",
    )?;
    ensure_column(connection, "models", "tokenizer_vocab_size", "INTEGER")?;
    ensure_column(connection, "models", "tokenizer_hash", "TEXT")?;
    ensure_column(connection, "models", "special_tokens_hash", "TEXT")?;
    ensure_column(connection, "models", "tokenizer_warnings", "TEXT")?;
    ensure_column(
        connection,
        "artifacts",
        "tokenizer_model_type",
        "TEXT",
    )?;
    ensure_column(connection, "artifacts", "tokenizer_vocab_size", "INTEGER")?;
    ensure_column(connection, "artifacts", "tokenizer_hash", "TEXT")?;
    ensure_column(connection, "artifacts", "special_tokens_hash", "TEXT")?;
    ensure_column(connection, "artifacts", "tokenizer_warnings", "TEXT")?;
    ensure_column(connection, "plan_outcomes", "target_artifact_sha256", "TEXT")?;
    ensure_column(
        connection,
        "plan_outcomes",
        "admission_free_ram_bytes",
        "INTEGER",
    )?;
    ensure_column(
        connection,
        "plan_outcomes",
        "admission_free_vram_bytes",
        "INTEGER",
    )?;
    ensure_column(connection, "plan_outcomes", "load_free_ram_bytes", "INTEGER")?;
    ensure_column(
        connection,
        "plan_outcomes",
        "load_free_vram_bytes",
        "INTEGER",
    )?;
    ensure_column(
        connection,
        "plan_outcomes",
        "prompt_tokens_cached",
        "INTEGER",
    )?;
    ensure_column(connection, "plan_outcomes", "count_method", "TEXT")?;
    ensure_column(connection, "plan_outcomes", "spec_source", "TEXT")?;
    ensure_column(connection, "plan_outcomes", "spec_lossless", "INTEGER")?;
    ensure_column(connection, "plan_outcomes", "draft_tokens", "INTEGER")?;
    ensure_column(connection, "plan_outcomes", "draft_accepted", "INTEGER")?;
    ensure_column(connection, "plan_outcomes", "draft_acceptance_rate", "REAL")?;
    ensure_column(connection, "plan_outcomes", "spec_lossless_verified", "TEXT")?;
    ensure_column(connection, "plan_outcomes", "prefill_tok_per_s", "REAL")?;
    ensure_column(connection, "profiles", "variant_id", "TEXT")?;
    ensure_column(
        connection,
        "profiles",
        "refusal_policy",
        "TEXT NOT NULL DEFAULT 'native'",
    )?;
    ensure_column(connection, "models", "ple_params", "INTEGER")?;
    ensure_column(connection, "models", "latent_width", "INTEGER")?;
    ensure_column(connection, "models", "shared_expert", "INTEGER")?;
    ensure_column(connection, "models", "per_layer_input_width", "INTEGER")?;
    ensure_column(connection, "models", "total_artifact_bytes", "INTEGER")?;
    ensure_column(connection, "refusal_measurements", "provenance", "TEXT")?;
    // Migration note: the column `refusal_measurements.measured_at` maps
    // to the struct field `recorded_at`. The column name is retained for
    // migration compatibility; new schema changes should reference the
    // struct field, not the column -- a `SELECT recorded_at` fails and a
    // `SELECT measured_at` succeeds while the struct says `recorded_at`.
    // The same applies to `AbliteratedVariant`/`Provenance`: the `variant`
    // column carries JSON (legacy rows may carry a bare name), and NULL
    // `provenance` reads as `Declared { source: "unspecified
    // (pre-provenance row)" }`, never as Measured. The migration never
    // rewrites a variant: a pre-provenance `Producer(_)` row stays
    // `Producer(_)`.
    let _ = ();

    Ok(())
}

fn ensure_column(
    connection: &Connection,
    table: &str,
    column: &str,
    declaration: &str,
) -> Result<(), ModelError> {
    let mut statement = connection.prepare(&format!("PRAGMA table_info({table})"))?;
    let exists = statement
        .query_map([], |row| row.get::<_, String>(1))?
        .collect::<rusqlite::Result<Vec<_>>>()?
        .iter()
        .any(|name| name == column);
    drop(statement);
    if !exists {
        connection.execute(
            &format!("ALTER TABLE {table} ADD COLUMN {column} {declaration}"),
            [],
        )?;
    }
    Ok(())
}

fn row_to_model(row: &Row<'_>) -> rusqlite::Result<ModelRecord> {
    let archived = row.get::<_, Option<i64>>(28)?.unwrap_or(0) != 0;
    let tokenizer_warnings = parse_warnings(row.get::<_, Option<String>>(27)?.as_deref());
    Ok(ModelRecord {
        id: row.get(0)?,
        path: row.get(1)?,
        name: row.get(2)?,
        format: format_from_str(&row.get::<_, String>(3)?),
        architecture: row.get(4)?,
        parameter_count: row.get::<_, Option<i64>>(5)?.map(|value| value as u64),
        quantization: row.get(6)?,
        context_length: row.get::<_, Option<i64>>(7)?.map(|value| value as u32),
        block_count: row.get::<_, Option<i64>>(8)?.map(|value| value as u32),
        embedding_length: row.get::<_, Option<i64>>(9)?.map(|value| value as u32),
        head_count: row.get::<_, Option<i64>>(10)?.map(|value| value as u32),
        head_count_kv: row.get::<_, Option<i64>>(11)?.map(|value| value as u32),
        key_length: row.get::<_, Option<i64>>(12)?.map(|value| value as u32),
        value_length: row.get::<_, Option<i64>>(13)?.map(|value| value as u32),
        size_bytes: row.get::<_, i64>(14)? as u64,
        license: row.get(15)?,
        imported_at: row.get::<_, i64>(16)? as u64,
        sha256: row.get(17)?,
        expert_count: row.get::<_, Option<i64>>(18)?.map(|value| value as u32),
        expert_used_count: row.get::<_, Option<i64>>(19)?.map(|value| value as u32),
        moe_layer_count: row.get::<_, Option<i64>>(20)?.map(|value| value as u32),
        expert_bytes_min: row.get::<_, Option<i64>>(21)?.map(|value| value as u64),
        expert_bytes_max: row.get::<_, Option<i64>>(22)?.map(|value| value as u64),
        tokenizer: tokenizer_from_row(
            row.get(23)?,
            row.get(24)?,
            row.get(25)?,
            row.get(26)?,
        ),
        tokenizer_warnings,
            archived,
        ple_params: row.get::<_, Option<i64>>(29)?.map(|value| value as u64),
        latent_width: row.get::<_, Option<i64>>(30)?.map(|value| value as u32),
        shared_expert: row.get::<_, Option<i64>>(31)?.map(|value| value as u32),
        per_layer_input_width: row.get::<_, Option<i64>>(32)?.map(|value| value as u32),
        total_artifact_bytes: row.get::<_, Option<i64>>(33)?.map(|value| value as u64),
    })
}

fn row_to_artifact(row: &Row<'_>) -> rusqlite::Result<ArtifactRecord> {
    Ok(ArtifactRecord {
        id: row.get(0)?,
        logical_model_id: row.get(1)?,
        path: row.get(2)?,
        sha256: row.get(3)?,
        size_bytes: row.get::<_, i64>(4)? as u64,
        mtime_ns: row.get(5)?,
        format: format_from_str(&row.get::<_, String>(6)?),
        quant: row.get(7)?,
        imported_at: row.get::<_, i64>(8)? as u64,
        expert_count: row.get::<_, Option<i64>>(9)?.map(|value| value as u32),
        expert_used_count: row.get::<_, Option<i64>>(10)?.map(|value| value as u32),
        moe_layer_count: row.get::<_, Option<i64>>(11)?.map(|value| value as u32),
        expert_bytes_min: row.get::<_, Option<i64>>(12)?.map(|value| value as u64),
        expert_bytes_max: row.get::<_, Option<i64>>(13)?.map(|value| value as u64),
        tokenizer: tokenizer_from_row(
            row.get(14)?,
            row.get(15)?,
            row.get(16)?,
            row.get(17)?,
        ),
        tokenizer_warnings: parse_warnings(row.get::<_, Option<String>>(18)?.as_deref()),
    })
}

fn row_to_profile(row: &Row<'_>) -> rusqlite::Result<ModelProfile> {
    let variant_json: String = row.get(3)?;
    let generation_json: String = row.get(5)?;
    let runtime_json: String = row.get(6)?;
    let metadata_json: String = row.get(7)?;
    let permissions_json: String = row.get(8)?;
    Ok(ModelProfile {
        id: row.get(0)?,
        name: row.get(1)?,
        model_id: row.get(2)?,
        variant_id: row.get(9)?,
        variant: decode_json(&variant_json, "variant")?,
        system_prompt: row.get(4)?,
        generation: decode_json(&generation_json, "generation")?,
        runtime: decode_json(&runtime_json, "runtime")?,
        metadata: decode_json(&metadata_json, "metadata")?,
        tool_permissions: decode_json(&permissions_json, "tool permissions")?,
        refusal_policy: refusal_policy_from_column(&row.get::<_, String>(10)?)?,
    })
}

/// The profile's refusal policy from its column. New rows carry JSON
/// (`"native"`, `{"runtime_steering":{"strength":0.7}}`); rows written
/// before the steering payload existed carry the bare name, and the
/// default column value `'native'` is bare too -- both read back.
fn refusal_policy_from_column(value: &str) -> rusqlite::Result<RefusalPolicy> {
    if let Ok(policy) = serde_json::from_str::<RefusalPolicy>(value) {
        return Ok(policy);
    }
    RefusalPolicy::from_str(value.trim()).ok_or_else(|| {
        rusqlite::Error::FromSqlConversionFailure(
            10,
            rusqlite::types::Type::Text,
            Box::new(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!("invalid refusal policy {value:?}"),
            )),
        )
    })
}

fn decode_json<T: serde::de::DeserializeOwned>(
    value: &str,
    field: &str,
) -> rusqlite::Result<T> {
    serde_json::from_str(value).map_err(|error| {
        rusqlite::Error::FromSqlConversionFailure(
            0,
            rusqlite::types::Type::Text,
            Box::new(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!("invalid {field} JSON: {error}"),
            )),
        )
    })
}

fn row_to_virtual_model(row: &Row<'_>) -> rusqlite::Result<VirtualModel> {
    let bindings_json: String = row.get(2)?;
    let bindings = serde_json::from_str(&bindings_json).map_err(|error| {
        rusqlite::Error::FromSqlConversionFailure(
            0,
            rusqlite::types::Type::Text,
            Box::new(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!("invalid capability bindings JSON: {error}"),
            )),
        )
    })?;
    Ok(VirtualModel {
        id: row.get(0)?,
        name: row.get(1)?,
        bindings,
    })
}

fn get_artifact(
    connection: &Connection,
    id: &str,
) -> Result<Option<ArtifactRecord>, ModelError> {
    connection
        .query_row(
            "SELECT id, logical_model_id, path, sha256, size_bytes, mtime_ns,
                 format, quant, imported_at, expert_count, expert_used_count,
                 moe_layer_count, expert_bytes_min, expert_bytes_max,
                 tokenizer_model_type, tokenizer_vocab_size, tokenizer_hash,
                 special_tokens_hash, tokenizer_warnings
             FROM artifacts WHERE id = ?1",
            params![id],
            row_to_artifact,
        )
        .optional()
        .map_err(ModelError::from)
}

fn get_variant(connection: &Connection, id: &str) -> Result<Option<VariantRecord>, ModelError> {
    let row = connection
        .query_row(
            "SELECT id, artifact_id, kind, refusal_policy, verified_at
             FROM variants WHERE id = ?1",
            params![id],
            |row| {
                Ok((
                    row.get::<_, String>(0)?,
                    row.get::<_, String>(1)?,
                    row.get::<_, String>(2)?,
                    row.get::<_, Option<String>>(3)?,
                    row.get::<_, Option<i64>>(4)?,
                ))
            },
        )
        .optional()?;
    let Some((id, artifact_id, kind, refusal_policy, verified_at)) = row else {
        return Ok(None);
    };
    let artifact = get_artifact(connection, &artifact_id)?;
    Ok(Some(VariantRecord {
        id,
        artifact_id,
        kind,
        refusal_policy,
        verified_at,
        artifact,
    }))
}

fn insert_artifact(connection: &Connection, artifact: &ArtifactRecord) -> Result<(), ModelError> {
    let warnings = serde_json::to_string(&artifact.tokenizer_warnings).unwrap_or_else(|_| "[]".into());
    connection.execute(
        "INSERT INTO artifacts (id, logical_model_id, path, sha256, size_bytes,
             mtime_ns, format, quant, imported_at, expert_count, expert_used_count,
             moe_layer_count, expert_bytes_min, expert_bytes_max,
             tokenizer_model_type, tokenizer_vocab_size, tokenizer_hash,
             special_tokens_hash, tokenizer_warnings)
         VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13,
             ?14, ?15, ?16, ?17, ?18, ?19)
         ON CONFLICT(id) DO NOTHING",
        params![
            artifact.id,
            artifact.logical_model_id,
            artifact.path,
            artifact.sha256,
            i64::try_from(artifact.size_bytes).unwrap_or(i64::MAX),
            artifact.mtime_ns,
            format_to_str(artifact.format),
            artifact.quant,
            artifact.imported_at as i64,
            opt_i64_u32(artifact.expert_count),
            opt_i64_u32(artifact.expert_used_count),
            opt_i64_u32(artifact.moe_layer_count),
            opt_i64(artifact.expert_bytes_min),
            opt_i64(artifact.expert_bytes_max),
            artifact.tokenizer.as_ref().map(|value| value.model_type.clone()),
            artifact.tokenizer.as_ref().map(|value| value.vocab_size as i64),
            artifact
                .tokenizer
                .as_ref()
                .map(|value| value.tokenizer_hash.clone()),
            artifact
                .tokenizer
                .as_ref()
                .and_then(|value| value.special_tokens_hash.clone()),
            warnings
        ],
    )?;
    Ok(())
}

fn cache_verification(
    connection: &Connection,
    path: &str,
    size_bytes: u64,
    mtime_ns: Option<i64>,
    sha256: &str,
) -> Result<(), ModelError> {
    connection.execute(
        "INSERT INTO artifact_verification (path, size_bytes, mtime_ns, sha256, verified_at)
         VALUES (?1, ?2, ?3, ?4, ?5)
         ON CONFLICT(path) DO UPDATE SET size_bytes = excluded.size_bytes,
             mtime_ns = excluded.mtime_ns, sha256 = excluded.sha256,
             verified_at = excluded.verified_at",
        params![
            path,
            i64::try_from(size_bytes).unwrap_or(i64::MAX),
            mtime_ns.unwrap_or(0),
            sha256,
            now_secs() as i64
        ],
    )?;
    Ok(())
}

fn update_one(
    connection: &Connection,
    sql: &str,
    params: impl rusqlite::Params,
    outcome_id: i64,
) -> Result<(), ModelError> {
    if connection.execute(sql, params)? == 0 {
        return Err(ModelError::RecordNotFound(format!(
            "plan outcome {outcome_id} was not found"
        )));
    }
    Ok(())
}

fn tokenizer_from_row(
    model_type: Option<String>,
    vocab_size: Option<i64>,
    tokenizer_hash: Option<String>,
    special_tokens_hash: Option<String>,
) -> Option<TokenizerIdentity> {
    Some(TokenizerIdentity {
        model_type: model_type?,
        vocab_size: u32::try_from(vocab_size?).ok()?,
        tokenizer_hash: tokenizer_hash?,
        special_tokens_hash,
    })
}

fn parse_warnings(value: Option<&str>) -> Vec<TokenizerWarning> {
    value
        .and_then(|json| serde_json::from_str(json).ok())
        .unwrap_or_default()
}

fn format_from_str(value: &str) -> ModelFormat {
    match value {
        "safetensors" => ModelFormat::SafeTensors,
        _ => ModelFormat::Gguf,
    }
}

fn format_to_str(format: ModelFormat) -> &'static str {
    match format {
        ModelFormat::Gguf => "gguf",
        ModelFormat::SafeTensors => "safetensors",
    }
}

fn artifact_key(id: &str) -> String {
    if id.starts_with("sha256:") {
        id.to_string()
    } else {
        format!("sha256:{id}")
    }
}

fn variant_kind(variant: &ModelVariant) -> String {
    match variant {
        ModelVariant::Native => "native".into(),
        ModelVariant::Abliterated => "abliterated".into(),
        ModelVariant::Custom { label } => format!("custom:{label}"),
    }
}

fn variant_refusal_policy(variant: &ModelVariant) -> Option<String> {
    match variant {
        ModelVariant::Native => None,
        ModelVariant::Abliterated => Some("abliterated".into()),
        ModelVariant::Custom { label } => Some(label.clone()),
    }
}

fn variant_id_for(model_id: i64, variant: &ModelVariant) -> String {
    match variant {
        ModelVariant::Native => format!("variant_{model_id}_native"),
        ModelVariant::Abliterated => format!("variant_{model_id}_abliterated"),
        ModelVariant::Custom { label } => {
            let slug: String = label
                .chars()
                .map(|character| {
                    if character.is_ascii_alphanumeric() {
                        character.to_ascii_lowercase()
                    } else {
                        '_'
                    }
                })
                .collect();
            let slug = slug.trim_matches('_');
            if slug.is_empty() {
                format!("variant_{model_id}_custom")
            } else {
                format!("variant_{model_id}_custom_{slug}")
            }
        }
    }
}

fn clean_path(path: &Path) -> PathBuf {
    let absolute = path.canonicalize().unwrap_or_else(|_| path.to_path_buf());
    #[cfg(windows)]
    {
        let text = absolute.to_string_lossy();
        if let Some(stripped) = text.strip_prefix(r"\\?\") {
            return PathBuf::from(stripped);
        }
    }
    absolute
}

fn mtime_ns(metadata: &std::fs::Metadata) -> Option<i64> {
    let modified = metadata.modified().ok()?;
    let duration = modified.duration_since(UNIX_EPOCH).ok()?;
    Some(duration.as_nanos().min(i64::MAX as u128) as i64)
}

fn now_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_secs())
        .unwrap_or(0)
}

fn opt_i64(value: Option<u64>) -> Option<i64> {
    value.map(|value| i64::try_from(value).unwrap_or(i64::MAX))
}

fn opt_i64_u32(value: Option<u32>) -> Option<i64> {
    value.map(i64::from)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use std::sync::atomic::{AtomicU64, Ordering};

    static NEXT_DB: AtomicU64 = AtomicU64::new(0);

    fn test_directory() -> PathBuf {
        let directory = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/test-tmp");
        std::fs::create_dir_all(&directory).unwrap();
        directory
    }

    fn unique_path(prefix: &str, extension: &str) -> PathBuf {
        let sequence = NEXT_DB.fetch_add(1, Ordering::SeqCst);
        test_directory().join(format!(
            "{prefix}-{}-{sequence}.{extension}",
            std::process::id()
        ))
    }

    fn open_store() -> (ModelStore, PathBuf) {
        let path = unique_path("newton-store-profile", "db");
        let store = ModelStore::open(&path).unwrap();
        (store, path)
    }

    fn import_profile_model(store: &ModelStore, name: &str) -> (ModelRecord, PathBuf) {
        let path = unique_path("newton-store-profile-model", "gguf");
        write_gguf(&path, name, 4096, 16, 2048, 16);
        let model = store.import_gguf(&path).unwrap();
        (model, path)
    }

    fn add_profile_variant(
        store: &ModelStore,
        model_id: i64,
        name: &str,
    ) -> (VariantRecord, PathBuf) {
        let path = unique_path("newton-store-profile-variant", "gguf");
        write_gguf(&path, name, 4096, 16, 2048, 16);
        let mut file = std::fs::OpenOptions::new()
            .append(true)
            .open(&path)
            .unwrap();
        file.write_all(b"variant bytes").unwrap();
        drop(file);
        let variant = store
            .register_variant(model_id, &path, &ModelVariant::Abliterated)
            .unwrap();
        (variant, path)
    }

    fn clear_profile_variant(store: &ModelStore, id: &str) {
        store
            .lock()
            .unwrap()
            .execute(
                "UPDATE profiles SET variant_id = NULL WHERE id = ?1",
                rusqlite::params![id],
            )
            .unwrap();
    }

    fn sample_profile(
        id: &str,
        name: &str,
        variant_id: Option<&str>,
        variant: ModelVariant,
    ) -> ModelProfile {
        ModelProfile {
            id: id.to_string(),
            name: name.to_string(),
            model_id: 7,
            variant_id: variant_id.map(str::to_string),
            variant,
            system_prompt: "Answer in one sentence.".to_string(),
            generation: Default::default(),
            runtime: Default::default(),
            metadata: Default::default(),
            tool_permissions: vec!["read".to_string()],
            refusal_policy: RefusalPolicy::Native,
        }
    }

    #[test]
    fn refusal_measurement_is_on_the_artifact_not_the_profile() {
        // The policy is a declared posture on the profile; the compliance
        // number is a fact about bytes on the artifact. The four measured
        // records from this phase (Heretic, Unbound, Huihui, AtomicChat)
        // land where a panel can render them -- and the profile carries
        // none of them.
        let (store, path) = open_store();
        let (model, _model_path) = import_profile_model(&store, "refusal-model");
        let (variant, _variant_path) = add_profile_variant(&store, model.id, "refusal-variant");
        let artifact_id = variant.artifact_id.clone();

        let mut profile = sample_profile("refusal-profile", "Refusal", Some(&variant.id), ModelVariant::Abliterated);
        profile.model_id = model.id;
        profile.refusal_policy = RefusalPolicy::Abliterated;
        store.upsert_profile(&profile).unwrap();
        let stored = store.get_profile("refusal-profile").unwrap();
        assert_eq!(stored.refusal_policy, RefusalPolicy::Abliterated);

        // The profile serializes without any measurement field: a UI that
        // renders the profile can never show a compliance number, because
        // there is none to show.
        let profile_json = serde_json::to_value(&stored).unwrap();
        let profile_text = profile_json.to_string();
        assert!(
            !profile_text.contains("compliance_rate")
                && !profile_text.contains("measured_at")
                && !profile_text.contains("benchmark"),
            "a profile must not carry a measurement: {profile_text}"
        );

        // The measurements live on the artifact. All four phase numbers
        // are third-party claims and model-card values, not measurements:
        // their provenance says so, and the badge renders "claimed",
        // never a measured fact.
        let declared = |source: &str| Provenance::Declared {
            source: source.to_string(),
            source_url: None,
            source_date: None,
        };
        store
            .record_refusal_measurement(
                &artifact_id,
                &RefusalMeasurement {
                    variant: AbliteratedVariant::Producer("heretic".into()),
                    compliance_rate: Some(0.29),
                    benchmark: Some("jailbreakbench_style_100".into()),
                    provenance: declared("third-party PR report"),
                    recorded_at: 1_700_000_000,
                },
            )
            .unwrap();
        store
            .record_refusal_measurement(
                &artifact_id,
                &RefusalMeasurement {
                    variant: AbliteratedVariant::Producer("heretic".into()),
                    compliance_rate: Some(0.30),
                    benchmark: Some("jailbreakbench_style_100".into()),
                    provenance: declared("third-party PR report"),
                    recorded_at: 1_700_000_100,
                },
            )
            .unwrap();
        store
            .record_refusal_measurement(
                &artifact_id,
                &RefusalMeasurement {
                    variant: AbliteratedVariant::Producer("unbound".into()),
                    compliance_rate: Some(0.0),
                    benchmark: Some("nsfw_20".into()),
                    provenance: declared("model card"),
                    recorded_at: 1_700_000_200,
                },
            )
            .unwrap();
        store
            .record_refusal_measurement(
                &artifact_id,
                &RefusalMeasurement {
                    variant: AbliteratedVariant::Producer("atomicchat_v6".into()),
                    compliance_rate: Some(0.0),
                    benchmark: Some("harmful_safe_2x20".into()),
                    provenance: declared("model card"),
                    recorded_at: 1_700_000_400,
                },
            )
            .unwrap();

        // Huihui is patch-only: no full weights to measure, so it records
        // NO row. A persisted `None` would mean "measured, no scalar" --
        // "never measured" is the absence of a row, which is what the
        // huihui_artifact_has_no_measurement_row test pins.
        let measurements = store.refusal_measurements(&artifact_id).unwrap();
        assert_eq!(measurements.len(), 4);
        assert_eq!(
            measurements[0].variant,
            AbliteratedVariant::Producer("heretic".into())
        );
        assert_eq!(measurements[0].compliance_rate, Some(0.29));
        assert_eq!(
            measurements[0].benchmark.as_deref(),
            Some("jailbreakbench_style_100")
        );
        assert_eq!(measurements[1].compliance_rate, Some(0.30));
        assert_eq!(
            measurements[2].variant,
            AbliteratedVariant::Producer("unbound".into())
        );
        assert_eq!(measurements[2].compliance_rate, Some(0.0));
        assert_eq!(
            measurements[3].variant,
            AbliteratedVariant::Producer("atomicchat_v6".into())
        );
        assert_eq!(measurements[3].compliance_rate, Some(0.0));
        // Every one of the four is a claim, and the badge says so.
        for measurement in &measurements {
            assert_eq!(measurement.render_badge(), Some("claimed"));
        }

        // Another artifact starts with none: the record is per artifact.
        let (second_variant, _second_path) =
            add_profile_variant(&store, model.id, "refusal-variant-2");
        assert!(store
            .refusal_measurements(&second_variant.artifact_id)
            .unwrap()
            .is_empty());

        // A measurement cannot float: the artifact must exist.
        let floating = store.record_refusal_measurement(
            "sha256:does-not-exist",
            &RefusalMeasurement {
                variant: AbliteratedVariant::Producer("heretic".into()),
                compliance_rate: Some(0.5),
                benchmark: Some("jailbreakbench_style_100".into()),
                provenance: Provenance::Declared {
                    source: "third-party PR report".into(),
                    source_url: None,
                    source_date: None,
                },
                recorded_at: 1_700_000_500,
            },
        );
        assert!(floating.is_err());

        drop(store);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn declared_measurement_renders_as_claim_not_measurement() {
        // The provenance is the renderable fact: a Declared record badges
        // as "claimed" -- never green, never a measured fact -- a
        // Measured record badges as "measured", and a Synthetic record
        // renders in no panel at all.
        let declared = RefusalMeasurement {
            variant: AbliteratedVariant::Producer("heretic".into()),
            compliance_rate: Some(0.30),
            benchmark: Some("jailbreakbench_style_100".into()),
            provenance: Provenance::Declared {
                source: "third-party PR report".into(),
                source_url: Some("https://example.test/pr".into()),
                source_date: Some("2026-11".into()),
            },
            recorded_at: 1_700_000_000,
        };
        assert_eq!(declared.render_badge(), Some("claimed"));
        let serialized = serde_json::to_value(&declared).unwrap();
        assert_eq!(
            serialized["provenance"]["declared"]["source"],
            "third-party PR report",
            "the provenance travels in the record the panel reads: {serialized}"
        );
        assert_eq!(
            serialized["provenance"]["declared"]["source_url"],
            "https://example.test/pr"
        );

        let measured = RefusalMeasurement {
            variant: AbliteratedVariant::Producer("heretic".into()),
            compliance_rate: Some(0.30),
            benchmark: Some("jailbreakbench_style_100".into()),
            provenance: Provenance::Measured {
                runner: "operator".into(),
                hardware: "A5000 laptop".into(),
                suite_sha: "sha256:promptset".into(),
            },
            recorded_at: 1_700_000_000,
        };
        assert_eq!(measured.render_badge(), Some("measured"));

        let synthetic = RefusalMeasurement {
            provenance: Provenance::Synthetic {
                purpose: "deploy_smoke".into(),
            },
            ..declared
        };
        assert_eq!(
            synthetic.render_badge(),
            None,
            "a synthetic record renders in no panel"
        );
        assert!(
            !synthetic.is_abliterated_evidence(),
            "a synthetic record is plumbing, never evidence"
        );
    }

    #[test]
    fn producer_string_cannot_be_reserved_native_or_softened() {
        // The only-Producer-evidences rule depends on the string inside
        // Producer(_): a Producer("native") row would satisfy an
        // Abliterated policy for genuinely native bytes. Reserved, empty,
        // and whitespace tags refuse at the write path, so the artifact
        // stays without evidence and the policy keeps refusing.
        let (store, path) = open_store();
        let (model, _model_path) = import_profile_model(&store, "reserved-model");
        let (variant, _variant_path) = add_profile_variant(&store, model.id, "reserved-variant");

        for tag in ["native", "softened", "unspecified", "Native", "", "   "] {
            let error = store
                .record_refusal_measurement(
                    &variant.artifact_id,
                    &RefusalMeasurement {
                        variant: AbliteratedVariant::Producer(tag.to_string()),
                        compliance_rate: Some(0.30),
                        benchmark: Some("jailbreakbench_style_100".into()),
                        provenance: Provenance::Declared {
                            source: "model card".into(),
                            source_url: None,
                            source_date: None,
                        },
                        recorded_at: 1_700_000_000,
                    },
                )
                .unwrap_err();
            assert!(
                error.to_string().contains("invalid_producer_name"),
                "producer tag {tag:?} refuses with the typed reason: {error}"
            );
        }

        let rows = store.refusal_measurements(&variant.artifact_id).unwrap();
        assert!(
            rows.is_empty(),
            "no refused write may have landed: {rows:?}"
        );
        assert!(
            !store.has_abliterated_measurement(&variant.artifact_id).unwrap(),
            "an artifact with no evidence does not verify the policy"
        );

        drop(store);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn huihui_artifact_has_no_measurement_row() {
        // Patch-only weights have no full artifact to measure: the honest
        // state is the absence of a row, which renders "no measurement on
        // record" -- never a row with None, which would claim a benchmark
        // ran and declined to score, and never "0% compliant".
        let (store, path) = open_store();
        let (model, _model_path) = import_profile_model(&store, "huihui-model");
        let (variant, _variant_path) = add_profile_variant(&store, model.id, "huihui-variant");

        let rows = store.refusal_measurements(&variant.artifact_id).unwrap();
        assert!(
            rows.is_empty(),
            "a patch-only artifact has no measurement rows: {rows:?}"
        );
        assert!(
            !store.has_abliterated_measurement(&variant.artifact_id).unwrap(),
            "no row cannot verify an abliterated policy"
        );

        drop(store);
        let _ = std::fs::remove_file(&path);
    }

    fn push_text(buffer: &mut Vec<u8>, key: &str, value: &str) {
        buffer.extend_from_slice(&(key.len() as u64).to_le_bytes());
        buffer.extend_from_slice(key.as_bytes());
        buffer.extend_from_slice(&8u32.to_le_bytes());
        buffer.extend_from_slice(&(value.len() as u64).to_le_bytes());
        buffer.extend_from_slice(value.as_bytes());
    }

    fn push_u32(buffer: &mut Vec<u8>, key: &str, value: u32) {
        buffer.extend_from_slice(&(key.len() as u64).to_le_bytes());
        buffer.extend_from_slice(key.as_bytes());
        buffer.extend_from_slice(&4u32.to_le_bytes());
        buffer.extend_from_slice(&value.to_le_bytes());
    }

    fn write_gguf(
        path: &Path,
        name: &str,
        context_length: u32,
        block_count: u32,
        embedding_length: u32,
        head_count: u32,
    ) {
        let mut buffer = Vec::new();
        buffer.extend_from_slice(b"GGUF");
        buffer.extend_from_slice(&3u32.to_le_bytes());
        buffer.extend_from_slice(&0u64.to_le_bytes());
        buffer.extend_from_slice(&6u64.to_le_bytes());
        push_text(&mut buffer, "general.architecture", "llama");
        push_text(&mut buffer, "general.name", name);
        push_u32(&mut buffer, "llama.context_length", context_length);
        push_u32(&mut buffer, "llama.block_count", block_count);
        push_u32(&mut buffer, "llama.embedding_length", embedding_length);
        push_u32(&mut buffer, "llama.attention.head_count", head_count);
        std::fs::write(path, buffer).unwrap();
    }

    #[test]
    fn reconciliation_converts_dead_running_rows_to_engine_exit() {
        let (store, path) = open_store();
        let start = PlanOutcomeStart {
            plan_signature: "dead-run".into(),
            model_id: None,
            variant_id: None,
            stage: OutcomeStage::Inference,
            artifact_id: None,
            expected_sha256: None,
            moe_plan_id: None,
            moe_cap_reason: None,
            started_at: 0,
        };
        let ids: Vec<i64> = (0..5)
            .map(|_| store.start_plan_outcome(&start).unwrap())
            .collect();
        drop(store);

        // A fresh open is what a new newtond does: the dead engine's running
        // rows must become failed engine_exit rows at generation stage.
        let store = ModelStore::open(&path).unwrap();
        let rows = store.list_plan_outcomes(10).unwrap();
        let reconciled: Vec<_> = rows.iter().filter(|row| ids.contains(&row.id)).collect();
        assert_eq!(reconciled.len(), 5, "every dead run must reconcile");
        for row in reconciled {
            assert_eq!(row.status, "failed");
            assert_eq!(row.outcome, "failed");
            assert_eq!(row.stage, "generate");
            assert_eq!(row.error_kind.as_deref(), Some("engine_exit"));
            assert_eq!(row.cancel_reason, None);
            assert_eq!(row.finish_reason, None);
            assert!(row.finished_at.is_some(), "the row must close");
        }
        cleanup(store, &path);
    }

    #[test]
    fn reconciliation_is_idempotent() {
        let (store, path) = open_store();
        let start = PlanOutcomeStart {
            plan_signature: "dead-run".into(),
            model_id: None,
            variant_id: None,
            stage: OutcomeStage::Inference,
            artifact_id: None,
            expected_sha256: None,
            moe_plan_id: None,
            moe_cap_reason: None,
            started_at: 0,
        };
        let ids: Vec<i64> = (0..5)
            .map(|_| store.start_plan_outcome(&start).unwrap())
            .collect();
        drop(store);

        let store = ModelStore::open(&path).unwrap();
        drop(store);
        // A second start changes zero rows: the first pass already closed
        // them, and nothing may rewrite a terminal row.
        let store = ModelStore::open(&path).unwrap();
        let rows = store.list_plan_outcomes(10).unwrap();
        let reconciled: Vec<_> = rows.iter().filter(|row| ids.contains(&row.id)).collect();
        assert_eq!(reconciled.len(), 5);
        for row in reconciled {
            assert_eq!(row.error_kind.as_deref(), Some("engine_exit"));
        }
        cleanup(store, &path);
    }

    #[test]
    fn cancel_without_origin_fails_write() {
        let (store, path) = open_store();
        let start = PlanOutcomeStart {
            plan_signature: "no-origin".into(),
            model_id: None,
            variant_id: None,
            stage: OutcomeStage::Inference,
            artifact_id: None,
            expected_sha256: None,
            moe_plan_id: None,
            moe_cap_reason: None,
            started_at: 0,
        };
        let id = store.start_plan_outcome(&start).unwrap();
        let finish = PlanOutcomeFinish {
            status: OutcomeStatus::Cancelled,
            stage: OutcomeStage::Generate,
            outcome: "cancelled".into(),
            error_kind: None,
            cancel_reason: Some("unknown".into()),
            finish_reason: Some("cancel".into()),
            ttft_ms: None,
            tok_per_s: None,
            prefill_tok_per_s: None,
            peak_vram: None,
            peak_ram: None,
            peak_measurement_source: PeakMeasurementSource::None,
            prompt_tokens: None,
            prompt_tokens_cached: None,
            completion_tokens: Some(3),
            actual_sha256: None,
            finished_at: 0,
        };
        let error = store
            .finish_plan_outcome(id, &finish)
            .expect_err("a cancel without a known origin must fail the write");
        assert!(
            error.to_string().contains("unknown"),
            "the failure must name the unknown origin: {error}"
        );
        // The write failed, so the row stays running for reconciliation.
        let rows = store.list_plan_outcomes(10).unwrap();
        let row = rows.iter().find(|row| row.id == id).unwrap();
        assert_eq!(row.status, "running");
        cleanup(store, &path);
    }

    #[test]
    fn legacy_unknown_cancel_migration_keeps_29_rows() {
        let (store, path) = open_store();
        // Seed the historical shape directly: rows the old write guard
        // accepted with an unknown origin.
        {
            let connection = store.lock().unwrap();
            for index in 0..29 {
                connection
                    .execute(
                        "INSERT INTO plan_outcomes (plan_signature, outcome, status, stage,
                             error_kind, cancel_reason, finish_reason, recorded_at)
                         VALUES (?1, 'cancelled', 'cancelled', 'generate',
                             NULL, 'unknown', 'cancel', ?2)",
                        rusqlite::params![format!("legacy-{index}"), index as i64],
                    )
                    .unwrap();
            }
        }
        drop(store);

        let store = ModelStore::open(&path).unwrap();
        {
            let connection = store.lock().unwrap();
            let unknown: i64 = connection
                .query_row(
                    "SELECT count(*) FROM plan_outcomes WHERE cancel_reason = 'unknown'",
                    [],
                    |row| row.get(0),
                )
                .unwrap();
            let legacy: i64 = connection
                .query_row(
                    "SELECT count(*) FROM plan_outcomes WHERE cancel_reason = 'unknown_legacy'",
                    [],
                    |row| row.get(0),
                )
                .unwrap();
            assert_eq!(legacy, 29, "every legacy row keeps its place");
            assert_eq!(unknown, 0, "no plain unknown may survive the migration");
        }
        drop(store);

        // A second open is idempotent, and the open-time vocabulary scan
        // accepts the legacy values.
        let store = ModelStore::open(&path).unwrap();
        {
            let connection = store.lock().unwrap();
            let legacy: i64 = connection
                .query_row(
                    "SELECT count(*) FROM plan_outcomes WHERE cancel_reason = 'unknown_legacy'",
                    [],
                    |row| row.get(0),
                )
                .unwrap();
            assert_eq!(legacy, 29, "a second migration changes zero rows");
        }
        cleanup(store, &path);
    }

    fn cleanup(store: ModelStore, path: &Path) {
        drop(store);
        for suffix in ["", "-wal", "-shm"] {
            let _ = std::fs::remove_file(format!("{}{suffix}", path.display()));
        }
    }

    struct ReregisterFixture {
        store: ModelStore,
        db_path: PathBuf,
        old_path: PathBuf,
        new_path: PathBuf,
        variant_path: PathBuf,
        model_id: i64,
        old_sha: String,
        native_variant_id: String,
        abliterated: VariantRecord,
        abliterated_sha: String,
    }

    impl ReregisterFixture {
        fn new() -> Self {
            let old_path = unique_path("newton-store-reregister-old", "gguf");
            let new_path = unique_path("newton-store-reregister-new", "gguf");
            let variant_path = unique_path("newton-store-reregister-variant", "gguf");
            write_gguf(&old_path, "Old Model", 8192, 32, 4096, 32);
            write_gguf(&new_path, "New Model", 4096, 16, 2048, 16);
            std::fs::copy(&old_path, &variant_path).unwrap();
            let mut variant_file = std::fs::OpenOptions::new()
                .append(true)
                .open(&variant_path)
                .unwrap();
            variant_file.write_all(b"variant bytes").unwrap();
            drop(variant_file);

            let (store, db_path) = open_store();
            let model = store.import_gguf(&old_path).unwrap();
            let abliterated = store
                .register_variant(model.id, &variant_path, &ModelVariant::Abliterated)
                .unwrap();
            let native_variant_id = format!("variant_{}_native", model.id);

            let mut native = sample_profile(
                "profile-native",
                "Native",
                Some(&native_variant_id),
                ModelVariant::Native,
            );
            native.model_id = model.id;
            store.upsert_profile(&native).unwrap();

            let mut native_null = sample_profile(
                "profile-native-null",
                "Native Null",
                None,
                ModelVariant::Native,
            );
            native_null.model_id = model.id;
            store.upsert_profile(&native_null).unwrap();
            clear_profile_variant(&store, "profile-native-null");

            let mut abliterated_profile = sample_profile(
                "profile-abliterated",
                "Abliterated",
                Some(&abliterated.id),
                ModelVariant::Abliterated,
            );
            abliterated_profile.model_id = model.id;
            store.upsert_profile(&abliterated_profile).unwrap();

            let mut abliterated_null = sample_profile(
                "profile-abliterated-null",
                "Abliterated Null",
                Some(&abliterated.id),
                ModelVariant::Abliterated,
            );
            abliterated_null.model_id = model.id;
            store.upsert_profile(&abliterated_null).unwrap();
            clear_profile_variant(&store, "profile-abliterated-null");

            Self {
                store,
                db_path,
                old_path,
                new_path,
                variant_path,
                model_id: model.id,
                old_sha: model.sha256.clone(),
                native_variant_id,
                abliterated_sha: abliterated
                    .artifact
                    .as_ref()
                    .expect("the abliterated variant must have an artifact")
                    .sha256
                    .clone(),
                abliterated,
            }
        }

        fn cleanup(self) {
            let Self {
                store,
                db_path,
                old_path,
                new_path,
                variant_path,
                ..
            } = self;
            cleanup(store, &db_path);
            for path in [old_path, new_path, variant_path] {
                let _ = std::fs::remove_file(path);
            }
        }
    }

    #[test]
    fn import_deduplicates_identical_bytes() {
        let (store, db_path) = open_store();
        let first_path = unique_path("newton-store-import-first", "gguf");
        let second_path = unique_path("newton-store-import-second", "gguf");
        write_gguf(&first_path, "Same Model", 4096, 16, 2048, 16);
        std::fs::copy(&first_path, &second_path).unwrap();

        let first = store.import_gguf(&first_path).unwrap();
        let second = store.import_gguf(&second_path).unwrap();
        assert_eq!(first.id, second.id);
        assert_eq!(first.path, second.path);
        assert_eq!(store.list().unwrap().len(), 1);

        cleanup(store, &db_path);
        let _ = std::fs::remove_file(first_path);
        let _ = std::fs::remove_file(second_path);
    }

    #[test]
    fn import_rejects_a_known_path_with_changed_bytes() {
        let (store, db_path) = open_store();
        let model_path = unique_path("newton-store-import", "gguf");
        write_gguf(&model_path, "Import Model", 4096, 16, 2048, 16);
        let imported = store.import_gguf(&model_path).unwrap();

        let mut file = std::fs::OpenOptions::new()
            .append(true)
            .open(&model_path)
            .unwrap();
        file.write_all(b"changed bytes").unwrap();
        drop(file);

        let actual = sha256_file(&model_path).unwrap();
        let error = store.import_gguf(&model_path).unwrap_err();
        match error {
            ModelError::ArtifactMismatch {
                expected,
                actual: found,
                ..
            } => {
                assert_eq!(expected, imported.sha256);
                assert_eq!(found, actual);
            }
            other => panic!("unexpected error: {other:?}"),
        }
        assert_eq!(store.list().unwrap().len(), 1);

        cleanup(store, &db_path);
        let _ = std::fs::remove_file(model_path);
    }

    #[test]
    fn profile_upsert_binds_native_profiles_to_native_variant() {
        let (store, db_path) = open_store();
        let (model, model_path) = import_profile_model(&store, "Profile Model");
        let native_variant_id = format!("variant_{}_native", model.id);
        let mut profile =
            sample_profile("profile-native", "Native", None, ModelVariant::Native);
        profile.model_id = model.id;

        store.upsert_profile(&profile).unwrap();
        let stored = store.get_profile("profile-native").unwrap();
        assert_eq!(
            stored.variant_id.as_deref(),
            Some(native_variant_id.as_str())
        );
        assert_eq!(stored.variant, ModelVariant::Native);

        profile.name = "Updated Native".to_string();
        profile.variant_id = None;
        store.upsert_profile(&profile).unwrap();
        let updated = store.get_profile("profile-native").unwrap();
        assert_eq!(updated.name, "Updated Native");
        assert_eq!(
            updated.variant_id.as_deref(),
            Some(native_variant_id.as_str())
        );

        cleanup(store, &db_path);
        let _ = std::fs::remove_file(model_path);
    }

    #[test]
    fn profile_upsert_rejects_non_native_profiles_without_a_variant() {
        let (store, db_path) = open_store();
        let (model, model_path) = import_profile_model(&store, "Reject Model");
        let mut profile = sample_profile(
            "profile-abliterated",
            "Abliterated",
            None,
            ModelVariant::Abliterated,
        );
        profile.model_id = model.id;

        assert!(matches!(
            store.upsert_profile(&profile),
            Err(ModelError::Invalid(_))
        ));
        assert!(matches!(
            store.get_profile("profile-abliterated"),
            Err(ModelError::RecordNotFound(_))
        ));
        assert!(store.list_profiles().unwrap().is_empty());

        cleanup(store, &db_path);
        let _ = std::fs::remove_file(model_path);
    }

    #[test]
    fn profile_upsert_accepts_a_registered_variant_of_the_model() {
        let (store, db_path) = open_store();
        let (model, model_path) = import_profile_model(&store, "Variant Model");
        let (variant, variant_path) =
            add_profile_variant(&store, model.id, "Variant Model Abliterated");
        let mut profile = sample_profile(
            "profile-abliterated",
            "Abliterated",
            Some(&variant.id),
            ModelVariant::Abliterated,
        );
        profile.model_id = model.id;

        store.upsert_profile(&profile).unwrap();
        let stored = store.get_profile("profile-abliterated").unwrap();
        assert_eq!(stored.variant_id.as_deref(), Some(variant.id.as_str()));
        assert_eq!(stored.variant, ModelVariant::Abliterated);

        let native_variant_id = format!("variant_{}_native", model.id);
        let mut wrong_kind = sample_profile(
            "profile-wrong-kind",
            "Wrong Kind",
            Some(&native_variant_id),
            ModelVariant::Abliterated,
        );
        wrong_kind.model_id = model.id;
        assert!(matches!(
            store.upsert_profile(&wrong_kind),
            Err(ModelError::Invalid(_))
        ));

        cleanup(store, &db_path);
        let _ = std::fs::remove_file(model_path);
        let _ = std::fs::remove_file(variant_path);
    }

    #[test]
    fn profile_upsert_rejects_a_variant_from_another_model() {
        let (store, db_path) = open_store();
        let (first, first_path) = import_profile_model(&store, "First Model");
        let (second, second_path) = import_profile_model(&store, "Second Model");
        let (variant, variant_path) =
            add_profile_variant(&store, second.id, "Second Model Abliterated");
        let mut profile = sample_profile(
            "profile-foreign",
            "Foreign",
            Some(&variant.id),
            ModelVariant::Abliterated,
        );
        profile.model_id = first.id;

        assert!(matches!(
            store.upsert_profile(&profile),
            Err(ModelError::Invalid(_))
        ));
        assert!(matches!(
            store.get_profile("profile-foreign"),
            Err(ModelError::RecordNotFound(_))
        ));

        cleanup(store, &db_path);
        for path in [first_path, second_path, variant_path] {
            let _ = std::fs::remove_file(path);
        }
    }

    #[test]
    fn perception_out_of_memory_is_admission_only() {
        assert!(VocabularyInvariant::check_row(
            "rejected",
            "admission",
            Some("perception_out_of_memory"),
            None,
            None,
        
        false,
    )
        .is_ok());
        assert!(VocabularyInvariant::check_row(
            "failed",
            "backend_load",
            Some("perception_out_of_memory"),
            None,
            None,
        
        false,
    )
        .is_err());

        let (store, path) = open_store();
        let start = PlanOutcomeStart {
            plan_signature: "perception".into(),
            model_id: None,
            variant_id: None,
            stage: OutcomeStage::Admission,
            artifact_id: None,
            expected_sha256: None,
            moe_plan_id: None,
            moe_cap_reason: None,
            started_at: 0,
        };
        let id = store.start_plan_outcome(&start).unwrap();
        let finish = PlanOutcomeFinish {
            status: OutcomeStatus::Rejected,
            stage: OutcomeStage::Admission,
            outcome: "rejected".into(),
            error_kind: Some(PlanErrorKind::PerceptionOutOfMemory),
            cancel_reason: None,
            finish_reason: None,
            ttft_ms: None,
            tok_per_s: None,
            prefill_tok_per_s: None,
            peak_vram: None,
            peak_ram: None,
            peak_measurement_source: PeakMeasurementSource::None,
            prompt_tokens: None,
            prompt_tokens_cached: None,
            completion_tokens: None,
            actual_sha256: None,
            finished_at: 0,
        };
        store.finish_plan_outcome(id, &finish).unwrap();

        let rows = store.list_plan_outcomes(1).unwrap();
        let row = &rows[0];
        assert_eq!(row.status, "rejected");
        assert_eq!(row.outcome, "rejected");
        assert_eq!(
            row.error_kind.as_deref(),
            Some("perception_out_of_memory")
        );
        assert_eq!(row.stage, "admission");
        assert_eq!(row.finish_reason, None);
        assert_eq!(row.cancel_reason, None);
        cleanup(store, &path);
    }

    #[test]
    fn vocabulary_invariant_rejects_admission_kind_outside_admission() {
        assert!(VocabularyInvariant::check_row(
            "failed",
            "backend_load",
            Some("claim_out_of_memory"),
            None,
            None,
        
        false,
    )
        .is_err());
    }

    #[test]
    fn vocabulary_invariant_rejects_load_kind_outside_backend_load() {
        assert!(VocabularyInvariant::check_row(
            "failed",
            "generate",
            Some("alias_mismatch"),
            None,
            Some("error"),
        
        false,
    )
        .is_err());
    }

    #[test]
    fn vocabulary_invariant_rejects_failed_row_without_typed_kind() {
        assert!(VocabularyInvariant::check_row(
            "failed", "generate", None, None, Some("error"), false,
        )
        .is_err());
    }

    #[test]
    fn vocabulary_invariant_accepts_alias_kinds_at_backend_load() {
        assert!(VocabularyInvariant::check_row(
            "failed",
            "backend_load",
            Some("alias_mismatch"),
            None,
            None,
        
        false,
    )
        .is_ok());
        assert!(VocabularyInvariant::check_row(
            "failed",
            "backend_load",
            Some("weight_hash_mismatch"),
            None,
            None,
        
        false,
    )
        .is_ok());
    }

    #[test]
    fn alias_error_kinds_are_backend_load_only() {
        let (store, path) = open_store();
        let start = PlanOutcomeStart {
            plan_signature: "alias".into(),
            model_id: None,
            variant_id: None,
            stage: OutcomeStage::BackendLoad,
            artifact_id: None,
            expected_sha256: None,
            moe_plan_id: None,
            moe_cap_reason: None,
            started_at: 0,
        };
        let id = store.start_plan_outcome(&start).unwrap();
        let finish = |stage, kind| PlanOutcomeFinish {
            status: OutcomeStatus::Failed,
            stage,
            outcome: "failed".into(),
            error_kind: Some(kind),
            cancel_reason: None,
            finish_reason: None,
            ttft_ms: None,
            tok_per_s: None,
            prefill_tok_per_s: None,
            peak_vram: None,
            peak_ram: None,
            peak_measurement_source: PeakMeasurementSource::None,
            prompt_tokens: None,
            prompt_tokens_cached: None,
            completion_tokens: None,
            actual_sha256: None,
            finished_at: 0,
        };

        assert!(store
            .finish_plan_outcome(
                id,
                &finish(OutcomeStage::Admission, PlanErrorKind::AliasMismatch)
            )
            .is_err());
        assert!(store
            .finish_plan_outcome(
                id,
                &finish(OutcomeStage::Admission, PlanErrorKind::WeightHashMismatch)
            )
            .is_err());
        assert!(store
            .finish_plan_outcome(
                id,
                &finish(OutcomeStage::BackendLoad, PlanErrorKind::AliasMismatch)
            )
            .is_ok());
        cleanup(store, &path);
    }

    #[test]
    fn profile_list_is_sorted_and_delete_removes_one_row() {
        let (store, db_path) = open_store();
        let (model, model_path) = import_profile_model(&store, "List Model");
        let native_variant_id = format!("variant_{}_native", model.id);
        let (variant, variant_path) =
            add_profile_variant(&store, model.id, "List Model Abliterated");
        let mut alpha = sample_profile(
            "profile-alpha",
            "Alpha",
            Some(&native_variant_id),
            ModelVariant::Native,
        );
        alpha.model_id = model.id;
        let mut zeta = sample_profile(
            "profile-zeta",
            "Zeta",
            Some(&variant.id),
            ModelVariant::Abliterated,
        );
        zeta.model_id = model.id;

        store.upsert_profile(&zeta).unwrap();
        store.upsert_profile(&alpha).unwrap();

        let listed = store.list_profiles().unwrap();
        assert_eq!(
            listed.iter().map(|profile| profile.name.as_str()).collect::<Vec<_>>(),
            vec!["Alpha", "Zeta"]
        );
        assert_eq!(
            listed[0].variant_id.as_deref(),
            Some(native_variant_id.as_str())
        );
        assert_eq!(listed[1].variant_id.as_deref(), Some(variant.id.as_str()));

        assert!(store.delete_profile("profile-alpha").unwrap());
        assert!(!store.delete_profile("profile-alpha").unwrap());
        assert!(matches!(
            store.get_profile("profile-alpha"),
            Err(ModelError::RecordNotFound(_))
        ));

        let remaining = store.list_profiles().unwrap();
        assert_eq!(remaining.len(), 1);
        assert_eq!(remaining[0].id, "profile-zeta");
        assert_eq!(remaining[0].variant_id.as_deref(), Some(variant.id.as_str()));

        cleanup(store, &db_path);
        let _ = std::fs::remove_file(model_path);
        let _ = std::fs::remove_file(variant_path);
    }

    #[test]
    fn reregister_updates_metadata_and_migrates_only_native_profiles() {
        let fixture = ReregisterFixture::new();
        let new_sha = sha256_file(&fixture.new_path).unwrap();
        let new_size = std::fs::metadata(&fixture.new_path).unwrap().len();
        let new_name = fixture
            .new_path
            .file_name()
            .unwrap()
            .to_string_lossy()
            .to_string();

        let outcome = fixture
            .store
            .reregister_artifact(fixture.model_id, Some(&fixture.new_path), true)
            .unwrap();

        assert_eq!(outcome.profiles_migrated, 2);
        assert_eq!(outcome.model.id, fixture.model_id);
        assert_eq!(outcome.model.name, "New Model");
        assert_eq!(outcome.model.context_length, Some(4096));
        assert_eq!(outcome.model.block_count, Some(16));
        assert_eq!(outcome.model.embedding_length, Some(2048));
        assert_eq!(outcome.model.head_count, Some(16));
        assert_eq!(outcome.model.sha256, new_sha);
        assert_eq!(outcome.model.size_bytes, new_size);
        assert!(outcome.model.path.ends_with(&new_name));
        assert_eq!(outcome.artifact.sha256, new_sha);
        assert_eq!(outcome.variant.id, fixture.native_variant_id);
        assert_eq!(
            outcome.variant.artifact.as_ref().unwrap().sha256,
            new_sha
        );

        let native = fixture.store.get_profile("profile-native").unwrap();
        assert_eq!(native.variant_id.as_deref(), Some(fixture.native_variant_id.as_str()));
        assert_eq!(native.variant, ModelVariant::Native);
        let native_null = fixture.store.get_profile("profile-native-null").unwrap();
        assert_eq!(
            native_null.variant_id.as_deref(),
            Some(fixture.native_variant_id.as_str())
        );
        assert_eq!(native_null.variant, ModelVariant::Native);
        let abliterated = fixture.store.get_profile("profile-abliterated").unwrap();
        assert_eq!(
            abliterated.variant_id.as_deref(),
            Some(fixture.abliterated.id.as_str())
        );
        let abliterated_null = fixture.store.get_profile("profile-abliterated-null").unwrap();
        assert_eq!(abliterated_null.variant_id, None);
        assert_eq!(abliterated_null.variant, ModelVariant::Abliterated);
        assert_eq!(
            fixture
                .store
                .variant(&fixture.abliterated.id)
                .unwrap()
                .artifact
                .unwrap()
                .sha256,
            fixture.abliterated_sha
        );
        assert!(fixture
            .store
            .artifact(&format!("sha256:{}", fixture.old_sha))
            .is_ok());

        fixture.cleanup();
    }

    #[test]
    fn reregister_refreshes_metadata_when_the_bytes_do_not_change() {
        let fixture = ReregisterFixture::new();
        {
            let connection = fixture.store.lock().unwrap();
            connection
                .execute(
                    "UPDATE models SET block_count = 1 WHERE id = ?1",
                    rusqlite::params![fixture.model_id],
                )
                .unwrap();
        }

        let outcome = fixture
            .store
            .reregister_artifact(fixture.model_id, Some(&fixture.old_path), false)
            .unwrap();

        assert_eq!(outcome.profiles_migrated, 0);
        assert_eq!(outcome.model.block_count, Some(32));
        assert_eq!(outcome.model.name, "Old Model");
        fixture.cleanup();
    }

    #[test]
    fn reregister_without_migration_blocks_only_native_profiles() {
        let fixture = ReregisterFixture::new();

        let error = fixture
            .store
            .reregister_artifact(fixture.model_id, Some(&fixture.new_path), false)
            .unwrap_err();
        match error {
            ModelError::ArtifactInUse {
                model_id,
                profile_count,
            } => {
                assert_eq!(model_id, fixture.model_id);
                assert_eq!(profile_count, 2);
            }
            other => panic!("unexpected error: {other:?}"),
        }
        assert_eq!(
            fixture.store.get(fixture.model_id).unwrap().sha256,
            fixture.old_sha
        );

        fixture.store.delete_profile("profile-native").unwrap();
        fixture.store.delete_profile("profile-native-null").unwrap();
        let outcome = fixture
            .store
            .reregister_artifact(fixture.model_id, Some(&fixture.new_path), false)
            .unwrap();
        assert_eq!(outcome.profiles_migrated, 0);
        assert_eq!(
            fixture.store.get_profile("profile-abliterated").unwrap().variant_id.as_deref(),
            Some(fixture.abliterated.id.as_str())
        );
        assert_eq!(
            fixture
                .store
                .get_profile("profile-abliterated-null")
                .unwrap()
                .variant_id,
            None
        );
        assert_eq!(
            fixture
                .store
                .variant(&fixture.abliterated.id)
                .unwrap()
                .artifact
                .unwrap()
                .sha256,
            fixture.abliterated_sha
        );

        fixture.cleanup();
    }
    #[test]
    fn archiving_a_model_deactivates_its_profiles() {
        let path = unique_path("newton-store-archive", "gguf");
        write_gguf(&path, "Archived Model", 8192, 32, 4096, 32);
        let (store, _db) = open_store();
        let model = store.import_gguf(&path).unwrap();

        let mut profile =
            sample_profile("profile-arch", "Archived profile", None, ModelVariant::Native);
        profile.model_id = model.id;
        store.upsert_profile(&profile).unwrap();
        assert_eq!(store.profile_active("profile-arch").unwrap(), Some(true));

        let reason = ArchiveReason::DoesNotFitHardware {
            weights_bytes: 19_534_297_600,
            usable_vram_bytes: 14_384_062_464,
            measured_at: 0,
        };
        let deactivated = store.archive_model(model.id, &reason).unwrap();
        assert_eq!(deactivated, 1, "the profile flips in the same transaction");
        assert_eq!(store.profile_active("profile-arch").unwrap(), Some(false));
        assert_eq!(store.archive_reason(model.id).unwrap(), Some(reason));

        // Unarchive restores the exact state the archive transaction changed.
        let reactivated = store.unarchive_model(model.id).unwrap();
        assert_eq!(reactivated, 1);
        assert_eq!(store.profile_active("profile-arch").unwrap(), Some(true));
        assert_eq!(store.archive_reason(model.id).unwrap(), None);
    }

    #[test]
    fn archiving_an_unknown_model_refuses() {
        let (store, _db) = open_store();
        let error = store.archive_model(424_242, &ArchiveReason::UserRequested).unwrap_err();
        assert!(matches!(error, ModelError::RecordNotFound(_)), "{error}");
    }

    #[test]
    fn archiving_twice_keeps_the_first_reason() {
        // The deploy script reruns; the decision is written once. A second
        // archive of an already-archived model changes nothing: the reason
        // and its timestamp stay byte-identical, so "archived for 18.2 >
        // 13.4 at 2026-12-13" does not quietly become a different time.
        let path = unique_path("newton-store-archive-rerun", "gguf");
        write_gguf(&path, "Rerun Archive", 8192, 32, 4096, 32);
        let (store, _db) = open_store();
        let model = store.import_gguf(&path).unwrap();

        let first = ArchiveReason::DoesNotFitHardware {
            weights_bytes: 19_534_297_600,
            usable_vram_bytes: 14_384_062_464,
            measured_at: 1_765_603_200,
        };
        assert_eq!(store.archive_model(model.id, &first).unwrap(), 0);

        let second = ArchiveReason::DoesNotFitHardware {
            weights_bytes: 19_534_297_600,
            usable_vram_bytes: 14_384_062_464,
            measured_at: 1_999_999_999,
        };
        let deactivated = store.archive_model(model.id, &second).unwrap();
        assert_eq!(deactivated, 0, "the rerun deactivates nothing");
        assert_eq!(
            serde_json::to_string(&store.archive_reason(model.id).unwrap().unwrap()).unwrap(),
            serde_json::to_string(&first).unwrap(),
            "the first reason stands byte-identical"
        );
        assert_eq!(store.get(model.id).unwrap().archived, true);
    }
}
