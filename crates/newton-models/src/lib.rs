//! Model inspection, registry, persistence and configuration recommendations.

pub mod bpe;
pub mod gguf;
pub mod recommend;
pub mod store;

pub use gguf::{read_gguf_info, GgufInfo};
pub use recommend::{
    draft_kv_per_token_bytes_from_info, estimate_kv_bytes, estimate_kv_bytes_from_info,
    estimate_kv_per_token_bytes_from_info,
    recommend, requirements, target_context, Profile, Recommendation,
};
pub use store::{
    ArchiveReason,
    sha256_file, verify_file_sha256, ArtifactRecord, BenchmarkRecord, FreeMemory, ModelError, ModelRecord,
    AbliteratedVariant, Provenance, RefusalMeasurement,
    ModelStore, MoePlanInput, MoePlanRecord, OutcomeStage, OutcomeStatus, PeakMeasurementSource,
    PlanErrorKind, PlanOutcomeFinish, PlanOutcomeInput, PlanOutcomeRecord, PlanOutcomeStart,
    ReregisterOutcome, RestoreEventInput, RestoreEventRecord, RunRecord, RunRecordInput,
    VariantRecord, VerificationReport, COLUMNS,
};
