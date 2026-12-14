//! Newton core: backend contract, capability model, hardware and protocol types.
//!
//! This crate has no inference engine dependency. Backends implement
//! [`InferenceBackend`] and live in separate crates or processes.

pub mod backend;
pub mod capabilities;
pub mod claims;
pub mod error;
pub mod hardware;
pub mod profile;
pub mod protocol;
pub mod process_tree;
pub mod registry;
pub mod scheduler;
pub mod speculative;
pub mod tokenizer;

pub use backend::{
    BackendMetrics, ChatMessage, DraftCounters, FinishReason, GenerationEvent, GenerationRequest,
    GenerationStream, InferenceBackend, KvCacheType, ModelHandle, ModelLoadConfig, Role,
};
pub use capabilities::{
    Accelerator, BackendCapabilities, MemoryPlacement, ModelFormat,
};
pub use claims::{
    ClaimInput, CombinedClaim, DraftClaim, SpeculativeClaimInput, StreamSlot, StreamingClaim,
    TargetClaimInput,
};
pub use error::{BackendError, BackendFailure, Result};
pub use hardware::{
    CpuInfo, DiskInfo, GpuInfo, GpuVendor, HardwareInfo, MemoryInfo,
};
pub use protocol::{
    GenerateParams, GenerationAck, HelloParams, HelloResult, LoadResult, SidecarEvent,
    PROTOCOL_VERSION,
};
pub use profile::{
    resolve_binding, Capability, CapabilityBinding, GenerationSettings, ModelProfile,
    ModelVariant, RefusalPolicy, ResolveError, ResolvedBinding, RuntimeSettings, VirtualModel,
};
pub use registry::{
    ArtifactFingerprint, ArtifactId, Metric, MetricSource, ModelArtifact, ModelId, ModelProvenance,
    RegisteredModel, RegisteredVariant, RuntimeResourceDelta, VariantId, VerificationLevel,
    VerificationPolicy,
};
pub use scheduler::{
    available_with_released, BackendCandidate, ExpertRoutingPolicy, HardwareSnapshot, KvOffload,
    ModelRequirements, PlacementPlan, PlacementRequest, Reservation, ReservationSummary,
    ResourceClaim, ResourceScheduler, ScheduleError, ScheduleRequest, VramFit,
};
pub use speculative::{
    AcceptancePolicy, SpeculativeIntent, SpeculativePlan, SpeculativeReject, SpecSource,
    SpeculativeTelemetry,
};
pub use tokenizer::{
    draft_compatible, hash_version, tokenizer_identity_drift, DraftIncompatibilityReason,
    TokenizerHashVersion, TokenizerIdentity, TokenizerWarning,
};
