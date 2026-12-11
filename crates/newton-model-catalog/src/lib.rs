//! Phase 1 model catalog: metadata, size budget, replace-in-slot and three
//! capability levels.
//!
//! This crate never downloads weights, never probes, never imports a model and
//! never touches profiles or the router. Import stays an explicit action in
//! `newton-api`.

pub mod budget;
pub mod capability;
pub mod discovery;
pub mod fake_hub;
pub mod hub;
pub mod store;
pub mod types;

pub use budget::{BudgetError, BudgetErrorKind, StoreBudget};
pub use capability::{
    derive_from_header, from_card_claims, profile_from, tokenizer_status, CARD_CONFIDENCE,
    HEADER_CONFIDENCE,
};
pub use discovery::{
    filter_models, CatalogHub, DiscoveryFilter, HubError, HubModel, HubModelMetadata, HubPage,
};
pub use fake_hub::FakeHub;
pub use hub::{
    add_metadata, catalog_entry_with_fit, curated_filter, fetch_metadata, fit_verdict_for,
    next_cursor_from_link, select_artifact, DiscoverReport, FetchedMetadata, HubHttpClient,
    UnavailableHub, CLEAN_MAX_PERCENT, CURATED_AUTHORS, CURATED_LIBRARIES, CURATED_TAGS,
    MARGINAL_MAX_PERCENT, MAX_CANDIDATES,
};
pub use store::{blob_path, CatalogStore, BLOBS_DIR};
pub use types::{
    CapabilityClaim, CapabilityProfile, CapabilitySource, CatalogEntry, CatalogFile,
    DiscoveryCounters, DiscoveryRun, status_for_run, FailedCandidate, FailureKind, FitVerdict,
    GgufHeaderSummary, HardwareSnapshot, RamKind, ResumeNote, RunStatus, RunSummary, SkipReason,
    SkippedCandidate, SpeculativeStatus, StoreStatus, TokenizerIdentity, TruncatedReason,
    VramCapSource, VramKind, FIT_BASIS_VERSION, METADATA_BYTES_BASE, METADATA_BYTES_PER_FILE,
};
