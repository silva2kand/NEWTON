//! Catalog records. Every field is metadata: no weight bytes live here.
//!
//! Card claims are `Declared`. Values read from the GGUF header are
//! `DerivedFromMetadata`. `Measured` stays empty in Phase 1.

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CatalogFile {
    pub filename: String,
    pub size_bytes: u64,
    pub sha256: Option<String>,
    pub is_gguf: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GgufHeaderSummary {
    pub architecture: String,
    pub block_count: u32,
    pub expert_count: Option<u32>,
    pub expert_used_count: Option<u8>,
    pub head_count: u32,
    pub head_count_kv: u32,
    pub embedding_length: u32,
    pub context_length: u32,
    pub quant_type: String,
    pub tensor_count: u32,
    pub total_bytes: u64,
    /// Present only when the header carries a tokenizer hash.
    pub tokenizer_hash: Option<String>,
    pub vocab_size: Option<u64>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TokenizerIdentity {
    pub tokenizer_hash: String,
    pub vocab_size: u64,
    pub model_type: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "state", rename_all = "snake_case")]
pub enum SpeculativeStatus {
    Compatible,
    Incompatible { reason: String },
    /// The header did not carry a tokenizer identity. Never guess.
    Unknown,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CapabilitySource {
    /// A model card says so. It is a hint, not a fact.
    Declared,
    /// Read from the GGUF header.
    DerivedFromMetadata,
    /// Produced by a probe run. Always empty in Phase 1.
    Measured,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CapabilityClaim {
    pub name: String,
    pub source: CapabilitySource,
    pub confidence: f32,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct CapabilityProfile {
    pub declared: Vec<CapabilityClaim>,
    pub derived: Vec<CapabilityClaim>,
    pub measured: Vec<CapabilityClaim>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum StoreStatus {
    /// Known from the Hub only. No local file, no models row.
    CatalogOnly,
    Imported { model_id: u64 },
    /// A newer revision replaced this one in its slot.
    Superseded,
}

/// What the VRAM number means. The panel must say it; never show a bare
/// VRAM figure.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum VramKind {
    /// The GPU's total memory.
    #[default]
    Total,
    /// Free memory at the probe.
    Free,
    /// A budget below total, after a user or default cap.
    UsableCap,
}

/// Where a usable cap came from. `None` means the value is measured, not a cap.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VramCapSource {
    UserSet,
    Default,
    Auto,
}

/// What the RAM budget means.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum RamKind {
    /// Free RAM at the probe. Includes reclaimable cache.
    #[default]
    Free,
    /// Total RAM with a fixed margin removed.
    TotalMinusMargin,
}

/// The fit basis the run used. A change to the RAM or VRAM term must bump
/// this, so old runs stay comparable.
pub const FIT_BASIS_VERSION: u32 = 1;

/// One candidate's fit verdict. `Clean` and `Marginal` are fits; `NoFit` is
/// not; `Unknown` means the probe returned no RAM size.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum FitVerdict {
    #[default]
    Unknown,
    Clean,
    /// 70–90% of the budget: may be slow at load, or need a smaller context.
    Marginal,
    /// Over 90% of the budget, or over the budget itself.
    NoFit,
}

/// The hardware view behind one batch of fit verdicts. It is stored once on
/// the run: every entry in a run shares it. One probe invocation, not a
/// continuous reading; the RAM and VRAM reads can have a small skew.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(default)]
pub struct HardwareSnapshot {
    pub ram_total_bytes: u64,
    /// The RAM term the verdict used. Its meaning is `ram_kind`.
    pub ram_budget_bytes: u64,
    pub ram_kind: RamKind,
    /// The selected GPU's total memory, when it reports one.
    pub vram_total_bytes: Option<u64>,
    /// The VRAM term the verdict used. Its meaning is `vram_kind`.
    pub vram_budget_bytes: Option<u64>,
    pub vram_kind: VramKind,
    /// Source of a cap. `None` when `vram_budget_bytes` is measured free/total.
    pub vram_cap_source: Option<VramCapSource>,
    /// The GPU the VRAM numbers describe.
    pub gpu_name: Option<String>,
    pub cpu_threads: u32,
    /// Unix milliseconds of that probe invocation.
    pub captured_at: String,
}

impl HardwareSnapshot {
    /// The ceiling one model must fit under: the RAM budget plus the VRAM
    /// budget. Each term keeps its own kind, so a reader can tell a free
    /// reading from a cap.
    pub fn budget_bytes(&self) -> u64 {
        self.ram_budget_bytes
            .saturating_add(self.vram_budget_bytes.unwrap_or(0))
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CatalogEntry {
    /// Stable id, for example `hf:Qwen/Qwen2.5-3B-Instruct`.
    pub catalog_id: String,
    /// Slot name shared by revisions, for example `qwen2.5-3b-instruct`.
    pub logical_model: String,
    pub repo_id: String,
    pub revision: String,
    pub superseded_revision: Option<String>,
    pub last_modified: String,
    pub license: Option<String>,
    pub file_list: Vec<CatalogFile>,
    /// Bytes the selected artifact set would use on disk. The catalog
    /// records this even when the weights do not fit. Phase 1 never
    /// downloads them.
    pub estimated_weight_bytes: u64,
    /// Clean or marginal fits; NoFit does not; Unknown means the hardware
    /// probe returned no RAM size. The run holds the snapshot behind it.
    #[serde(default)]
    pub fit_verdict: FitVerdict,
    /// Set when the weights do not fit the current hardware. The entry is
    /// still recorded and shown.
    pub large_candidate_warning: Option<String>,
    pub gguf_header: Option<GgufHeaderSummary>,
    pub tokenizer_identity: Option<TokenizerIdentity>,
    pub speculative_compatible: SpeculativeStatus,
    pub capability_profile: CapabilityProfile,
    pub store_status: StoreStatus,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum RunStatus {
    #[default]
    Complete,
    Partial,
    Failed,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TruncatedReason {
    MaxCandidates,
    MaxPages,
    Deadline,
    RateLimited,
}

/// Why a candidate was not written.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SkipReason {
    /// An embedding model. Phase 1 catalogs chat models only: these repos have
    /// no chat template in the form a chat model needs.
    EmbeddingModelNotChatCompatible,
    /// No full GGUF artifact with a known size.
    IncompleteArtifact,
    /// The metadata budget is full.
    BudgetFull,
    /// Another model already owns the slot.
    SlotConflict,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SkippedCandidate {
    pub repo_id: String,
    pub reason: SkipReason,
}

/// Why a candidate's metadata could not be read.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FailureKind {
    HubUnreachable,
    HubStatus,
    Decode,
    RateLimited,
    Unknown,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FailedCandidate {
    pub repo_id: String,
    pub kind: FailureKind,
}

/// What the next Discover will do with the stored cursor.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum ResumeNote {
    Resume,
    /// No usable cursor. The next Discover starts over.
    NoResumePoint,
    /// Nothing to say, for a complete run.
    #[default]
    NoResumeClaim,
}

/// The counters one run must satisfy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub struct DiscoveryCounters {
    pub seen: u32,
    /// Rows stored, including no-fit rows and replaced rows.
    pub added: u32,
    /// Rows that did not exist before this run.
    pub added_new: u32,
    /// Rows that replaced an older revision in the same slot.
    pub replaced: u32,
    pub skipped: u32,
    pub failed: u32,
    /// Entries among `added` whose weights do not fit.
    pub no_fit: u32,
    /// Entries among `added` that fit only at 70–90% of the budget. Disjoint
    /// from `no_fit`.
    #[serde(default)]
    pub marginal: u32,
}

impl DiscoveryCounters {
    /// Check every identity in one place.
    pub fn check(&self) -> Result<(), String> {
        if self.seen != self.added + self.skipped + self.failed {
            return Err("seen != added + skipped + failed".into());
        }
        if self.no_fit > self.added {
            return Err("no_fit > added".into());
        }
        if self.marginal > self.added {
            return Err("marginal > added".into());
        }
        if self.no_fit.saturating_add(self.marginal) > self.added {
            return Err("no_fit + marginal > added".into());
        }
        if self.replaced > self.added {
            return Err("replaced > added".into());
        }
        if self.added != self.added_new + self.replaced {
            return Err("added != added_new + replaced".into());
        }
        Ok(())
    }
}

/// One discovery run. The counter identity is:
///
/// ```text
/// seen = written + skipped + failed
/// written = added_new + replaced
/// no_fit <= written
/// marginal <= written
/// fit_unknown <= written
/// ```
///
/// `no_fit`, `marginal` and `fit_unknown` are disjoint. `written` counts every
/// row stored, including a row that replaced an older revision and a row
/// whose weights do not fit.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
pub struct DiscoveryRun {
    pub status: RunStatus,
    pub cursor: Option<String>,
    pub candidates_seen: u32,
    pub candidates_written: u32,
    /// Rows that did not exist before this run.
    #[serde(default)]
    pub added_new: u32,
    /// Rows that replaced an older revision in the same slot.
    #[serde(default)]
    pub replaced: u32,
    pub skipped: Vec<SkippedCandidate>,
    pub failed: Vec<FailedCandidate>,
    /// A page-level error. It is not a candidate, so it stays out of the
    /// counters.
    pub page_error: Option<FailureKind>,
    pub no_fit: u32,
    /// Entries whose fit could not be judged: the probe returned no RAM size.
    /// A subset of `candidates_written`, disjoint from `no_fit`.
    #[serde(default)]
    pub fit_unknown: u32,
    /// Entries that fit at 70–90% of the budget. A subset of
    /// `candidates_written`, disjoint from `no_fit` and `fit_unknown`.
    #[serde(default)]
    pub marginal: u32,
    pub truncated_reason: Option<TruncatedReason>,
    /// The hardware view behind every fit verdict in this run.
    #[serde(default)]
    pub hardware_snapshot: HardwareSnapshot,
    /// The fit basis version. Bump it when the RAM or VRAM term changes.
    #[serde(default = "default_fit_basis_version")]
    pub fit_basis_version: u32,
}

fn default_fit_basis_version() -> u32 {
    FIT_BASIS_VERSION
}

/// The status, derived from the counters and the stop reason.
pub fn status_for_run(run: &DiscoveryRun) -> RunStatus {
    if run.candidates_written == 0
        && (run.page_error.is_some() || !run.failed.is_empty())
    {
        return RunStatus::Failed;
    }
    let complete = run.truncated_reason.is_none()
        && run.cursor.is_none()
        && run.skipped.is_empty()
        && run.failed.is_empty()
        && run.page_error.is_none()
        && run.no_fit == 0
        && run.fit_unknown == 0
        && run.candidates_written == run.candidates_seen;
    if complete {
        RunStatus::Complete
    } else {
        RunStatus::Partial
    }
}

impl DiscoveryRun {
    /// The counters this run must satisfy.
    pub fn counters(&self) -> DiscoveryCounters {
        DiscoveryCounters {
            seen: self.candidates_seen,
            added: self.candidates_written,
            added_new: self.added_new,
            replaced: self.replaced,
            skipped: self.skipped.len() as u32,
            failed: self.failed.len() as u32,
            no_fit: self.no_fit,
            marginal: self.marginal,
        }
    }

    /// Only a page, deadline or rate-limit stop leaves a useful start point.
    /// A full candidate list starts over.
    pub fn resume_cursor(&self) -> Option<String> {
        match self.truncated_reason {
            Some(
                TruncatedReason::MaxPages
                | TruncatedReason::Deadline
                | TruncatedReason::RateLimited,
            ) => self.cursor.clone(),
            _ => None,
        }
    }

    /// The one decision the panel and the Discover notice both use.
    pub fn resume_note(&self) -> ResumeNote {
        if self.status == RunStatus::Complete {
            return ResumeNote::NoResumeClaim;
        }
        if self.resume_cursor().is_some() {
            ResumeNote::Resume
        } else {
            ResumeNote::NoResumePoint
        }
    }
}

/// The run as the API serves it: the record plus the resume decision.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct RunSummary {
    #[serde(flatten)]
    pub run: DiscoveryRun,
    pub resume: ResumeNote,
}

impl DiscoveryRun {
    pub fn summary(&self) -> RunSummary {
        RunSummary {
            run: self.clone(),
            resume: self.resume_note(),
        }
    }
}

/// Bytes one catalog row costs in the catalog store. This is a metadata
/// estimate, not a weight size.
pub const METADATA_BYTES_BASE: u64 = 512;
pub const METADATA_BYTES_PER_FILE: u64 = 256;

impl CatalogEntry {
    /// Bytes this entry adds to the catalog metadata budget.
    pub fn added_bytes(&self) -> u64 {
        METADATA_BYTES_BASE
            .saturating_add(METADATA_BYTES_PER_FILE.saturating_mul(self.file_list.len() as u64))
    }
}
