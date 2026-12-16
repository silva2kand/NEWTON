use std::collections::{BTreeMap, HashMap};
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use newton_backends::BackendRegistry;
use newton_core::{
    ArtifactId, BackendCandidate, BackendError, BackendFailure, ClaimInput,
    DraftIncompatibilityReason, HardwareInfo, HardwareSnapshot, InferenceBackend, KvCacheType,
    ModelArtifact, ModelHandle, ModelId, ModelLoadConfig, ModelProvenance,
    PlacementPlan, PlacementRequest, RefusalPolicy, RegisteredModel, ResourceScheduler,
    RuntimeResourceDelta, ScheduleRequest, SpeculativeClaimInput, SpeculativeIntent,
    SpeculativePlan, TargetClaimInput, TokenizerWarning,
};
use newton_models::{
    draft_kv_per_token_bytes_from_info, read_gguf_info, requirements, ArchiveReason, ArtifactRecord,
    FreeMemory, ModelError, ModelRecord, ModelStore, MoePlanInput, OutcomeStage, OutcomeStatus,
    PeakMeasurementSource, PlanErrorKind, PlanOutcomeFinish, PlanOutcomeStart, Profile,
    RestoreEventInput, RunRecordInput,
};
use newton_moe::{
    disabled_plan, plan_expert_cache, ExpertCacheBudgetCap, ExpertCacheBudgetPolicy,
    ExpertCacheEnforcement, ExpertCacheMode, ExpertCachePlan, ExpertHistory,
    InMemoryExpertHistory, MoeMetadata,
};
use newton_scheduler::{claim_for, target_overhead, AdmissionScheduler, ClaimRejection};
use serde_json::{json, Value};
use tokio::sync::{Mutex, OwnedSemaphorePermit, RwLock, RwLockReadGuard, Semaphore};
use tokio_util::sync::CancellationToken;

use crate::error::ApiError;

/// The draft half of a loaded speculative model. It has the same stop and
/// liveness surface as the target, so engine off uses one stop path.
#[derive(Clone)]
pub struct DraftBackend {
    pub backend: Arc<dyn InferenceBackend>,
    pub handle: ModelHandle,
}

impl DraftBackend {
    pub async fn force_stop(&self) -> newton_core::Result<()> {
        self.backend.force_stop().await
    }

    pub fn process_alive(&self) -> bool {
        self.backend.process_alive()
    }
}

/// Sends when the start is fully stopped. A drop guard covers every early
/// return and a panic; the owner drops it last, after the row is written.
struct StartDone(Option<tokio::sync::oneshot::Sender<()>>);

impl Drop for StartDone {
    fn drop(&mut self) {
        if let Some(done) = self.0.take() {
            let _ = done.send(());
        }
    }
}

#[derive(Clone)]
pub struct LoadedModel {
    pub record: ModelRecord,
    pub plan: PlacementPlan,
    pub backend_name: String,
    pub handle: ModelHandle,
    pub backend: Arc<dyn InferenceBackend>,
    pub reservation_id: String,
    /// Registry variant used for this load, when the profile named one.
    pub variant_id: Option<String>,
    /// Content-addressed artifact row used for this load.
    pub artifact_id: String,
    /// Descriptive weight label from the variant row. It is not an engine
    /// switch, so Newton does not send it to the backend.
    pub refusal_policy: Option<String>,
    /// Expert-cache request for this load. A plan is ledger-reserved only when
    /// `enforcement` says so.
    pub moe_plan: ExpertCachePlan,
    /// Telemetry row for the MoE plan, when it was recorded.
    pub moe_plan_id: Option<i64>,
    /// Draft handle when speculative decoding is active.
    pub draft_handle: Option<ModelHandle>,
    /// Draft backend reference. It is the same backend object when the draft
    /// runs in the target process. It exists so off can stop both sides.
    pub draft_backend: Option<DraftBackend>,
    /// Content-addressed draft artifact row.
    pub draft_artifact_id: Option<String>,
    /// The admitted speculative request. None when speculative is off.
    pub draft_plan: Option<SpeculativePlan>,
    /// The largest context this load's placement could hold under the
    /// headroom rule, computed from the admission probe and the model's KV
    /// geometry. It is the honest per-model ceiling the chat gate refuses
    /// beyond; a later load recomputes it against the card of that moment.
    pub max_context_fit_tokens: u32,
}

/// A load attempt owns one outcome row from before verification until the
/// backend is active or the attempt fails. The drop guard is the final safety
/// net: no terminal load path may leave no record.
/// One verified draft artifact and its GGUF-derived KV cost. The artifact row
/// is the source of truth for bytes and tokenizer identity.
struct DraftResolution {
    artifact: ArtifactRecord,
    kv_per_token_bytes: u64,
}

struct LoadAttempt {
    models: Arc<ModelStore>,
    outcome_id: i64,
    model_id: i64,
    stage: OutcomeStage,
    finished: bool,
    error_kind: Option<PlanErrorKind>,
    actual_sha256: Option<String>,
    warnings: Vec<String>,
    draft_artifact_sha256: Option<String>,
    load_free: Option<FreeMemory>,
}

impl LoadAttempt {
    fn start(
        models: Arc<ModelStore>,
        record: &ModelRecord,
        admission_free: Option<FreeMemory>,
    ) -> Result<Self, ApiError> {
        let outcome_id = models.start_plan_outcome(&PlanOutcomeStart {
            plan_signature: format!("load:model{}", record.id),
            model_id: Some(record.id),
            variant_id: None,
            stage: OutcomeStage::Verification,
            // The artifact is unknown until resolution succeeds. An early
            // failure must keep it empty, not guess from the model row.
            artifact_id: None,
            expected_sha256: None,
            moe_plan_id: None,
            moe_cap_reason: None,
            started_at: now_secs() as i64,
        })?;
        if let Err(error) = models.set_plan_outcome_admission_free(outcome_id, admission_free) {
            tracing::warn!(error = %error, "could not persist the admission free memory");
        }
        Ok(Self {
            models,
            outcome_id,
            model_id: record.id,
            stage: OutcomeStage::Verification,
            finished: false,
            error_kind: None,
            actual_sha256: None,
            warnings: Vec::new(),
            draft_artifact_sha256: None,
            load_free: None,
        })
    }

    fn set_stage(&mut self, stage: OutcomeStage) {
        self.stage = stage;
    }

    fn set_identity(
        &mut self,
        artifact_id: &str,
        expected_sha256: &str,
        variant_id: Option<&str>,
    ) -> Result<(), ApiError> {
        self.models
            .set_plan_outcome_identity(
                self.outcome_id,
                self.model_id,
                artifact_id,
                expected_sha256,
                variant_id,
            )
            .map_err(ApiError::from)?;
        Ok(())
    }

    fn set_warnings(&mut self, warnings: Vec<String>) {
        self.warnings = warnings;
    }

    fn set_draft_artifact(&mut self, sha256: Option<String>) {
        self.draft_artifact_sha256 = sha256;
    }

    /// The free reading after the backend reported the model loaded.
    fn set_load_free(&mut self, free: Option<FreeMemory>) {
        self.load_free = free;
    }

    fn set_plan(
        &mut self,
        signature: &str,
        moe_plan_id: Option<i64>,
        moe_cap_reason: Option<&str>,
    ) {
        if let Err(error) = self.models.set_plan_outcome_plan(
            self.outcome_id,
            signature,
            moe_plan_id,
            moe_cap_reason,
        ) {
            tracing::warn!(error = %error, "could not link the load outcome to its plan");
        }
    }

    fn fail(
        &mut self,
        error_kind: PlanErrorKind,
        stage: OutcomeStage,
        actual_sha256: Option<String>,
    ) {
        self.error_kind = Some(error_kind);
        self.stage = stage;
        self.actual_sha256 = actual_sha256;
        self.finish(OutcomeStatus::Failed);
    }

    /// An admission reject. The row keeps the reason in `error_kind` and
    /// uses the canonical `rejected` status and outcome.
    fn reject(
        &mut self,
        error_kind: PlanErrorKind,
        stage: OutcomeStage,
        actual_sha256: Option<String>,
    ) {
        self.error_kind = Some(error_kind);
        self.stage = stage;
        self.actual_sha256 = actual_sha256;
        self.finish(OutcomeStatus::Rejected);
    }

    fn complete(&mut self) {
        self.stage = OutcomeStage::Active;
        self.finish(OutcomeStatus::Ok);
    }

    fn finish(&mut self, status: OutcomeStatus) {
        if self.finished {
            return;
        }
        self.finished = true;
        // Every terminal admission row is a reject, including a dropped load.
        let status = if self.stage == OutcomeStage::Admission {
            OutcomeStatus::Rejected
        } else {
            status
        };
        // The outcome column uses the same four words as the status column.
        // The reason stays in `error_kind`.
        let outcome = status.as_str().to_string();
        if let Err(error) = self
            .models
            .set_plan_outcome_warnings(self.outcome_id, &self.warnings)
        {
            tracing::warn!(error = %error, "could not persist outcome warnings");
        }
        if let Err(error) = self
            .models
            .set_plan_outcome_draft_artifact(self.outcome_id, self.draft_artifact_sha256.as_deref())
        {
            tracing::warn!(error = %error, "could not persist the draft artifact identity");
        }
        if let Err(error) = self
            .models
            .set_plan_outcome_load_free(self.outcome_id, self.load_free)
        {
            tracing::warn!(error = %error, "could not persist the load free memory");
        }
        // A cancelled load has one knowable origin: the owner dropped the
        // attempt, so the requesting task is gone. `unknown` is a write-time
        // failure now, not a stored value.
        let cancel_reason = (status == OutcomeStatus::Cancelled)
            .then(|| crate::terminal::CancelReason::ClientDisconnect.as_str().to_string());
        let error_kind = if status == OutcomeStatus::Cancelled {
            None
        } else {
            self.error_kind
        };
        let finish = PlanOutcomeFinish {
            status,
            stage: self.stage,
            outcome,
            error_kind,
            cancel_reason,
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
            actual_sha256: self.actual_sha256.clone(),
            finished_at: now_secs() as i64,
        };
        if let Err(error) = self.models.finish_plan_outcome(self.outcome_id, &finish) {
            tracing::warn!(error = %error, "could not finish load plan outcome");
        }
    }
}

impl Drop for LoadAttempt {
    fn drop(&mut self) {
        if !self.finished {
            // A dropped load future means the attempt was cancelled, not that
            // the backend exited. Explicit backend exits call fail() first.
            let error_kind = self.error_kind.unwrap_or(PlanErrorKind::Cancelled);
            self.error_kind = Some(error_kind);
            self.finish(OutcomeStatus::Cancelled);
        }
    }
}

impl LoadedModel {
    pub fn summary(&self) -> Value {
        json!({
            "model": self.record,
            "backend": self.backend_name,
            "handle": self.handle,
            "plan": self.plan,
            "reservation_id": self.reservation_id,
            "artifact_id": self.artifact_id,
            "variant_id": self.variant_id,
            "refusal_policy": self.refusal_policy,
            "moe_plan": self.moe_plan,
            "moe_plan_id": self.moe_plan_id,
            "draft_artifact_id": self.draft_artifact_id,
            "draft_plan": self.draft_plan,
        })
    }
}

/// Engine lifecycle. The allowed transitions are:
///
/// ```text
/// on --off--> stopping --cancelled + unloaded--> off
/// off --on--> starting --load ready--> on
/// starting --off--> cancel the load, force-stop, off
/// starting --on--> 409 engine_starting
/// stopping --on--> 409 engine_stopping
/// error --off--> retry the stop, then off
/// error --on--> 503 engine_error
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "lowercase")]
pub enum EngineState {
    On,
    Off,
    Starting,
    Stopping,
    /// Engine off could not stop the backend or a run. Reservations stay.
    Error,
}

impl EngineState {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::On => "on",
            Self::Off => "off",
            Self::Starting => "starting",
            Self::Stopping => "stopping",
            Self::Error => "error",
        }
    }
}

#[derive(Clone)]
pub(crate) struct ActiveGeneration {
    pub cancel: CancellationToken,
    /// Single writer for this run's terminal row.
    pub resolver: Arc<crate::terminal::TerminalResolver>,
    /// Set by engine off after a forced stop. The run guard must not write a
    /// terminal row for an abandoned generation.
    pub abandoned: Arc<AtomicBool>,
}

/// The error one probe invocation can return. It is a message, not a stale
/// reading: a failed probe must never fall back to the startup snapshot.
pub type ProbeError = String;

/// A fresh hardware reading. Discovery and import call this when they make
/// fit verdicts; tests can inject a fixed reading or a typed error.
/// A refusal that follows a peer check must say what the operator could do:
/// which peer, on which port, and which flag would let Newton ask it. Without
/// that the user sees `insufficient_vram` and has no next step.
fn with_peer_yield_hints(
    error: ApiError,
    report: &Option<crate::peer_yield::YieldReport>,
) -> ApiError {
    let Some(report) = report else {
        return error;
    };
    // The row is the report itself, so it goes on every refusal a peer check
    // preceded -- including one where no peer had anything to give back. The
    // hints are the act-on-it part, so they are only there when a holder is.
    let mut details = vec![("peer_yield".to_string(), report.row_json())];
    if let Some(hints) = report.refusal_hints_json() {
        details.push(("peer_yield_hints".to_string(), hints));
        // The sentence form is for a log line; the structured form is what a
        // client reads to offer "unload <peer> and retry".
        let lines = report.refusal_hints();
        if !lines.is_empty() {
            details.push((
                "peer_yield_hint_lines".to_string(),
                serde_json::json!(lines),
            ));
        }
    }
    error.with_details(details)
}

/// A refusal a peer could help with: the claim was short of memory, not of a
/// capability or a context window.
fn is_memory_refusal(code: &str) -> bool {
    matches!(
        code,
        "insufficient_vram" | "insufficient_ram" | "insufficient_resources" | "out_of_memory"
    )
}

/// What a planning refusal says is missing, in the shape the yielder takes.
/// The resource matters: a RAM refusal that asked only about VRAM would name a
/// peer for the wrong memory, and a release of VRAM would not count as a
/// release. None when the refusal carries no arithmetic to stand on, so no
/// peer is named on a guess.
fn planning_shortfall(
    code: &str,
    details: &std::collections::BTreeMap<String, serde_json::Value>,
) -> Option<crate::peer_yield::Shortfall> {
    use crate::peer_yield::shortfall_for;
    let shortfall = match code {
        "insufficient_ram" => {
            let required = details.get("required_bytes")?.as_u64()?;
            let available = details.get("available_bytes")?.as_u64()?;
            shortfall_for((0, required), (0, available))
        }
        "insufficient_resources" => {
            let required = (
                details.get("required_vram_bytes")?.as_u64()?,
                details.get("required_ram_bytes")?.as_u64()?,
            );
            let available = (
                details.get("available_vram_bytes")?.as_u64()?,
                details.get("available_ram_bytes")?.as_u64()?,
            );
            shortfall_for(required, available)
        }
        _ => {
            let required = details.get("required_bytes")?.as_u64()?;
            let available = details.get("available_bytes")?.as_u64()?;
            shortfall_for((required, 0), (available, 0))
        }
    };
    shortfall.needs_yield().then_some(shortfall)
}

#[cfg(test)]
mod peer_yield_refusal_tests {
    use super::*;
    use crate::peer_yield::{
        PeerKind, PeerYieldEvent, YieldMethod, YieldOutcome, YieldReport,
    };

    fn report(event: PeerYieldEvent) -> Option<YieldReport> {
        Some(YieldReport {
            needed_vram_bytes: 6 << 30,
            needed_ram_bytes: 0,
            free_vram_before_bytes: 544 << 20,
            free_vram_after_bytes: 544 << 20,
            free_ram_before_bytes: 8 << 30,
            free_ram_after_bytes: 8 << 30,
            sufficient: false,
            events: vec![event],
        })
    }

    /// A RAM refusal must ask for RAM. Asking only about VRAM would name a
    /// peer for the wrong memory, and a VRAM release would not count.
    #[test]
    fn a_ram_refusal_asks_for_ram_and_a_refusal_with_no_numbers_asks_nobody() {
        let details = std::collections::BTreeMap::from([
            ("required_bytes".to_string(), json!(13523u64 << 20)),
            ("available_bytes".to_string(), json!(217u64 << 20)),
        ]);
        let shortfall =
            planning_shortfall("insufficient_ram", &details).expect("a RAM shortfall");
        assert_eq!(shortfall.vram_bytes, 0);
        assert_eq!(shortfall.ram_bytes, (13523 - 217) << 20);
        assert!(shortfall.needs_yield());

        let shortfall =
            planning_shortfall("insufficient_vram", &details).expect("a VRAM shortfall");
        assert_eq!(shortfall.vram_bytes, (13523 - 217) << 20);
        assert_eq!(shortfall.ram_bytes, 0);

        // No arithmetic, no guess: the sentence alone names no peer.
        assert!(
            planning_shortfall("insufficient_ram", &Default::default()).is_none(),
            "a refusal with no bytes must not invent a shortfall"
        );
    }

    fn event(outcome: YieldOutcome) -> PeerYieldEvent {
        PeerYieldEvent {
            peer: PeerKind::LlamaServer,
            port: 8620,
            image: None,
            method: YieldMethod::ProcessStop,
            outcome,
            failure: None,
            bytes_freed_vram: 0,
            bytes_freed_ram: 0,
            vram_free_before_bytes: 544 << 20,
            vram_free_after_bytes: 544 << 20,
            ram_free_before_bytes: 8 << 30,
            ram_free_after_bytes: 8 << 30,
            vram_moved: false,
            ram_moved: false,
            timed_out: false,
            asked: true,
            detail: String::new(),
        }
    }

    /// A peer that had nothing loaded gives no holder, but the refusal still
    /// says a peer check ran: the row is the audit trail, and dropping it
    /// would make "no peer was in the way" and "no peer was checked" look the
    /// same.
    #[test]
    fn a_nothing_to_unload_report_keeps_the_row_and_drops_the_hints() {
        let report = report(event(YieldOutcome::NothingToUnload));
        assert!(report.as_ref().unwrap().refusal_hints_json().is_none());

        let error = with_peer_yield_hints(
            ApiError::new(
                axum::http::StatusCode::CONFLICT,
                "insufficient_vram",
                "not enough free VRAM",
            ),
            &report,
        );

        let row = error
            .details
            .get("peer_yield")
            .expect("the report is attached even with no holder");
        assert_eq!(row["resource"], "VRAM");
        assert_eq!(row["events"][0]["outcome"], "nothing_to_unload");
        assert!(
            !error.details.contains_key("peer_yield_hints"),
            "no holder means no hints: {:?}",
            error.details.keys().collect::<Vec<_>>()
        );
        assert!(!error.details.contains_key("peer_yield_hint_lines"));
    }

    /// A report with no events at all (the shortfall was zero) is still a
    /// report, so the row is attached and no hints are invented.
    #[test]
    fn an_empty_report_keeps_the_row_too() {
        let report = Some(YieldReport {
            needed_vram_bytes: 0,
            needed_ram_bytes: 0,
            free_vram_before_bytes: 0,
            free_vram_after_bytes: 0,
            free_ram_before_bytes: 0,
            free_ram_after_bytes: 0,
            sufficient: true,
            events: Vec::new(),
        });
        let error = with_peer_yield_hints(
            ApiError::new(
                axum::http::StatusCode::CONFLICT,
                "insufficient_vram",
                "not enough free VRAM",
            ),
            &report,
        );
        assert!(error.details.contains_key("peer_yield"));
        assert!(!error.details.contains_key("peer_yield_hints"));
    }
}

pub type HardwareProbe = Arc<
    dyn Fn() -> std::pin::Pin<Box<dyn std::future::Future<Output = Result<HardwareInfo, ProbeError>> + Send>>
        + Send
        + Sync,
>;

/// The context this card can serve for a model right now, from the same
/// arithmetic an admission rejection carries. The trained context is
/// metadata; this is the fact the panel shows.
#[derive(Debug, Clone, PartialEq, serde::Serialize)]
#[serde(tag = "fits", rename_all = "snake_case")]
pub enum FitHereContext {
    /// The largest context the fit ladder admits at the current reading.
    /// The same number `largest_fitting_context` would name in a rejection.
    Fits {
        ctx: u32,
        kv_kind: KvCacheType,
        /// The artifact's whole size across verified shards: what the
        /// panel shows as Size.
        #[serde(default)]
        total_artifact_bytes: u64,
        /// What the fit check consumed: the backend's resident budget when
        /// it declares mmap (the streamed remainder never has to fit),
        /// the whole artifact otherwise.
        #[serde(default)]
        fit_input_bytes: u64,
    },
    /// The mmap path: the engine holds a resident tier and streams the
    /// rest from disk, so "fits" and "the whole model is resident" are
    /// different claims. The verdict carries both numbers, and the panel
    /// renders "fits with SSD streaming at ctx N (X GB resident, Y GB
    /// streamed)".
    FitsStreaming {
        ctx: u32,
        kv_kind: KvCacheType,
        total_artifact_bytes: u64,
        resident_bytes: u64,
        streamed_bytes: u64,
    },
    /// The weights alone exceed the card's usable VRAM: no context helps.
    WeightsDoNotFit {
        weights_bytes: u64,
        usable_vram_bytes: u64,
    },
    /// No trustworthy reading: never fall back to the trained number.
    Unknown {
        reason: String,
    },
}

pub struct AppState {
    pub hardware: HardwareInfo,
    pub snapshot: HardwareSnapshot,
    /// Set only by newtond's QA cap (`NEWTON_FREE_MEMORY_CAP_BYTES`). A client
    /// that shows a fit verdict must be able to say the reading behind it is
    /// capped, or a synthetic floor reads as "this machine has 256 MiB".
    pub memory_cap_bytes: Option<u64>,
    /// Set only by newtond's VRAM ceiling (`NEWTON_VRAM_CAP_BYTES`). The whole
    /// point of that knob is a card shared with other engines, so a client
    /// reading a fit verdict has to see the ceiling the verdict used.
    pub vram_cap_bytes: Option<u64>,
    /// `NEWTON_ALLOW_SPLIT_PLACEMENT`: kept so the scheduler can be rebuilt
    /// when another knob is set after it.
    pub split_placement: bool,
    /// Production reads the live machine; tests inject a fixed snapshot.
    pub hardware_probe: HardwareProbe,
    pub backends: BackendRegistry,
    pub models: Arc<ModelStore>,
    pub scheduler: Arc<dyn ResourceScheduler>,
    /// Phase 1 catalog: metadata only, never auto-imports or auto-loads.
    pub catalog: std::sync::Mutex<newton_model_catalog::CatalogStore>,
    /// The one Hub boundary. Tests inject a fake here.
    pub catalog_hub: Arc<dyn newton_model_catalog::CatalogHub>,
    /// One Hub discovery at a time. The permit is owned by the fetch task, so
    /// a cancelled request cannot free the slot while the fetch still runs.
    discovery_gate: Arc<Semaphore>,
    pub loaded: RwLock<Option<LoadedModel>>,
    /// The one perception sidecar. Its presence is the RAM claim.
    pub perception: RwLock<Option<Arc<crate::perception::PerceptionSidecar>>>,
    pub active_embed: Mutex<Option<Arc<crate::perception::ActiveEmbed>>>,
    perception_config: crate::perception::PerceptionConfig,
    /// The sidecar that is still loading. Engine off cancels it and waits for
    /// its `done` signal before it reports off. The tuple is (cancel token,
    /// done receiver); the matching sender lives in StartDone.
    perception_start: std::sync::Mutex<Option<(CancellationToken, tokio::sync::oneshot::Receiver<()>)>>,
    perception_gate: Mutex<()>,
    pub started_at: u64,
    pub moe_history: Arc<InMemoryExpertHistory>,
    pub moe_policy: ExpertCacheBudgetPolicy,
    /// Last measured backend delta. Run recording consumes it from the backend
    /// and keeps a copy for `GET /v1/newton/resource-delta`.
    pub last_resource_delta: std::sync::Mutex<Option<RuntimeResourceDelta>>,
    /// The largest prompt this process has read. A later load keeps at least
    /// this much context, so a long agent prompt pays one reload, not one per
    /// model switch.
    prompt_context_floor: std::sync::Mutex<u32>,
    load_lock: Mutex<()>,
    /// Cancellation tokens for generations that have not reached a terminal
    /// state. The key is the plan-outcome id, which is stable before the first
    /// token and can be used to link the cancel to telemetry.
    active_generations: std::sync::Mutex<HashMap<i64, ActiveGeneration>>,
    engine: RwLock<EngineState>,
    engine_started_at: std::sync::Mutex<u64>,
    /// How long engine off waits for cancelled runs before it forces a stop.
    engine_off_timeout: std::sync::Mutex<Duration>,
    /// Token for the load that is in progress. Engine off cancels it.
    startup_cancel: std::sync::Mutex<Option<CancellationToken>>,
    /// Serializes engine transitions. Loads use `load_lock`; engine off sets
    /// `Stopping` before it waits for that lock, so no new load can slip in.
    engine_transition: Mutex<()>,
    /// Optional API token. When set, every request must carry it in the
    /// `Authorization: Bearer <token>` or `X-API-Key` header. None means open.
    pub api_token: Option<String>,
    /// Opt-in graceful yield of peer engines. None means the feature is off,
    /// which is the default: asking another application's engine to release
    /// is a user decision, not a hidden one.
    pub peer_yielder: Option<Arc<crate::peer_yield::PeerEngineYielder>>,
}

impl AppState {
    pub fn new(
        hardware: HardwareInfo,
        backends: BackendRegistry,
        models: ModelStore,
        api_token: Option<String>,
    ) -> Self {
        let snapshot = HardwareSnapshot::from_hardware(&hardware);
        // Production probes the machine fresh on every admission. Unit tests
        // plan against the hardware they constructed the state with, never
        // against the machine running the test.
        let hardware_probe: HardwareProbe = if cfg!(test) {
            let owned = hardware.clone();
            Arc::new(move || {
                let owned = owned.clone();
                Box::pin(async move { Ok(owned) })
            })
        } else {
            Arc::new(|| Box::pin(async { Ok(newton_hardware::detect().await) }))
        };
        let catalog_hub: Arc<dyn newton_model_catalog::CatalogHub> =
            match newton_model_catalog::HubHttpClient::hugging_face() {
                Ok(client) => Arc::new(client),
                Err(error) => Arc::new(newton_model_catalog::UnavailableHub::new(error)),
            };
        Self {
            hardware,
            snapshot,
            memory_cap_bytes: None,
            vram_cap_bytes: None,
            split_placement: false,
            hardware_probe,
            backends,
            models: Arc::new(models),
            scheduler: Arc::new(AdmissionScheduler::new()),
            // Metadata only. Weight fit is a per-entry verdict, not a cap.
            catalog: std::sync::Mutex::new(newton_model_catalog::CatalogStore::new(
                100 * 1024 * 1024,
            )),
            catalog_hub,
            discovery_gate: Arc::new(Semaphore::new(1)),
            loaded: RwLock::new(None),
            perception: RwLock::new(None),
            active_embed: Mutex::new(None),
            perception_config: crate::perception::PerceptionConfig::default(),
            perception_start: std::sync::Mutex::new(None),
            perception_gate: Mutex::new(()),
            api_token,
            started_at: now_secs(),
            moe_history: Arc::new(InMemoryExpertHistory::default()),
            moe_policy: ExpertCacheBudgetPolicy::default(),
            last_resource_delta: std::sync::Mutex::new(None),
            prompt_context_floor: std::sync::Mutex::new(0),
            load_lock: Mutex::new(()),
            active_generations: std::sync::Mutex::new(HashMap::new()),
            engine: RwLock::new(EngineState::On),
            engine_started_at: std::sync::Mutex::new(now_secs()),
            engine_off_timeout: std::sync::Mutex::new(Duration::from_secs(5)),
            startup_cancel: std::sync::Mutex::new(None),
            engine_transition: Mutex::new(()),
            peer_yielder: None,
        }
    }

    /// Use an injected Hub, for tests. Production keeps the real HTTP client.
    pub fn with_catalog_hub(mut self, hub: Arc<dyn newton_model_catalog::CatalogHub>) -> Self {
        self.catalog_hub = hub;
        self
    }

    /// Use an injected hardware probe, for tests.
    /// The QA cap newtond applied to its readings, reported to clients so a
    /// capped number cannot pass as a measurement.
    pub fn with_memory_cap_bytes(mut self, cap: Option<u64>) -> Self {
        self.memory_cap_bytes = cap;
        self
    }

    /// The VRAM ceiling newtond applied to its readings, reported to clients
    /// for the same reason as `memory_cap_bytes`.
    pub fn with_vram_cap_bytes(mut self, cap: Option<u64>) -> Self {
        self.vram_cap_bytes = cap;
        self.rebuild_scheduler();
        self
    }

    /// The scheduler is built with the knobs this daemon runs under, so every
    /// place that sets one rebuilds it from the stored values.
    fn rebuild_scheduler(&mut self) {
        self.scheduler = Arc::new(
            AdmissionScheduler::new()
                .with_split_fallback(self.split_placement)
                .with_vram_cap(self.vram_cap_bytes),
        );
    }

    /// Let a load that named a required context fall back to a split
    /// placement when no full one fits (`NEWTON_ALLOW_SPLIT_PLACEMENT`). Off
    /// by default: a split prefill runs partly at processor rates, which is
    /// the pathology the full-placement gate exists to prevent.
    pub fn with_split_placement(mut self, allow: bool) -> Self {
        self.split_placement = allow;
        self.rebuild_scheduler();
        self
    }

    pub fn with_hardware_probe(mut self, probe: HardwareProbe) -> Self {
        self.hardware_probe = probe;
        self
    }

    /// Use another sidecar script or a slow `/embed`, for tests.
    pub fn with_perception_config(mut self, config: crate::perception::PerceptionConfig) -> Self {
        self.perception_config = config;
        self
    }

    /// One point reading of free RAM and VRAM. A failed probe gives `None`,
    /// never a stale value.
    async fn probe_free_memory(&self) -> Option<FreeMemory> {
        let hardware = (self.hardware_probe)().await.ok()?;
        Some(FreeMemory {
            ram_bytes: hardware.memory.available_bytes,
            vram_bytes: hardware
                .gpus
                .iter()
                .filter_map(|gpu| gpu.usable_vram_bytes())
                .sum(),
        })
    }

    /// Claim the single discovery slot. The returned permit is owned, so the
    /// fetch task can own it. When the fetch ends, the slot reopens.
    pub fn begin_discovery(&self) -> Result<OwnedSemaphorePermit, ApiError> {
        Arc::clone(&self.discovery_gate)
            .try_acquire_owned()
            .map_err(|_| {
                ApiError::new(
                    axum::http::StatusCode::CONFLICT,
                    "discover_in_progress",
                    "a catalog discovery is already running; wait for it to finish",
                )
            })
    }

    pub async fn engine_state(&self) -> EngineState {
        *self.engine.read().await
    }

    /// Hold this read guard from the engine check until the run registers.
    /// Engine off takes the write lock, so it cannot miss a run that is just
    /// starting.
    pub async fn engine_gate(&self) -> Result<RwLockReadGuard<'_, EngineState>, ApiError> {
        let engine = self.engine.read().await;
        if *engine == EngineState::On {
            Ok(engine)
        } else {
            Err(engine_error_for(*engine))
        }
    }

    /// `on` only permits loads. It does not start a backend process; the next
    /// load does that. It is idempotent while on. A load in progress owns the
    /// `starting` state, so `on` during it is a conflict, not a second start.
    pub async fn engine_on(&self) -> Result<Value, ApiError> {
        if *self.engine.read().await == EngineState::Starting {
            return Err(engine_starting_error());
        }
        // Do not wait for the transition lock while off owns it. A queued `on`
        // must see `stopping`, not start after off completes.
        if *self.engine.read().await == EngineState::Stopping {
            return Err(engine_stopping_error());
        }
        let _transition = self.engine_transition.lock().await;
        match *self.engine.read().await {
            EngineState::On => return Ok(self.on_report(false)),
            EngineState::Starting => return Err(engine_starting_error()),
            EngineState::Stopping => return Err(engine_stopping_error()),
            EngineState::Error => return Err(engine_error_error()),
            EngineState::Off => {}
        }
        *self.engine.write().await = EngineState::Starting;
        // Let a status request observe the transition.
        tokio::task::yield_now().await;
        *self
            .engine_started_at
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner()) = now_secs();
        *self.engine.write().await = EngineState::On;
        Ok(self.on_report(true))
    }

    fn on_report(&self, changed: bool) -> Value {
        let engine_started_at = *self
            .engine_started_at
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        json!({
            "state": "on",
            "changed": changed,
            "engine_uptime_secs": now_secs().saturating_sub(engine_started_at),
            "process_uptime_secs": now_secs().saturating_sub(self.started_at),
        })
    }

    /// Stop the runtime without stopping the HTTP listener. Active runs are
    /// cancelled first. When they do not stop in time, the backend process is
    /// killed and their rows become failed. `off` is returned only when no run
    /// and no backend process remains, so a released reservation never hides
    /// live memory.
    pub async fn engine_off(&self) -> Result<Value, ApiError> {
        let _transition = self.engine_transition.lock().await;
        let mut changed = false;
        {
            let mut engine = self.engine.write().await;
            match *engine {
                EngineState::Off => {
                    drop(engine);
                    return Ok(self.off_report(false, false, 0));
                }
                EngineState::Stopping => {}
                EngineState::On | EngineState::Starting | EngineState::Error => {
                    *engine = EngineState::Stopping;
                    changed = true;
                }
            }
        }

        // A load in progress must stop before off can unload. The backend
        // receives this token and stops any process it spawned.
        if let Some(token) = self
            .startup_cancel
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .as_ref()
        {
            token.cancel();
        }

        // Perception is a sibling process, not a chat run. Stop its tree and
        // finish its row before the claim is released.
        if let Err(message) = self.stop_perception().await {
            return Err(self.engine_off_failed(&message).await);
        }

        // A run stopped by off has one terminal kind everywhere. A load stopped
        // by off keeps `engine_stopped`; that is a different path.
        let cancelled = self
            .cancel_active_generations(Some(crate::terminal::CancelOrigin::EngineOff));
        let timeout = *self
            .engine_off_timeout
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let mut timed_out = false;
        if !cancelled.is_empty() && !self.wait_for_no_active_generations(timeout).await {
            timed_out = true;
        }

        // A load in progress gets the cancel token and returns. A new load
        // blocks here, then sees `stopping` and is rejected. A load that does
        // not finish in time makes off fail instead of hanging or lying.
        let load_wait = tokio::time::timeout(Duration::from_secs(5), self.load_lock.lock()).await;
        let _load = match load_wait {
            Ok(guard) => guard,
            Err(_) => {
                return Err(self
                    .engine_off_failed("a model load did not finish within 5 seconds")
                    .await)
            }
        };

        // Stop the loaded draft and target before the ledger is released. This
        // runs even when no run timed out: an idle draft helper can ignore
        // SIGTERM. The draft stops first, then the target.
        let loaded = self.loaded.read().await.clone();
        if let Some(model) = &loaded {
            if model.backend.process_alive()
                || model
                    .draft_backend
                    .as_ref()
                    .is_some_and(DraftBackend::process_alive)
            {
                if let Err(message) = self.force_stop_loaded(model).await {
                    tracing::error!(error = %message, "engine off could not stop the model processes");
                    return Err(self.engine_off_failed(&message).await);
                }
            }
        }
        if timed_out {
            let abandoned = self.abandon_active_generations();
            if abandoned > 0 {
                tracing::error!(abandoned, "engine off finished stuck runs as failed");
            }
            if self.active_generation_count() > 0 {
                return Err(self
                    .engine_off_failed("an active run could not be finished after the forced stop")
                    .await);
            }
        }

        if let Err(error) = self.unload_locked().await {
            return Err(self.engine_off_failed(&error.message).await);
        }

        *self.engine.write().await = EngineState::Off;
        *self
            .engine_started_at
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner()) = 0;
        Ok(self.off_report(
            changed,
            timed_out,
            self.active_generation_count(),
        ))
    }

    /// Test seam: shorten the run wait so the forced-stop path is covered.
    #[cfg(test)]
    pub(crate) fn set_engine_off_timeout(&self, timeout: Duration) {
        *self
            .engine_off_timeout
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner()) = timeout;
    }

    async fn engine_off_failed(&self, reason: &str) -> ApiError {
        *self.engine.write().await = EngineState::Error;
        ApiError::new(
            axum::http::StatusCode::INTERNAL_SERVER_ERROR,
            "engine_off_failed",
            format!("engine off did not finish: {reason}"),
        )
        .with_details([
            ("state".to_string(), json!("error")),
            ("backend_alive".to_string(), json!(true)),
            (
                "remaining_runs".to_string(),
                json!(self.active_generation_count()),
            ),
        ])
    }

    /// Stop the draft tree first, then the target tree. A shared backend object
    /// is stopped once. The caller keeps the reservation until both are dead.
    async fn force_stop_loaded(&self, model: &LoadedModel) -> Result<(), String> {
        let mut ordered: Vec<(&str, Arc<dyn InferenceBackend>)> = Vec::new();
        if let Some(draft) = &model.draft_backend {
            ordered.push(("draft", draft.backend.clone()));
        }
        ordered.push(("target", model.backend.clone()));

        let mut distinct: Vec<(&str, Arc<dyn InferenceBackend>)> = Vec::new();
        for (name, backend) in ordered {
            if distinct
                .iter()
                .any(|(_, existing)| Arc::ptr_eq(existing, &backend))
            {
                continue;
            }
            distinct.push((name, backend));
        }
        for (name, backend) in &distinct {
            if let Err(error) = backend.force_stop().await {
                return Err(format!(
                    "the {name} process tree could not be stopped: {error}"
                ));
            }
        }
        for (name, backend) in &distinct {
            let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
            while backend.process_alive() {
                if tokio::time::Instant::now() >= deadline {
                    return Err(format!(
                        "the {name} process did not exit after a forced stop"
                    ));
                }
                tokio::time::sleep(Duration::from_millis(50)).await;
            }
        }
        Ok(())
    }

    fn off_report(&self, changed: bool, timed_out: bool, remaining_runs: usize) -> Value {
        json!({
            "state": "off",
            "changed": changed,
            "timed_out": timed_out,
            "remaining_runs": remaining_runs,
            "engine_uptime_secs": 0,
            "process_uptime_secs": now_secs().saturating_sub(self.started_at),
        })
    }

    pub async fn engine_status(&self) -> Value {
        let state = self.engine_state().await;
        let loaded = self.loaded.read().await;
        let loaded_model = loaded.as_ref().map(|model| {
            json!({
                "id": model.record.id,
                "name": model.record.name,
                "artifact_id": model.artifact_id,
                "backend": model.backend_name,
            })
        });
        let loaded_variant_id = loaded
            .as_ref()
            .and_then(|model| model.variant_id.clone());
        let reservations = self.scheduler.reservations().len();
        let active_runs = self.active_generation_count();
        let engine_started_at = *self
            .engine_started_at
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let engine_uptime_secs = if state == EngineState::On {
            now_secs().saturating_sub(engine_started_at)
        } else {
            0
        };
        json!({
            "state": state.as_str(),
            "loaded_model": loaded_model,
            "loaded_variant_id": loaded_variant_id,
            "active_runs": active_runs,
            "reservations": reservations,
            // Engine uptime is time in `on` since the last off. Process uptime
            // is the lifetime of newtond and does not reset on off.
            "engine_started_at": engine_started_at,
            "engine_uptime_secs": engine_uptime_secs,
            "process_uptime_secs": now_secs().saturating_sub(self.started_at),
        })
    }

    /// A chat request rejected before generation also owns a row. Without it,
    /// telemetry misses every attempt made while the engine is off.
    pub fn reject_chat_for_engine(&self, mut error: ApiError) -> ApiError {
        let kind = match error.code.as_str() {
            "engine_off" => PlanErrorKind::EngineOff,
            "engine_error" => PlanErrorKind::EngineError,
            _ => PlanErrorKind::EngineStopping,
        };
        let outcome = self.models.start_plan_outcome(&PlanOutcomeStart {
            plan_signature: "chat:rejected".to_string(),
            model_id: None,
            variant_id: None,
            stage: OutcomeStage::Admission,
            // The artifact is unknown: no model was resolved.
            artifact_id: None,
            expected_sha256: None,
            moe_plan_id: None,
            moe_cap_reason: None,
            started_at: now_secs() as i64,
        });
        let Ok(outcome_id) = outcome else {
            if let Err(error) = outcome {
                tracing::warn!(error = %error, "could not record the rejected chat");
            }
            return error;
        };
        let finish = PlanOutcomeFinish {
            status: OutcomeStatus::Rejected,
            stage: OutcomeStage::Admission,
            outcome: "rejected".to_string(),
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
            finished_at: now_secs() as i64,
        };
        if let Err(finish_error) = self.models.finish_plan_outcome(outcome_id, &finish) {
            tracing::warn!(error = %finish_error, "could not finish the rejected chat");
            return error;
        }
        error
            .details
            .insert("outcome_id".to_string(), json!(outcome_id));
        error
    }

    /// A chat admission against a model the person archived while it was
    /// loaded. The in-flight run keeps going (archive is retirement, not
    /// termination), but the store's flag, not the caller's cached record,
    /// decides whether a new run may start.
    pub fn reject_chat_for_archived(&self, record: &ModelRecord) -> ApiError {
        let mut error = ApiError::new(
            axum::http::StatusCode::CONFLICT,
            "model_archived",
            format!(
                "model '{}' is archived on this machine; in-flight runs continue, but new runs need it unarchived",
                record.name
            ),
        );
        let outcome = self.models.start_plan_outcome(&PlanOutcomeStart {
            plan_signature: "chat:rejected".to_string(),
            model_id: Some(record.id),
            variant_id: None,
            stage: OutcomeStage::Admission,
            artifact_id: None,
            expected_sha256: Some(record.sha256.clone()),
            moe_plan_id: None,
            moe_cap_reason: None,
            started_at: now_secs() as i64,
        });
        let Ok(outcome_id) = outcome else {
            if let Err(row_error) = outcome {
                tracing::warn!(error = %row_error, "could not record the archived chat refusal");
            }
            return error;
        };
        let finish = PlanOutcomeFinish {
            status: OutcomeStatus::Rejected,
            stage: OutcomeStage::Admission,
            outcome: "rejected".to_string(),
            error_kind: Some(PlanErrorKind::ModelArchived),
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
            finished_at: now_secs() as i64,
        };
        if let Err(finish_error) = self.models.finish_plan_outcome(outcome_id, &finish) {
            tracing::warn!(error = %finish_error, "could not finish the archived chat refusal");
            return error;
        }
        error
            .details
            .insert("outcome_id".to_string(), json!(outcome_id));
        error
    }

    /// A chat request deferred because a generation holds the engine while a
    /// model switch or a context grow must run. The client sees a 429 with
    /// `Retry-After`, and the row keeps the typed kind for telemetry.
    /// `count_method` records how the request's prompt was counted.
    pub fn reject_chat_for_busy(
        &self,
        kind: PlanErrorKind,
        mut error: ApiError,
        count_method: &str,
    ) -> ApiError {
        let outcome = self.models.start_plan_outcome(&PlanOutcomeStart {
            plan_signature: "chat:rejected".to_string(),
            model_id: None,
            variant_id: None,
            stage: OutcomeStage::Admission,
            // The switch or grow has not resolved an artifact yet.
            artifact_id: None,
            expected_sha256: None,
            moe_plan_id: None,
            moe_cap_reason: None,
            started_at: now_secs() as i64,
        });
        let Ok(outcome_id) = outcome else {
            if let Err(record_error) = outcome {
                tracing::warn!(error = %record_error, "could not record the deferred chat");
            }
            return error;
        };
        let finish = PlanOutcomeFinish {
            status: OutcomeStatus::Rejected,
            stage: OutcomeStage::Admission,
            outcome: "rejected".to_string(),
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
            finished_at: now_secs() as i64,
        };
        if let Err(finish_error) = self.models.finish_plan_outcome(outcome_id, &finish) {
            tracing::warn!(error = %finish_error, "could not finish the deferred chat");
            return error;
        }
        if let Err(method_error) = self.models.set_plan_outcome_count_method(outcome_id, count_method)
        {
            tracing::warn!(error = %method_error, "could not record the count method");
        }
        error
            .details
            .insert("outcome_id".to_string(), json!(outcome_id));
        error
    }

    /// One `/embed` run. Admission probes RAM at request time. A rejected
    /// claim writes one canonical admission row and starts no process.
    pub async fn embed_perception(
        &self,
        model: &str,
        tensor: Vec<f32>,
        shape: Option<Vec<usize>>,
        channel_positions: Option<Vec<Vec<f32>>>,
    ) -> Result<Value, ApiError> {
        let claim_bytes = crate::perception::claim_bytes(model)
            .ok_or_else(|| ApiError::bad_request("model must be 'xtiny' or 'tiny'"))?;
        {
            let engine = self.engine.read().await;
            let error = match *engine {
                EngineState::On => None,
                EngineState::Off => Some(ApiError::new(
                    axum::http::StatusCode::SERVICE_UNAVAILABLE,
                    "engine_off",
                    "the engine is off; turn it on before an embed",
                )),
                EngineState::Error => Some(ApiError::new(
                    axum::http::StatusCode::SERVICE_UNAVAILABLE,
                    "engine_error",
                    "the engine is in an error state; turn it off and on again",
                )),
                EngineState::Starting | EngineState::Stopping => Some(ApiError::new(
                    axum::http::StatusCode::CONFLICT,
                    "engine_stopping",
                    "the engine is changing state",
                )),
            };
            if let Some(error) = error {
                return Err(error);
            }
        }
        if self.loaded.read().await.is_some() {
            return Err(ApiError::new(
                axum::http::StatusCode::CONFLICT,
                "perception_busy",
                "v1 does not run perception next to a loaded LLM",
            ));
        }
        crate::perception::validate_embed_request(
            &self.perception_config,
            tensor.len(),
            shape.as_deref(),
            channel_positions.as_deref(),
        )?;

        let _gate = self.perception_gate.lock().await;
        let current = self.perception.read().await.clone();
        if let Some(sidecar) = &current {
            if sidecar.claim.model != model {
                return Err(ApiError::new(
                    axum::http::StatusCode::CONFLICT,
                    "perception_model_locked",
                    format!(
                        "the sidecar is running '{}'; turn the engine off before you change the model",
                        sidecar.claim.model
                    ),
                ));
            }
        } else {
            crate::perception::validate_inputs(&self.perception_config)?;
            let free_ram = self.probe_free_memory().await.map(|free| free.ram_bytes);
            if free_ram.map_or(true, |free| free < claim_bytes) {
                return Err(self.reject_perception(claim_bytes, free_ram));
            }
        }
        let outcome_id = self
            .models
            .start_plan_outcome(&PlanOutcomeStart {
                plan_signature: format!("perception:embed:{model}"),
                model_id: None,
                variant_id: None,
                stage: OutcomeStage::Generate,
                artifact_id: None,
                expected_sha256: None,
                moe_plan_id: None,
                moe_cap_reason: None,
                started_at: now_secs() as i64,
            })
            .map_err(|error| ApiError::internal(error.to_string()))?;

        // Off waits on this guard. It sends only after a cancel killed the
        // process tree and wrote the off row, or after the sidecar is ready and
        // its run is registered.
        let mut start_done = None;
        let sidecar = match current {
            Some(sidecar) => sidecar,
            None => {
                let start = CancellationToken::new();
                let (done, done_wait) = tokio::sync::oneshot::channel();
                {
                    let mut slot = self
                        .perception_start
                        .lock()
                        .unwrap_or_else(|poisoned| poisoned.into_inner());
                    *slot = Some((start.clone(), done_wait));
                }
                start_done = Some(StartDone(Some(done)));
                if !matches!(*self.engine.read().await, EngineState::On) {
                    self.clear_perception_start();
                    self.finish_embed_off(outcome_id);
                    return Err(Self::perception_off_error());
                }
                match crate::perception::PerceptionSidecar::spawn(
                    &self.perception_config,
                    model,
                    &start,
                )
                .await
                {
                    Ok(sidecar) => {
                        let sidecar = Arc::new(sidecar);
                        *self.perception.write().await = Some(sidecar.clone());
                        if start.is_cancelled() {
                            let _ = sidecar.force_stop().await;
                            let mut slot = self.perception.write().await;
                            if slot
                                .as_ref()
                                .is_some_and(|current| Arc::ptr_eq(current, &sidecar))
                            {
                                *slot = None;
                            }
                            self.clear_perception_start();
                            self.finish_embed_off(outcome_id);
                            return Err(Self::perception_off_error());
                        }
                        self.clear_perception_start();
                        sidecar
                    }
                    Err(error) if error.code == "interrupted_by_engine_off" => {
                        self.clear_perception_start();
                        self.finish_embed_off(outcome_id);
                        return Err(error);
                    }
                    Err(error) => {
                        self.clear_perception_start();
                        let _ = self.finish_embed(
                            outcome_id,
                            false,
                            Some(PlanErrorKind::BackendExited),
                        );
                        return Err(error);
                    }
                }
            }
        };

        let active = Arc::new(crate::perception::ActiveEmbed::new(outcome_id));
        *self.active_embed.lock().await = Some(active.clone());
        // `start_done` must be dropped here, after the run is registered, so
        // off waits for the sidecar and its row to settle before it stops them.
        drop(start_done);
        let result = tokio::select! {
            result = sidecar.embed(
                &tensor,
                shape.as_deref(),
                channel_positions.as_deref(),
            ) => result,
            _ = active.token.cancelled() => Err(ApiError::new(
                axum::http::StatusCode::SERVICE_UNAVAILABLE,
                "interrupted_by_engine_off",
                "engine off stopped the embed",
            )),
        };
        {
            let mut slot = self.active_embed.lock().await;
            if slot
                .as_ref()
                .is_some_and(|current| Arc::ptr_eq(current, &active))
            {
                *slot = None;
            }
        }
        // Engine off owns the row from the moment it cancels. A cancelled run
        // must not write a second terminal row.
        if !active.token.is_cancelled() && active.claim() {
            match &result {
                Ok(_) => {
                    let _ = self.finish_embed(outcome_id, true, None);
                }
                Err(_) => {
                    let _ =
                        self.finish_embed(outcome_id, false, Some(PlanErrorKind::BackendExited));
                }
            }
        }
        let mut value = result?;
        if let Some(object) = value.as_object_mut() {
            object.insert("outcome_id".to_string(), json!(outcome_id));
        }
        Ok(value)
    }

    fn reject_perception(&self, claim_bytes: u64, free_ram: Option<u64>) -> ApiError {
        let outcome = self.models.start_plan_outcome(&PlanOutcomeStart {
            plan_signature: "perception:embed:rejected".to_string(),
            model_id: None,
            variant_id: None,
            stage: OutcomeStage::Admission,
            artifact_id: None,
            expected_sha256: None,
            moe_plan_id: None,
            moe_cap_reason: None,
            started_at: now_secs() as i64,
        });
        let Ok(outcome_id) = outcome else {
            return ApiError::new(
                axum::http::StatusCode::SERVICE_UNAVAILABLE,
                "perception_out_of_memory",
                "the perception claim does not fit the RAM budget",
            );
        };
        let finish = PlanOutcomeFinish {
            status: OutcomeStatus::Rejected,
            stage: OutcomeStage::Admission,
            outcome: "rejected".to_string(),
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
            finished_at: now_secs() as i64,
        };
        if let Err(error) = self.models.finish_plan_outcome(outcome_id, &finish) {
            tracing::warn!(error = %error, "could not finish the rejected perception");
        }
        ApiError::new(
            axum::http::StatusCode::SERVICE_UNAVAILABLE,
            "perception_out_of_memory",
            format!(
                "the perception claim needs {claim_bytes} bytes of RAM; {free} free",
                free = free_ram.map_or("unknown".to_string(), |free| free.to_string())
            ),
        )
        .with_details([
            ("claim_bytes".to_string(), json!(claim_bytes)),
            ("free_ram_bytes".to_string(), json!(free_ram)),
            ("outcome_id".to_string(), json!(outcome_id)),
        ])
    }

    fn finish_embed(
        &self,
        outcome_id: i64,
        ok: bool,
        error_kind: Option<PlanErrorKind>,
    ) -> Result<(), ModelError> {
        let finish = PlanOutcomeFinish {
            status: if ok {
                OutcomeStatus::Ok
            } else {
                OutcomeStatus::Failed
            },
            stage: OutcomeStage::Generate,
            outcome: if ok { "ok" } else { "failed" }.to_string(),
            error_kind,
            cancel_reason: None,
            finish_reason: Some(if ok { "stop" } else { "error" }.to_string()),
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
            finished_at: now_secs() as i64,
        };
        self.models.finish_plan_outcome(outcome_id, &finish)
    }

    /// Stop the sidecar tree before the claim is released. An error keeps the
    /// claim, the process handle and the active row for a retry.
    async fn stop_perception(&self) -> Result<(), String> {
        // A sidecar that is still loading has no handle yet. Cancel its READY
        // wait, then wait for the start to kill its tree and write its off row.
        // A start that is past the wait has already finished; its `done` signal
        // is then ready at once.
        let start = self
            .perception_start
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .take();
        if let Some((cancel, done)) = start {
            cancel.cancel();
            if tokio::time::timeout(Duration::from_secs(10), done).await.is_err() {
                return Err(
                    "a cancelled perception start did not stop within 10 seconds".to_string()
                );
            }
        }
        let active = self.active_embed.lock().await.take();
        if let Some(active) = &active {
            active.token.cancel();
        }
        let sidecar = self.perception.write().await.take();
        let Some(sidecar) = sidecar else {
            if let Some(active) = &active {
                if active.claim() {
                    self.finish_embed_off(active.outcome_id);
                }
            }
            return Ok(());
        };
        if let Err(error) = sidecar.force_stop().await {
            *self.perception.write().await = Some(sidecar);
            if let Some(active) = active {
                *self.active_embed.lock().await = Some(active);
            }
            return Err(error);
        }
        if let Some(active) = &active {
            if active.claim() {
                self.finish_embed_off(active.outcome_id);
            }
        }
        Ok(())
    }

    fn clear_perception_start(&self) {
        self.perception_start
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .take();
    }

    fn perception_off_error() -> ApiError {
        ApiError::new(
            axum::http::StatusCode::SERVICE_UNAVAILABLE,
            "interrupted_by_engine_off",
            "engine off stopped the sidecar load",
        )
    }

    /// The off row comes from the same resolver as a chat row.
    fn finish_embed_off(&self, outcome_id: i64) {
        let resolver = crate::terminal::TerminalResolver::new();
        resolver.note_cancel(crate::terminal::CancelOrigin::EngineOff);
        let row = resolver.resolve(crate::terminal::TerminalSignal::Ended).row;
        self.finish_abandoned_outcome(outcome_id, &row);
    }

    pub(crate) fn register_generation(
        &self,
        outcome_id: i64,
        cancel: CancellationToken,
        resolver: Arc<crate::terminal::TerminalResolver>,
        abandoned: Arc<AtomicBool>,
    ) {
        self.active_generations
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .insert(
                outcome_id,
                ActiveGeneration {
                    cancel,
                    resolver,
                    abandoned,
                },
            );
    }

    /// The run owns its row only while it is registered. Engine off removes a
    /// stuck run before it records the failed row, so a late guard cannot
    /// overwrite that result.
    pub(crate) fn claim_generation_finish(&self, outcome_id: i64) -> bool {
        let mut generations = self
            .active_generations
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        match generations.get(&outcome_id) {
            Some(generation) if !generation.abandoned.load(Ordering::SeqCst) => {
                generations.remove(&outcome_id);
                true
            }
            Some(_) | None => false,
        }
    }

    /// Drop a generation from the active set whether or not this run still
    /// owns the row. A run that loses the terminal race -- the resolver says
    /// another path already claimed it -- must still stop blocking model
    /// switches: an entry that outlives its run answers every later request
    /// with `model_switch_in_progress` and never clears.
    pub(crate) fn forget_generation(&self, outcome_id: i64) {
        self.active_generations
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .remove(&outcome_id);
    }

    /// Remember a prompt size. A later model load keeps at least this much
    /// context, so one long prompt pays one reload in this process.
    pub(crate) fn note_prompt_context(&self, needed: u32) {
        let mut floor = self
            .prompt_context_floor
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if needed > *floor {
            *floor = needed;
        }
    }

    pub(crate) fn prompt_context_floor(&self) -> u32 {
        *self
            .prompt_context_floor
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    pub(crate) fn active_generation_count(&self) -> usize {
        self.active_generations
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .len()
    }

    async fn wait_for_no_active_generations(&self, timeout: Duration) -> bool {
        let deadline = tokio::time::Instant::now() + timeout;
        loop {
            if self.active_generation_count() == 0 {
                return true;
            }
            if tokio::time::Instant::now() >= deadline {
                return false;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    }

    /// Cancel every generation that has not finished yet. The run guard still
    /// writes the terminal outcome through the shared resolver. The origin is
    /// typed, so a user cancel cannot become an off row by accident.
    pub(crate) fn cancel_active_generations(
        &self,
        origin: Option<crate::terminal::CancelOrigin>,
    ) -> Vec<i64> {
        let generations = self
            .active_generations
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let mut outcome_ids: Vec<i64> = generations.keys().copied().collect();
        outcome_ids.sort_unstable();
        for generation in generations.values() {
            if let Some(origin) = origin {
                generation.resolver.note_cancel(origin);
            }
            generation.cancel.cancel();
        }
        outcome_ids
    }

    /// Take every run that is still registered after a forced stop and write
    /// its row through the same resolver the run guard uses. Returns the number
    /// of rows this path committed.
    fn abandon_active_generations(&self) -> usize {
        let mut generations = self
            .active_generations
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        for generation in generations.values() {
            generation.abandoned.store(true, Ordering::SeqCst);
            generation.cancel.cancel();
        }
        let mut abandoned: Vec<(i64, Arc<crate::terminal::TerminalResolver>)> = generations
            .iter()
            .map(|(id, generation)| (*id, generation.resolver.clone()))
            .collect();
        abandoned.sort_unstable_by_key(|(id, _)| *id);
        for (outcome_id, _) in &abandoned {
            generations.remove(outcome_id);
        }
        drop(generations);

        let mut finished = 0;
        for (outcome_id, resolver) in abandoned {
            let commit = resolver.resolve(crate::terminal::TerminalSignal::EngineOffTimeout);
            if commit.first {
                self.finish_abandoned_outcome(outcome_id, &commit.row);
                finished += 1;
            }
        }
        finished
    }

    fn finish_abandoned_outcome(
        &self,
        outcome_id: i64,
        row: &crate::terminal::TerminalRow,
    ) {
        let finish = PlanOutcomeFinish {
            status: row.status,
            stage: row.stage,
            outcome: row.outcome.to_string(),
            error_kind: row.error_kind,
            cancel_reason: row.cancel_reason.map(str::to_string),
            finish_reason: Some(row.finish_reason.to_string()),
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
            finished_at: now_secs() as i64,
        };
        if let Err(error) = self.models.finish_plan_outcome(outcome_id, &finish) {
            tracing::warn!(
                outcome_id,
                error = %error,
                "could not finish the interrupted run"
            );
        }
    }

    /// Feed routed-expert history for one artifact. The artifact hash is the
    /// key, so another quantization or variant starts with its own history.
    pub fn record_expert_route(&self, artifact_sha256: &str, layer: u32, experts: &[u32]) {
        self.moe_history
            .record_route(artifact_sha256, layer, experts, now_secs());
    }

    /// Plan the expert cache from the free VRAM that remains after the model
    /// admission and from the routed-expert history of this exact artifact.
    fn plan_moe_cache(
        &self,
        record: &ModelRecord,
        backend: &Arc<dyn InferenceBackend>,
    ) -> ExpertCachePlan {
        let Some(moe) = moe_metadata(record) else {
            return disabled_plan("the model has no usable MoE expert metadata");
        };
        if !backend.capabilities().moe_expert_cache {
            let mut plan = disabled_plan("the backend does not declare expert-cache control");
            plan.budget_cap = ExpertCacheBudgetCap::BackendUnsupported;
            return plan;
        }
        if record.sha256.is_empty() {
            return disabled_plan(
                "the artifact has no registered hash; cache history cannot be keyed",
            );
        }

        let approved_vram_bytes = self.scheduler.available(&self.snapshot).vram_bytes;
        let model = registered_model(record, backend.name());
        let artifact = model_artifact(record);
        plan_expert_cache(
            &model,
            &artifact,
            &moe,
            approved_vram_bytes,
            self.moe_history.as_ref(),
            &self.moe_policy,
            now_secs(),
        )
    }

    /// Record the cache plan whether or not the backend accepted it. `sent`
    /// only means Newton passed the plan to a backend that declared support.
    fn record_moe_plan(
        &self,
        record: &ModelRecord,
        artifact_id: &str,
        backend_name: &str,
        approved_vram_bytes: u64,
        plan: &ExpertCachePlan,
        sent: bool,
        ledger_expert_cache_bytes: u64,
        variant_id: Option<&str>,
    ) -> Option<i64> {
        let input = MoePlanInput {
            model_id: record.id,
            variant_id: variant_id.map(str::to_string),
            artifact_id: artifact_id.to_string(),
            backend: backend_name.to_string(),
            mode: plan.mode.as_str().to_string(),
            approved_vram_bytes,
            budget_vram_bytes: plan.budget.vram_bytes,
            budget_ram_bytes: plan.budget.ram_bytes,
            cap: plan.budget_cap.as_str().to_string(),
            sent_to_backend: sent,
            enforcement: enforcement_name(plan.enforcement).to_string(),
            ledger_expert_cache_bytes,
            reasons: plan.reasons.clone(),
        };
        match self.models.record_moe_plan(&input) {
            Ok(id) => Some(id),
            Err(error) => {
                tracing::warn!(error = %error, "could not record MoE plan");
                None
            }
        }
    }

    /// A preview that respects active reservations. It does not reserve.
    pub fn plan_model(
        &self,
        record: &ModelRecord,
        profile: Profile,
    ) -> Result<PlacementPlan, ApiError> {
        self.plan_model_against(record, profile, &self.snapshot)
    }

    /// The same plan against an explicit snapshot, so a batch of verdicts
    /// all come from one probe and stay comparable with each other.
    fn plan_model_against(
        &self,
        record: &ModelRecord,
        profile: Profile,
        snapshot: &HardwareSnapshot,
    ) -> Result<PlacementPlan, ApiError> {
        let backend = self.select_backend(record)?;
        let request = ScheduleRequest {
            model_id: record.id,
            variant_id: None,
            profile_id: None,
            requirements: requirements(record, profile),
            backend: BackendCandidate {
                name: backend.name().to_string(),
                capabilities: backend.capabilities(),
            },
            expert_routing: None,
            kv_offload: None,
            // Agent-sized contexts may use a q8_0 KV cache when the f16 plan
            // would have to reduce; the plan and its warnings always say so.
            kv_quant_allowed: true,
            required_context_tokens: None,
        };
        self.scheduler
            .plan(&request, snapshot)
            .map_err(ApiError::from)
    }

    /// A fresh probe, for callers that need one reading shared across many
    /// verdicts. `None` when the probe fails; the caller reports unknown
    /// rather than falling back to the startup snapshot.
    pub async fn fresh_snapshot(&self) -> Option<HardwareSnapshot> {
        let hardware = (self.hardware_probe)().await.ok()?;
        Some(HardwareSnapshot::from_hardware(&hardware))
    }

    /// What this card can serve for the model right now. Reuses the
    /// admission plan " the same scheduler, the same probe, the same ladder "
    /// so the panel's number and a rejection's `largest_fitting_context`
    /// cannot disagree.
    pub fn fits_here_context(&self, record: &ModelRecord) -> FitHereContext {
        self.fits_here_with_snapshot(record, &self.snapshot)
    }

    /// The verdict against an explicit snapshot. Every verdict a panel shows
    /// side by side must come from the same snapshot, or the rows are not
    /// comparable with each other.
    /// The largest context this model can be planned at right now, given the
    /// caps, the holders and the machine's free memory. A client sizing a
    /// prompt needs this number, not the model's trained maximum and not the
    /// context of whatever plan happens to be loaded: a single published
    /// window made DSH refuse a 21,721-token turn against a served 17,528
    /// while the machine could plan far more (2026-12-16).
    pub fn max_fitting_context(&self, record: &ModelRecord) -> u32 {
        let trained = record.context_length.unwrap_or(4096).max(512);
        let Ok(backend) = self.select_backend(record) else {
            return 0;
        };
        let mut best = 0u32;
        let mut low = 512u32;
        let mut high = trained;
        while low <= high {
            let mid = low + (high - low) / 2;
            let request = ScheduleRequest {
                model_id: record.id,
                variant_id: None,
                profile_id: None,
                requirements: requirements(record, Profile::Performance),
                backend: BackendCandidate {
                    name: backend.name().to_string(),
                    capabilities: backend.capabilities(),
                },
                expert_routing: None,
                kv_offload: None,
                kv_quant_allowed: true,
                required_context_tokens: Some(mid),
            };
            match self.scheduler.plan(&request, &self.snapshot) {
                Ok(_) => {
                    best = mid;
                    low = match mid.checked_add(1) {
                        Some(next) => next,
                        None => break,
                    };
                }
                Err(_) => {
                    if mid == 0 {
                        break;
                    }
                    high = mid - 1;
                }
            }
        }
        best
    }

    pub fn fits_here_with_snapshot(
        &self,
        record: &ModelRecord,
        snapshot: &HardwareSnapshot,
    ) -> FitHereContext {
        let total_artifact_bytes = record.total_artifact_bytes.unwrap_or(record.size_bytes);
        let verdict = (|| -> Result<(PlacementPlan, bool), ApiError> {
            let backend = self.select_backend(record)?;
            let mmap = backend.capabilities().mmap;
            let request = ScheduleRequest {
                model_id: record.id,
                variant_id: None,
                profile_id: None,
                requirements: requirements(record, Profile::Performance),
                backend: BackendCandidate {
                    name: backend.name().to_string(),
                    capabilities: backend.capabilities(),
                },
                expert_routing: None,
                kv_offload: None,
                kv_quant_allowed: true,
                required_context_tokens: None,
            };
            self.scheduler
                .plan(&request, snapshot)
                .map(|plan| (plan, mmap))
                .map_err(ApiError::from)
        })();
        match verdict {
            Ok((plan, mmap)) => {
                // An mmap-declaring backend never has to hold the whole
                // artifact: its resident budget is the plan's VRAM claim,
                // and the rest streams from disk. A backend without mmap
                // must hold everything somewhere, so its fit input is the
                // whole artifact.
                let streamed = mmap
                    .then(|| total_artifact_bytes.saturating_sub(plan.claim.vram_bytes))
                    .filter(|streamed| *streamed > 0);
                if let Some(streamed_bytes) = streamed {
                    FitHereContext::FitsStreaming {
                        ctx: plan.context_tokens,
                        kv_kind: plan.kv_cache_type,
                        total_artifact_bytes,
                        resident_bytes: plan.claim.vram_bytes,
                        streamed_bytes,
                    }
                } else {
                    FitHereContext::Fits {
                        ctx: plan.context_tokens,
                        kv_kind: plan.kv_cache_type,
                        total_artifact_bytes,
                        fit_input_bytes: if mmap {
                            plan.claim.vram_bytes
                        } else {
                            total_artifact_bytes
                        },
                    }
                }
            }
            Err(error) => {
                let detail =
                    |key: &str| error.details.get(key).and_then(serde_json::Value::as_u64);
                // The scheduler's own floor: below it the weights themselves
                // do not fit, which no context choice can repair.
                const MIN_CONTEXT: u64 = 512;
                match detail("largest_fitting_context") {
                    Some(largest) if largest >= MIN_CONTEXT => FitHereContext::Fits {
                        ctx: largest as u32,
                        kv_kind: KvCacheType::F16,
                        total_artifact_bytes,
                        fit_input_bytes: total_artifact_bytes,
                    },
                    Some(_) => FitHereContext::WeightsDoNotFit {
                        weights_bytes: detail("weights_bytes").unwrap_or(0),
                        usable_vram_bytes: detail("available_bytes").unwrap_or(0),
                    },
                    None => FitHereContext::Unknown {
                        reason: error.message.clone(),
                    },
                }
            }
        }
    }

    /// The write-time check on a typed archive reason. `DoesNotFitHardware`
    /// is permanent, so it must be true at the moment it is written: the
    /// model's weights and its KV at the smallest usable context must not
    /// fit on this card when the card is empty. The comparison uses the
    /// card's total minus the scheduler's headroom rule, never the current
    /// free reading " a busy card (the chat or the shared desktop app
    /// holding VRAM) is not evidence that a model does not fit.
    pub async fn validate_archive_reason(
        &self,
        record: &ModelRecord,
        reason: &ArchiveReason,
    ) -> Result<(), ApiError> {
        let ArchiveReason::DoesNotFitHardware { .. } = reason else {
            return Ok(());
        };
        const GIB: u64 = 1024 * 1024 * 1024;
        let snapshot = self
            .fresh_snapshot()
            .await
            .unwrap_or_else(|| HardwareSnapshot::from_hardware(&self.hardware));
        if snapshot.vram_total == 0 {
            // No card to compare against; the reason stands unverifiable.
            return Ok(());
        }
        let headroom = newton_scheduler::memory::vram_headroom(&snapshot);
        let weights = requirements(record, Profile::Performance).weights_bytes;
        // The smallest context anyone would call usable. Weights that fit but
        // whose KV cannot hold even this many tokens mean the model cannot
        // serve a single turn here: "cannot serve", not "cannot load".
        const MIN_USABLE_CONTEXT: u32 = 4_096;
        let min_kv = newton_models::estimate_kv_bytes(record, MIN_USABLE_CONTEXT);
        if weights
            .saturating_add(min_kv)
            .saturating_add(headroom)
            <= snapshot.vram_total
        {
            return Err(ApiError::new(
                axum::http::StatusCode::UNPROCESSABLE_ENTITY,
                "archive_reason_invalid",
                format!(
                    "does_not_fit_hardware is a permanent verdict and this model can serve on an empty card: weights {:.2} GiB + KV at {MIN_USABLE_CONTEXT} tokens {:.2} GiB + headroom {:.2} GiB <= card total {:.2} GiB. A card that is busy right now is temporarily_unavailable, not a hardware verdict",
                    weights as f64 / GIB as f64,
                    min_kv as f64 / GIB as f64,
                    headroom as f64 / GIB as f64,
                    snapshot.vram_total as f64 / GIB as f64,
                ),
            ));
        }
        Ok(())
    }

    /// The reason as it is stored: the server's own arithmetic, not the
    /// operator's typing. `DoesNotFitHardware`'s weights and usable VRAM are
    /// replaced with the same numbers the write-time check used (the
    /// artifact's actual weights, the card total minus the headroom rule on
    /// a fresh probe), so the record never says "18.2 GiB did not fit in the
    /// 6.03 GiB a busy card happened to show". `measured_at` is the
    /// decision's timestamp and stays whatever the caller fixed, so a
    /// scripted flip reruns byte-identical.
    pub async fn finalize_archive_reason(
        &self,
        record: &ModelRecord,
        reason: &ArchiveReason,
    ) -> Result<ArchiveReason, ApiError> {
        let ArchiveReason::DoesNotFitHardware {
            measured_at,
            ..
        } = reason
        else {
            return Ok(reason.clone());
        };
        let snapshot = self
            .fresh_snapshot()
            .await
            .unwrap_or_else(|| HardwareSnapshot::from_hardware(&self.hardware));
        let usable = snapshot
            .vram_total
            .saturating_sub(newton_scheduler::memory::vram_headroom(&snapshot));
        let weights = requirements(record, Profile::Performance).weights_bytes;
        Ok(ArchiveReason::DoesNotFitHardware {
            weights_bytes: weights,
            usable_vram_bytes: usable,
            measured_at: *measured_at,
        })
    }

    pub fn scheduler_summary(&self) -> Value {
        let reservations = self.scheduler.reservations();
        let claimed_vram: u64 = reservations
            .iter()
            .map(|reservation| reservation.claim.vram_bytes)
            .sum();
        let claimed_ram: u64 = reservations
            .iter()
            .map(|reservation| reservation.claim.ram_bytes)
            .sum();
        let claimed_expert_cache: u64 = reservations
            .iter()
            .map(|reservation| reservation.claim.expert_cache_bytes)
            .sum();
        json!({
            "snapshot": self.snapshot,
            "reservations": reservations,
            "claimed_vram_bytes": claimed_vram,
            "claimed_ram_bytes": claimed_ram,
            "claimed_expert_cache_bytes": claimed_expert_cache,
        })
    }

    /// The one wire rule: send `newton.moe_plan` only when the backend declares
    /// expert-cache control and the plan is active. A disabled plan is local
    /// telemetry and is never sent.
    fn should_send_moe_plan(
        backend: &dyn InferenceBackend,
        plan: &ExpertCachePlan,
    ) -> bool {
        backend.capabilities().moe_expert_cache && plan.mode != ExpertCacheMode::Disabled
    }

    fn build_draft_config(
        &self,
        artifact: &ArtifactRecord,
        plan: &SpeculativePlan,
        threads: u32,
        strict_verify: bool,
        cancel: Option<CancellationToken>,
    ) -> ModelLoadConfig {
        let hardware_id = self
            .hardware
            .gpus
            .first()
            .map(|gpu| gpu.name.clone())
            .unwrap_or_else(|| "cpu".to_string());
        let mut extra = BTreeMap::new();
        extra.insert(
            "newton.model_id".to_string(),
            json!(artifact
                .logical_model_id
                .clone()
                .unwrap_or_else(|| "draft".to_string())),
        );
        extra.insert("newton.artifact_id".to_string(), json!(artifact.id.clone()));
        extra.insert("newton.draft".to_string(), json!(true));
        extra.insert("newton.hardware_id".to_string(), json!(hardware_id));
        extra.insert("newton.workload".to_string(), json!("chat"));
        ModelLoadConfig {
            model_path: artifact.path.clone(),
            expected_sha256: if strict_verify {
                Some(artifact.sha256.clone())
            } else {
                None
            },
            format: artifact.format,
            gpu_layers: Some(plan.draft_ngl),
            context_length: Some(plan.draft_ctx),
            threads: Some(threads),
            kv_cache_type: Some(KvCacheType::F16),
            expert_routing: None,
            kv_offload: None,
            extra,
            cancel,
        }
    }

    fn build_load_config(
        &self,
        record: &ModelRecord,
        plan: &PlacementPlan,
        strict_verify: bool,
        moe_plan: Option<&ExpertCachePlan>,
    ) -> ModelLoadConfig {
        let hardware_id = self
            .hardware
            .gpus
            .first()
            .map(|gpu| gpu.name.clone())
            .unwrap_or_else(|| "cpu".to_string());
        let mut extra = BTreeMap::new();
        extra.insert(
            "newton.model_id".to_string(),
            json!(format!("model_{}", record.id)),
        );
        extra.insert(
            "newton.artifact_id".to_string(),
            json!(format!("sha256:{}", record.sha256)),
        );
        extra.insert("newton.hardware_id".to_string(), json!(hardware_id));
        extra.insert("newton.workload".to_string(), json!("chat"));
        extra.insert(
            "newton.planned_vram_bytes".to_string(),
            json!(plan.claim.vram_bytes),
        );
        extra.insert(
            "newton.planned_ram_bytes".to_string(),
            json!(plan.claim.ram_bytes),
        );
        // Callers pass `Some` only when `should_send_moe_plan` is true. The
        // mode check is a second guard: a disabled plan is never sent.
        if let Some(moe_plan) = moe_plan {
            if moe_plan.mode != ExpertCacheMode::Disabled {
                extra.insert("newton.moe_plan".to_string(), json!(moe_plan));
            }
        }
        ModelLoadConfig {
            model_path: record.path.clone(),
            // The API already checked the cached fingerprint. Only strict mode
            // asks the backend to hash again. This keeps the normal load fast.
            expected_sha256: if strict_verify && !record.sha256.is_empty() {
                Some(record.sha256.clone())
            } else {
                None
            },
            format: record.format,
            gpu_layers: Some(plan.gpu_layers),
            context_length: Some(plan.context_tokens),
            threads: Some(plan.threads),
            kv_cache_type: Some(plan.kv_cache_type),
            expert_routing: plan.expert_routing,
            kv_offload: plan.kv_offload,
            extra,
            cancel: None,
        }
    }

    /// Record a failed restore. The event carries the artifact identity, the
    /// actual bytes when known, and the ledger state the user can inspect.
    fn record_restore_event(
        &self,
        old_artifact_id: &str,
        expected_sha256: &str,
        actual_sha256: Option<String>,
        reason: &str,
        model_id: i64,
        variant_id: Option<&str>,
    ) {
        let reservations = self.scheduler.reservations();
        let ledger_state = if reservations.is_empty() {
            "empty".to_string()
        } else {
            format!("reservations={}", reservations.len())
        };
        let event = RestoreEventInput {
            old_artifact_id: old_artifact_id.to_string(),
            model_id,
            variant_id: variant_id.map(str::to_string),
            expected_sha256: expected_sha256.to_string(),
            actual_sha256,
            ledger_state,
            reason: reason.to_string(),
        };
        if let Err(error) = self.models.record_restore_event(&event) {
            tracing::warn!(error = %error, "could not record restore event");
        }
        tracing::error!(
            old_artifact_id,
            reason,
            "the previous model could not be restored"
        );
    }

    /// The SHA-256 of the draft that the old model used. The plan is the
    /// primary source; the content-addressed id is the fallback.
    fn previous_draft_sha(previous: &LoadedModel) -> Option<String> {
        previous
            .draft_plan
            .as_ref()
            .and_then(|plan| plan.draft_artifact_sha256.clone())
            .or_else(|| {
                previous
                    .draft_artifact_id
                    .as_deref()
                    .and_then(|id| id.strip_prefix("sha256:").map(str::to_string))
            })
    }

    /// Record both the restore event and a plan outcome, so autotune can link
    /// the failed restore to the old MoE plan.
    fn record_restore_failure(
        &self,
        previous: &LoadedModel,
        old_artifact_id: &str,
        expected_sha256: &str,
        actual_sha256: Option<String>,
        reason: &str,
    ) {
        self.record_restore_failure_with_draft(
            previous,
            old_artifact_id,
            expected_sha256,
            actual_sha256,
            reason,
            None,
            PlanErrorKind::RestoreFailed,
        );
    }

    fn record_restore_failure_with_draft(
        &self,
        previous: &LoadedModel,
        old_artifact_id: &str,
        expected_sha256: &str,
        actual_sha256: Option<String>,
        reason: &str,
        draft_artifact_sha256: Option<&str>,
        error_kind: PlanErrorKind,
    ) {
        self.record_restore_event(
            old_artifact_id,
            expected_sha256,
            actual_sha256.clone(),
            reason,
            previous.record.id,
            previous.variant_id.as_deref(),
        );
        let outcome_id = match self.models.start_plan_outcome(&PlanOutcomeStart {
            plan_signature: previous.plan.signature(),
            model_id: Some(previous.record.id),
            variant_id: previous.variant_id.clone(),
            stage: OutcomeStage::Active,
            artifact_id: Some(previous.artifact_id.clone()),
            expected_sha256: Some(expected_sha256.to_string()),
            moe_plan_id: previous.moe_plan_id,
            moe_cap_reason: Some(previous.moe_plan.budget_cap.as_str().to_string()),
            started_at: now_secs() as i64,
        }) {
            Ok(id) => id,
            Err(error) => {
                tracing::warn!(error = %error, "could not start the restore outcome");
                return;
            }
        };
        if let Some(draft_sha) = draft_artifact_sha256 {
            if let Err(error) = self
                .models
                .set_plan_outcome_draft_artifact(outcome_id, Some(draft_sha))
            {
                tracing::warn!(error = %error, "could not set the draft hash on the restore outcome");
            }
        }
        let finish = PlanOutcomeFinish {
            status: OutcomeStatus::Failed,
            stage: OutcomeStage::Active,
            outcome: "failed".to_string(),
            error_kind: Some(error_kind),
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
            actual_sha256,
            finished_at: now_secs() as i64,
        };
        if let Err(error) = self.models.finish_plan_outcome(outcome_id, &finish) {
            tracing::warn!(error = %error, "could not finish the restore outcome");
        }
    }

    /// Put the old model back after a failed swap. Restore by artifact id and
    /// expected hash, never by the old path alone. The ledger only keeps claims
    /// for models that actually loaded. `None` means the old model is back;
    /// `Some(reason)` means it could not be restored.
    /// Stop the loaded model and release its reservation. True when the
    /// engine confirmed both the draft and the target are gone; a failure
    /// leaves the reservation standing, because the engine may still hold it.
    async fn stop_loaded(&self, previous: &LoadedModel) -> bool {
        let draft = if let Some(draft) = &previous.draft_handle {
            previous.backend.unload_model(draft.clone()).await
        } else {
            Ok(())
        };
        if draft.is_err() {
            return false;
        }
        if previous
            .backend
            .unload_model(previous.handle.clone())
            .await
            .is_err()
        {
            return false;
        }
        self.scheduler.release(&previous.reservation_id);
        true
    }

    async fn restore_previous(&self, previous: Option<LoadedModel>) -> Option<String> {
        let Some(previous) = previous else {
            return None;
        };
        let expected = previous.record.sha256.clone();
        let old_artifact_id = previous.artifact_id.clone();
        let previous_draft_sha = Self::previous_draft_sha(&previous);
        if expected.is_empty() {
            let reason = "the previous model has no registered hash";
            self.record_restore_failure(&previous, &old_artifact_id, &expected, None, reason);
            return Some(reason.to_string());
        }

        let artifact = match self.models.artifact(&old_artifact_id) {
            Ok(artifact) => artifact,
            Err(error) => {
                let reason = format!("the previous artifact row is missing: {error}");
                self.record_restore_failure(&previous, &old_artifact_id, &expected, None, &reason);
                return Some(reason);
            }
        };
        let expected_model = format!("model_{}", previous.record.id);
        if artifact.sha256 != expected
            || artifact.logical_model_id.as_deref() != Some(expected_model.as_str())
        {
            let reason = "the artifact row does not match the previous model and hash";
            self.record_restore_failure(&previous, &old_artifact_id, &expected, None, reason);
            return Some(reason.to_string());
        }

        // The swap takes time. Verify the exact bytes before admission. A file
        // change must not get the old model's identity or a ledger claim.
        let models = self.models.clone();
        let path = artifact.path.clone();
        let expected_for_check = expected.clone();
        let verification = tokio::task::spawn_blocking(move || {
            models.verify_artifact_cached(Path::new(&path), &expected_for_check, true)
        })
        .await;
        match verification {
            Ok(Ok(_)) => {}
            Ok(Err(ModelError::ArtifactMismatch { actual, .. })) => {
                let reason = "the previous artifact bytes changed";
                self.record_restore_failure(
                    &previous,
                    &old_artifact_id,
                    &expected,
                    Some(actual),
                    reason,
                );
                return Some(reason.to_string());
            }
            Ok(Err(error)) => {
                let reason = format!("the previous artifact could not be verified: {error}");
                self.record_restore_failure(&previous, &old_artifact_id, &expected, None, &reason);
                return Some(reason);
            }
            Err(error) => {
                let reason = format!("the verification task failed: {error}");
                self.record_restore_failure(&previous, &old_artifact_id, &expected, None, &reason);
                return Some(reason);
            }
        }

        // A speculative restore is all or nothing. Verify the old draft before
        // any admission. If the draft bytes changed, refuse the target too:
        // a silent switch to non-speculative is not allowed.
        if let Some(draft_id) = previous.draft_artifact_id.clone() {
            let Some(draft_sha) = previous_draft_sha.as_deref() else {
                let reason = "the previous draft has no registered hash";
                self.record_restore_failure_with_draft(
                    &previous,
                    &old_artifact_id,
                    &expected,
                    None,
                    reason,
                    None,
                    PlanErrorKind::DraftRestoreFailed,
                );
                return Some(reason.to_string());
            };
            let draft_artifact = match self.models.artifact(&draft_id) {
                Ok(artifact) => artifact,
                Err(error) => {
                    let reason =
                        format!("the previous draft artifact row is missing: {error}");
                    self.record_restore_failure_with_draft(
                        &previous,
                        &old_artifact_id,
                        &expected,
                        None,
                        &reason,
                        Some(draft_sha),
                        PlanErrorKind::DraftRestoreFailed,
                    );
                    return Some(reason);
                }
            };
            if draft_artifact.sha256 != draft_sha {
                let reason = "the previous draft artifact row does not match its hash";
                self.record_restore_failure_with_draft(
                    &previous,
                    &old_artifact_id,
                    &expected,
                    None,
                    reason,
                    Some(draft_sha),
                    PlanErrorKind::DraftRestoreFailed,
                );
                return Some(reason.to_string());
            }
            let models = self.models.clone();
            let path = draft_artifact.path.clone();
            let expected_draft = draft_sha.to_string();
            let verification = tokio::task::spawn_blocking(move || {
                models.verify_artifact_cached(Path::new(&path), &expected_draft, true)
            })
            .await;
            match verification {
                Ok(Ok(_)) => {}
                Ok(Err(ModelError::ArtifactMismatch { actual: _, .. })) => {
                    let reason = "the previous draft artifact bytes changed";
                    self.record_restore_failure_with_draft(
                        &previous,
                        &old_artifact_id,
                        &expected,
                        None,
                        reason,
                        Some(draft_sha),
                        PlanErrorKind::DraftRestoreFailed,
                    );
                    return Some(reason.to_string());
                }
                Ok(Err(error)) => {
                    let reason =
                        format!("the previous draft artifact could not be verified: {error}");
                    self.record_restore_failure_with_draft(
                        &previous,
                        &old_artifact_id,
                        &expected,
                        None,
                        &reason,
                        Some(draft_sha),
                        PlanErrorKind::DraftRestoreFailed,
                    );
                    return Some(reason);
                }
                Err(error) => {
                    let reason = format!("the draft verification task failed: {error}");
                    self.record_restore_failure_with_draft(
                        &previous,
                        &old_artifact_id,
                        &expected,
                        None,
                        &reason,
                        Some(draft_sha),
                        PlanErrorKind::DraftRestoreFailed,
                    );
                    return Some(reason);
                }
            }
        }

        let mut record = previous.record.clone();
        record.path = artifact.path;
        record.sha256 = artifact.sha256.clone();
        record.size_bytes = artifact.size_bytes;
        record.quantization = artifact.quant;
        record.expert_count = artifact.expert_count;
        record.expert_used_count = artifact.expert_used_count;
        record.moe_layer_count = artifact.moe_layer_count;
        record.expert_bytes_min = artifact.expert_bytes_min;
        record.expert_bytes_max = artifact.expert_bytes_max;
        let plan = previous.plan.clone();

        // Strict mode also gives the backend the expected hash. A backend that
        // can hash checks the file again before it loads it.
        let send_moe_plan = Self::should_send_moe_plan(previous.backend.as_ref(), &previous.moe_plan);
        let config = self.build_load_config(
            &record,
            &plan,
            true,
            if send_moe_plan {
                Some(&previous.moe_plan)
            } else {
                None
            },
        );
        let reservation = match self.scheduler.admit(plan, &self.snapshot) {
            Ok(reservation) => reservation,
            Err(error) => {
                let reason =
                    format!("the scheduler could not re-admit the previous plan: {error}");
                self.record_restore_failure(&previous, &old_artifact_id, &expected, None, &reason);
                return Some(reason);
            }
        };
        match previous.backend.load_model(config).await {
            Ok(handle) => {
                if let Some(reported) = previous.backend.loaded_artifact_sha256() {
                    if reported != expected {
                        let _ = previous.backend.unload_model(handle).await;
                        self.scheduler.release(&reservation.id);
                        let reason = "the backend did not confirm the restored artifact";
                        self.record_restore_failure(
                            &previous,
                            &old_artifact_id,
                            &expected,
                            Some(reported),
                            reason,
                        );
                        return Some(reason.to_string());
                    }
                }
                let mut restored_draft = None;
                if let (Some(draft_id), Some(draft_plan)) =
                    (&previous.draft_artifact_id, &previous.draft_plan)
                {
                    let draft_artifact = match self.models.artifact(draft_id) {
                        Ok(artifact) => artifact,
                        Err(error) => {
                            let _ = previous.backend.unload_model(handle).await;
                            self.scheduler.release(&reservation.id);
                            let reason = format!(
                                "the previous draft artifact row is missing: {error}"
                            );
                            self.record_restore_failure_with_draft(
                                &previous,
                                &old_artifact_id,
                                &expected,
                                None,
                                &reason,
                                previous_draft_sha.as_deref(),
                                PlanErrorKind::DraftRestoreFailed,
                            );
                            return Some(reason);
                        }
                    };
                    let config = self.build_draft_config(
                        &draft_artifact,
                        draft_plan,
                        previous.plan.threads,
                        true,
                        None,
                    );
                    match previous.backend.load_draft_model(config).await {
                        Ok(draft) => restored_draft = Some(draft),
                        Err(error) => {
                            let _ = previous.backend.unload_model(handle).await;
                            self.scheduler.release(&reservation.id);
                            let reason = format!(
                                "the backend could not reload the previous draft model: {error}"
                            );
                            self.record_restore_failure_with_draft(
                                &previous,
                                &old_artifact_id,
                                &expected,
                                None,
                                &reason,
                                previous_draft_sha.as_deref(),
                                PlanErrorKind::DraftRestoreFailed,
                            );
                            return Some(reason);
                        }
                    }
                }
                tracing::warn!(
                    model = record.id,
                    "the new load failed; the previous model was restored"
                );
                let restored = LoadedModel {
                    handle,
                    reservation_id: reservation.id,
                    draft_backend: restored_draft.as_ref().map(|draft| DraftBackend {
                        backend: previous.backend.clone(),
                        handle: draft.clone(),
                    }),
                    draft_handle: restored_draft,
                    ..previous
                };
                *self.last_resource_delta
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner()) = None;
                *self.loaded.write().await = Some(restored);
                None
            }
            Err(error) => {
                self.scheduler.release(&reservation.id);
                let reason =
                    format!("the backend could not reload the previous model: {error}");
                self.record_restore_failure(&previous, &old_artifact_id, &expected, None, &reason);
                Some(reason)
            }
        }
    }

    /// Choose a backend by capability, resolve the profile variant, verify the
    /// artifact, swap the model, ask the scheduler for a plan, admit its claim,
    /// and load. A failed swap attempts restore by artifact hash; if
    /// verification fails, it records `restore_failed` and loads nothing.
    /// Opt into peer-engine yield. Without this call the load path never asks
    /// another engine to release its VRAM.
    pub fn with_peer_yielder(
        mut self,
        yielder: Arc<crate::peer_yield::PeerEngineYielder>,
    ) -> Self {
        self.peer_yielder = Some(yielder);
        self
    }

    pub async fn load_model(
        &self,
        record: ModelRecord,
        profile: Profile,
        requested_variant_id: Option<String>,
        strict_verify: bool,
    ) -> Result<LoadedModel, ApiError> {
        self.load_model_with_speculative(
            record,
            profile,
            requested_variant_id,
            strict_verify,
            None,
        )
        .await
    }

    /// Load for a chat request whose prompt needs `required_context_tokens`
    /// tokens of context. The fit check treats that as a floor: memory
    /// either holds a plan that can carry the prompt, or the load is
    /// rejected with `context_exceeds_memory` naming the largest context
    /// that fits — never a silent reduction below the prompt.
    pub async fn load_model_for_prompt(
        &self,
        record: ModelRecord,
        profile: Profile,
        requested_variant_id: Option<String>,
        strict_verify: bool,
        required_context_tokens: u32,
    ) -> Result<LoadedModel, ApiError> {
        self.load_model_with_placement(
            record,
            profile,
            requested_variant_id,
            strict_verify,
            None,
            PlacementRequest {
                required_context_tokens: Some(required_context_tokens),
                ..PlacementRequest::default()
            },
            None,
        )
        .await
    }

    /// Load with one speculative request. The request is not persisted. The
    /// draft is resolved, verified and admitted before the old model is
    /// unloaded.
    pub async fn load_model_with_speculative(
        &self,
        record: ModelRecord,
        profile: Profile,
        requested_variant_id: Option<String>,
        strict_verify: bool,
        speculative: Option<SpeculativePlan>,
    ) -> Result<LoadedModel, ApiError> {
        self.load_model_with_placement(
            record,
            profile,
            requested_variant_id,
            strict_verify,
            speculative,
            PlacementRequest::default(),
            None,
        )
        .await
    }

    /// Load with explicit placement switches. Admission checks each one
    /// against the backend's capabilities and rejects what it cannot honor.
    pub async fn load_model_with_placement(
        &self,
        record: ModelRecord,
        profile: Profile,
        requested_variant_id: Option<String>,
        strict_verify: bool,
        speculative: Option<SpeculativePlan>,
        placement: PlacementRequest,
        // The profile's declared refusal posture, when the caller resolved
        // a profile. Admission checks it against facts: the artifact's
        // measurements for `Abliterated`, the backend's declared
        // `refusal_control` for `RuntimeSteering`. Named apart from the
        // variant's descriptive `refusal_policy` string below.
        profile_refusal_policy: Option<RefusalPolicy>,
    ) -> Result<LoadedModel, ApiError> {
        let _guard = self.load_lock.lock().await;
        // Re-read the archive flag: a caller holding a pre-archive record
        // must not bypass retirement. A direct refusal (no store row) keeps
        // the caller's own flag.
        let record = if record.archived {
            record
        } else {
            match self.models.get(record.id) {
                Ok(fresh) => fresh,
                Err(_) => record,
            }
        };
        if record.archived {
            // Archived is a person's decision, recorded with its reason. The
            // refusal is typed and distinct from `insufficient_vram`:
            // insufficient says "try a smaller context", archived says "this
            // was intentionally retired". The admission row carries the kind.
            let admission_free = self.probe_free_memory().await;
            let mut attempt = LoadAttempt::start(self.models.clone(), &record, admission_free)?;
            attempt.reject(PlanErrorKind::ModelArchived, OutcomeStage::Admission, None);
            return Err(ApiError::new(
                axum::http::StatusCode::CONFLICT,
                "model_archived",
                format!(
                    "model '{}' is archived on this machine and cannot load; unarchive it first",
                    record.name
                ),
            ));
        }
        let engine = *self.engine.read().await;
        if engine != EngineState::On {
            let admission_free = self.probe_free_memory().await;
            let mut attempt = LoadAttempt::start(self.models.clone(), &record, admission_free)?;
            attempt.reject(engine_failure_kind(engine), OutcomeStage::Admission, None);
            return Err(engine_error_for(engine));
        }
        let startup = CancellationToken::new();
        *self
            .startup_cancel
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner()) = Some(startup.clone());
        *self.engine.write().await = EngineState::Starting;
        // A run can register after the caller's check and before this write
        // lock is free. Starting blocks new runs, so this count is final. If a
        // run is active, stop before any unload and give a clean conflict.
        if self.active_generation_count() > 0 {
            *self
                .startup_cancel
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner()) = None;
            let mut state = self.engine.write().await;
            if *state == EngineState::Starting {
                *state = EngineState::On;
            }
            return Err(ApiError::conflict(
                "a generation is active; wait for it or call POST /v1/newton/cancel before switching models",
            ));
        }
        let result = self
            .load_model_inner(
                record,
                profile,
                requested_variant_id,
                strict_verify,
                speculative,
                placement,
                profile_refusal_policy,
                &startup,
            )
            .await;
        *self
            .startup_cancel
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner()) = None;
        {
            let mut state = self.engine.write().await;
            if *state == EngineState::Starting {
                *state = EngineState::On;
            }
        }
        result
    }

    /// Record a typed speculative admission rejection. It takes no
    /// reservation and does not unload the current model.
    pub fn record_claim_rejection(
        &self,
        record: &ModelRecord,
        rejection: &ClaimRejection,
        target_artifact_sha256: Option<&str>,
        draft_artifact_sha256: Option<&str>,
        warnings: &[TokenizerWarning],
    ) -> Result<i64, ApiError> {
        let mut attempt = LoadAttempt::start(self.models.clone(), record, None)?;
        let outcome_id = attempt.outcome_id;
        if let Some(sha) = target_artifact_sha256.filter(|sha| !sha.is_empty()) {
            if let Err(error) = attempt.set_identity(&format!("sha256:{sha}"), sha, None) {
                tracing::warn!(error = %error, "could not attach the target artifact to the rejection");
            }
        }
        attempt.set_draft_artifact(draft_artifact_sha256.map(str::to_string));
        attempt.set_warnings(
            warnings
                .iter()
                .map(|warning| warning.as_str().to_string())
                .collect(),
        );
        attempt.reject(rejection_kind(rejection), OutcomeStage::Admission, None);
        Ok(outcome_id)
    }

    /// Resolve and verify the draft artifact before any unload. The request
    /// names a variant, an artifact id or a SHA-256; all three resolve to an
    /// artifact row. Compatibility uses the artifact tokenizer, not the
    /// requested plan identity.
    async fn resolve_draft(
        &self,
        requested: &SpeculativePlan,
        strict_verify: bool,
    ) -> Result<DraftResolution, ClaimRejection> {
        let artifact = if let Some(variant_id) = &requested.draft_variant_id {
            let variant = self
                .models
                .variant(variant_id)
                .map_err(|_| ClaimRejection::DraftArtifactMismatch)?;
            variant
                .artifact
                .ok_or(ClaimRejection::DraftArtifactMismatch)?
        } else if let Some(artifact_id) = &requested.draft_artifact_id {
            self.models
                .artifact(artifact_id)
                .map_err(|_| ClaimRejection::DraftArtifactMismatch)?
        } else if let Some(sha) = &requested.draft_artifact_sha256 {
            self.models
                .artifact(&format!("sha256:{sha}"))
                .map_err(|_| ClaimRejection::DraftArtifactMismatch)?
        } else {
            return Err(ClaimRejection::DraftArtifactMismatch);
        };
        if requested
            .draft_artifact_sha256
            .as_deref()
            .is_some_and(|sha| sha != artifact.sha256)
        {
            return Err(ClaimRejection::DraftArtifactMismatch);
        }
        if requested
            .draft_artifact_id
            .as_deref()
            .is_some_and(|id| id != artifact.id)
        {
            return Err(ClaimRejection::DraftArtifactMismatch);
        }
        if requested
            .draft_tokenizer_identity
            .as_ref()
            .is_some_and(|identity| artifact.tokenizer.as_ref() != Some(identity))
        {
            return Err(ClaimRejection::DraftArtifactMismatch);
        }
        if artifact.tokenizer.is_none() {
            return Err(ClaimRejection::TokenizerIdentityMissing);
        }

        let models = self.models.clone();
        let path = artifact.path.clone();
        let expected = artifact.sha256.clone();
        let verified = tokio::task::spawn_blocking(move || {
            models.verify_artifact_cached(Path::new(&path), &expected, strict_verify)
        })
        .await;
        match verified {
            Ok(Ok(_)) => {}
            _ => return Err(ClaimRejection::DraftArtifactMismatch),
        }

        let path = artifact.path.clone();
        let info = tokio::task::spawn_blocking(move || read_gguf_info(Path::new(&path))).await;
        let info = match info {
            Ok(Ok(info)) => info,
            _ => return Err(ClaimRejection::DraftArtifactMismatch),
        };
        let kv_per_token_bytes = draft_kv_per_token_bytes_from_info(&info)
            .ok_or(ClaimRejection::DraftKvMetadataMissing)?;
        Ok(DraftResolution {
            artifact,
            kv_per_token_bytes,
        })
    }

    async fn load_model_inner(
        &self,
        record: ModelRecord,
        profile: Profile,
        requested_variant_id: Option<String>,
        strict_verify: bool,
        speculative: Option<SpeculativePlan>,
        placement: PlacementRequest,
        profile_refusal_policy: Option<RefusalPolicy>,
        startup: &CancellationToken,
    ) -> Result<LoadedModel, ApiError> {
        // One fresh probe feeds both the row and the decision: the same
        // free-VRAM reading the fit check used is the one the row records.
        // A stale startup snapshot budgeted against a card that other
        // engines had since filled, which is how a 13.4 GiB plan was
        // admitted into 5.06 GiB of real VRAM (row 420/421, 2026-12-12).
        let hardware = (self.hardware_probe)().await.ok();
        let snapshot = hardware.as_ref().map(HardwareSnapshot::from_hardware);
        let admission_free = snapshot.as_ref().map(|snap| FreeMemory {
            ram_bytes: snap.ram_available,
            vram_bytes: snap.vram_free,
        });
        let mut attempt = LoadAttempt::start(self.models.clone(), &record, admission_free)?;
        if startup.is_cancelled() {
            attempt.reject(PlanErrorKind::EngineStopping, OutcomeStage::Admission, None);
            return Err(engine_stopping_error());
        }
        // state.loaded is a cache of the registry, never authoritative.
        // Prove identity before anything is planned: the loaded handle must
        // still be the backend the registry selects now. A divergence means
        // a partial unload or a stale cache; a restart reconciles it, so
        // reject instead of guessing.
        if let Some(previous) = self.loaded.read().await.as_ref() {
            if self.loaded_diverges_from_registry(previous) {
                attempt.reject(
                    PlanErrorKind::StateRegistryDivergence,
                    OutcomeStage::Admission,
                    None,
                );
                return Err(state_registry_divergence_error());
            }
        }
        let backend = match self.select_backend(&record) {
            Ok(backend) => backend,
            Err(error) => {
                attempt.fail(
                    PlanErrorKind::BackendUnavailable,
                    OutcomeStage::Verification,
                    None,
                );
                return Err(error);
            }
        };

        let mut record = record;
        let mut variant_id = None;
        let mut refusal_policy = None;
        let mut artifact_id = format!("sha256:{}", record.sha256);
        if record.sha256.is_empty() {
            attempt.fail(
                PlanErrorKind::ArtifactMismatch,
                OutcomeStage::Verification,
                None,
            );
            return Err(ApiError::new(
                axum::http::StatusCode::CONFLICT,
                "artifact_missing",
                "the model has no registered artifact hash",
            ));
        }
        if let Some(requested_variant) = requested_variant_id.as_deref() {
            let variant = match self.models.variant(requested_variant) {
                Ok(variant) => variant,
                Err(error) => {
                    attempt.fail(
                        PlanErrorKind::ArtifactMismatch,
                        OutcomeStage::Verification,
                        None,
                    );
                    return Err(ApiError::from(error));
                }
            };
            let Some(artifact) = variant.artifact else {
                attempt.fail(
                    PlanErrorKind::ArtifactMismatch,
                    OutcomeStage::Verification,
                    None,
                );
                return Err(ApiError::new(
                    axum::http::StatusCode::CONFLICT,
                    "artifact_missing",
                    format!("variant '{requested_variant}' has no registered artifact"),
                ));
            };
            let expected_model = format!("model_{}", record.id);
            if artifact.logical_model_id.as_deref() != Some(expected_model.as_str()) {
                attempt.fail(
                    PlanErrorKind::ArtifactMismatch,
                    OutcomeStage::Verification,
                    None,
                );
                return Err(ApiError::new(
                    axum::http::StatusCode::CONFLICT,
                    "variant_model_mismatch",
                    format!("variant '{requested_variant}' belongs to another model"),
                ));
            }
            artifact_id = artifact.id;
            variant_id = Some(variant.id);
            refusal_policy = variant.refusal_policy;
        }

        // The artifact row is the source of truth for bytes, path and MoE
        // metadata. The model row only names the logical model.
        let artifact = match self.models.artifact(&artifact_id) {
            Ok(artifact) => artifact,
            Err(error) => {
                attempt.fail(
                    PlanErrorKind::ArtifactMismatch,
                    OutcomeStage::Verification,
                    None,
                );
                return Err(ApiError::from(error));
            }
        };
        let expected_model = format!("model_{}", record.id);
        if artifact.logical_model_id.as_deref() != Some(expected_model.as_str()) {
            attempt.fail(
                PlanErrorKind::ArtifactMismatch,
                OutcomeStage::Verification,
                None,
            );
            return Err(ApiError::new(
                axum::http::StatusCode::CONFLICT,
                "artifact_model_mismatch",
                "the artifact belongs to another logical model",
            ));
        }
        record.path = artifact.path;
        record.sha256 = artifact.sha256.clone();
        record.size_bytes = artifact.size_bytes;
        record.quantization = artifact.quant;
        record.expert_count = artifact.expert_count;
        record.expert_used_count = artifact.expert_used_count;
        record.moe_layer_count = artifact.moe_layer_count;
        record.expert_bytes_min = artifact.expert_bytes_min;
        record.expert_bytes_max = artifact.expert_bytes_max;
        if let Err(error) = attempt.set_identity(
            &artifact_id,
            &record.sha256,
            variant_id.as_deref(),
        ) {
            attempt.fail(
                PlanErrorKind::InvalidRequest,
                OutcomeStage::Verification,
                None,
            );
            return Err(error);
        }

        let models = self.models.clone();
        let verify_path = record.path.clone();
        let verify_hash = record.sha256.clone();
        let verification = tokio::select! {
            result = tokio::task::spawn_blocking(move || {
                models.verify_artifact_cached(Path::new(&verify_path), &verify_hash, strict_verify)
            }) => result,
            _ = startup.cancelled() => {
                attempt.fail(PlanErrorKind::EngineStopped, OutcomeStage::Verification, None);
                return Err(engine_stopping_error());
            }
        };
        match verification {
            Ok(Ok(_)) => {}
            Ok(Err(ModelError::ArtifactMismatch {
                expected,
                actual,
                path,
            })) => {
                attempt.fail(
                    PlanErrorKind::ArtifactMismatch,
                    OutcomeStage::Verification,
                    Some(actual.clone()),
                );
                return Err(ApiError::from(ModelError::ArtifactMismatch {
                    expected,
                    actual,
                    path,
                }));
            }
            Ok(Err(error)) => {
                attempt.fail(
                    PlanErrorKind::ArtifactMismatch,
                    OutcomeStage::Verification,
                    None,
                );
                return Err(ApiError::from(error));
            }
            Err(error) => {
                attempt.fail(
                    PlanErrorKind::BackendExited,
                    OutcomeStage::Verification,
                    None,
                );
                return Err(ApiError::new(
                    axum::http::StatusCode::INTERNAL_SERVER_ERROR,
                    "verification_failed",
                    error.to_string(),
                ));
            }
        }

        if startup.is_cancelled() {
            attempt.fail(PlanErrorKind::EngineStopped, OutcomeStage::Verification, None);
            return Err(engine_stopping_error());
        }

        // The profile names the context a load *aims* at, not the most the
        // model may hold. A chat-driven load carries the prompt's own size;
        // clamping that to the profile's target plans a short context, and the
        // refusal that follows (4,742 tokens on a model that holds ten times
        // more) reads as the machine being full. Let the requirement reach the
        // prompt, bounded by what the model declares, and let the fit decide
        // how many layers pay for it -- down to none, with the KV in RAM.
        let mut requirements = requirements(&record, profile);
        if let Some(required) = placement.required_context_tokens {
            let ceiling = record.context_length.unwrap_or(required).max(required);
            // Plan at the request, not at the profile's target. A 21,721-token
            // turn aimed at a 65,536-token plan spends the VRAM budget on KV
            // and leaves 7 of 44 layers on the card; the same turn planned at
            // 24,576 keeps ~25 layers and prefills in tens of seconds. Rounded
            // to 4,096 so neighbouring prompt sizes share one plan instead of
            // reloading per token.
            const STEP: u32 = 4096;
            let rounded = required.div_ceil(STEP).saturating_mul(STEP);
            let wanted = rounded.clamp(512, ceiling);
            requirements.kv_cache_bytes =
                newton_models::recommend::estimate_kv_bytes(&record, wanted);
            requirements.context_tokens = wanted;
        }
        attempt.set_stage(OutcomeStage::Admission);

        // The declared refusal posture is checked against facts before any
        // claim or reservation. A profile that declares abliterated weights
        // needs an abliterated measurement on the exact artifact; a profile
        // that declares runtime steering needs a backend that declares
        // refusal_control. Without these checks the UI's selection is a
        // label the load silently contradicts -- the silent-fallback class,
        // in the refusal layer.
        if let Some(policy) = &profile_refusal_policy {
            // The steering scale is normalized [0.0, 1.0]: 0.0 is native
            // behaviour, 1.0 is maximum steering. Out of range refuses at
            // admission, before the backend check -- the scale decision is
            // Newton's, not the backend's to discover at load time.
            if let RefusalPolicy::RuntimeSteering { strength } = policy {
                if !(0.0..=1.0).contains(strength) {
                    attempt.reject(
                        PlanErrorKind::InvalidSteeringStrength,
                        OutcomeStage::Admission,
                        None,
                    );
                    return Err(ApiError::new(
                        axum::http::StatusCode::BAD_REQUEST,
                        "invalid_steering_strength",
                        format!(
                            "runtime steering strength {strength} is outside the \
                             normalized 0.0..=1.0 scale"
                        ),
                    ));
                }
            }
            match policy {
                RefusalPolicy::RuntimeSteering { strength } => {
                    if !backend.capabilities().refusal_control {
                        attempt.reject(
                            PlanErrorKind::RefusalSteeringNotSupported,
                            OutcomeStage::Admission,
                            None,
                        );
                        return Err(ApiError::new(
                            axum::http::StatusCode::CONFLICT,
                            "refusal_steering_not_supported",
                            format!(
                                "backend '{}' does not declare refusal_control; runtime \
                                 steering at strength {strength} cannot be honored",
                                backend.name()
                            ),
                        ));
                    }
                }
                RefusalPolicy::Abliterated => {
                    let measurements = self.models.refusal_measurements(&artifact_id)?;
                    if !self.models.has_abliterated_measurement(&artifact_id)? {
                        attempt.reject(
                            PlanErrorKind::RefusalPolicyUnverified,
                            OutcomeStage::Admission,
                            None,
                        );
                        let listed = measurements
                            .iter()
                            .map(|measurement| {
                                format!(
                                    "{} {}",
                                    measurement.variant.tag(),
                                    measurement
                                        .compliance_rate
                                        .map(|rate| rate.to_string())
                                        .unwrap_or_else(|| "unmeasured".to_string())
                                )
                            })
                            .collect::<Vec<_>>()
                            .join(", ");
                        let on_record = if listed.is_empty() {
                            "no measurement".to_string()
                        } else {
                            listed
                        };
                        let mut error = ApiError::new(
                            axum::http::StatusCode::CONFLICT,
                            "refusal_policy_unverified",
                            format!(
                                "this profile declares Abliterated, but no abliterated \
                                 measurement is on record for artifact {} ({}). Record one via \
                                 POST /v1/newton/refusal-measurements {{ artifact_id, variant, \
                                 compliance_rate, benchmark, provenance }}, or set the \
                                 profile's policy to Native or Softened",
                                record.sha256, on_record
                            ),
                        );
                        error
                            .details
                            .insert("artifact_sha256".into(), json!(record.sha256));
                        error
                            .details
                            .insert("refusal_policy".into(), json!("abliterated"));
                        error.details.insert("measurements".into(), json!(&measurements));
                        return Err(error);
                    }
                }
                RefusalPolicy::Native | RefusalPolicy::Softened => {}
            }
        }

        // The speculative plan resolves against the backend's declared
        // capabilities: an in-target source replaces any draft artifact, an
        // explicit no-draft demand is refused against a backend that cannot
        // honor it, and the default (dont-care) records what the engine chose.
        let effective_speculative =
            match SpeculativePlan::resolve(speculative.clone(), &backend.capabilities()) {
                Ok(plan) => plan,
                Err(reject) => {
                    let kind = match reject.kind {
                        "spec_disabled_not_honored" => PlanErrorKind::SpecDisabledNotHonored,
                        _ => PlanErrorKind::SpeculativeUnsupported,
                    };
                    attempt.fail(kind, OutcomeStage::Admission, None);
                    return Err(ApiError::new(
                        axum::http::StatusCode::CONFLICT,
                        reject.kind,
                        format!("{}: {}", backend.name(), reject.message),
                    ));
                }
            };
        let mtp_replaced_request =
            effective_speculative.is_some() && effective_speculative != speculative;
        // The draft path runs only for a plan that actually requests a draft:
        // a backend-managed plan (the source recorded, no artifact) and an
        // honored disabled plan never reach resolve_draft.
        let requested_speculative = effective_speculative.clone().filter(|plan| {
            plan.spec_source.is_none() && plan.intent != SpeculativeIntent::Disabled
        });
        if requested_speculative
            .as_ref()
            .is_some_and(|plan| plan.draft_ctx == 0)
        {
            attempt.fail(PlanErrorKind::ClaimInvalidRequest, OutcomeStage::Admission, None);
            return Err(ApiError::bad_request("draft_ctx must be greater than zero"));
        }
        // Verify the draft before any unload. A draft rejection leaves the old
        // model loaded and serving.
        let draft_resolution = if let Some(requested) = &requested_speculative {
            match self.resolve_draft(requested, strict_verify).await {
                Ok(resolution) => Some(resolution),
                Err(rejection) => {
                    attempt.set_draft_artifact(requested.draft_artifact_sha256.clone());
                    attempt.reject(rejection_kind(&rejection), OutcomeStage::Admission, None);
                    return Err(claim_rejection_error(&rejection, attempt.outcome_id));
                }
            }
        } else {
            None
        };
        attempt.set_draft_artifact(
            draft_resolution
                .as_ref()
                .map(|resolution| resolution.artifact.sha256.clone()),
        );

        // A same-size swap must not fail because the old model still holds
        // its claim. Plan and admit as if that claim were released; the old
        // reservation is released only after a successful unload.
        let replacing = self
            .loaded
            .read()
            .await
            .as_ref()
            .map(|model| model.reservation_id.clone());
        let request = ScheduleRequest {
            model_id: record.id,
            variant_id: variant_id.clone(),
            profile_id: None,
            requirements: requirements.clone(),
            backend: BackendCandidate {
                name: backend.name().to_string(),
                capabilities: backend.capabilities(),
            },
            expert_routing: placement.expert_routing,
            kv_offload: placement.kv_offload,
            // Agent-sized contexts may use a q8_0 KV cache when the f16 plan
            // would have to reduce; the plan and its warnings always say so.
            kv_quant_allowed: true,
            required_context_tokens: placement.required_context_tokens,
        };
        // Owned, because a peer that releases VRAM replaces the plan's
        // snapshot with the fresh reading before admission.
        let mut planning_snapshot = snapshot.clone().unwrap_or_else(|| self.snapshot.clone());
                let mut peer_yield_lines: Vec<String> = Vec::new();
        let mut peer_yield_report: Option<crate::peer_yield::YieldReport> = None;
        let mut asked_peers = false;
        let mut plan = loop {
            match self.scheduler.plan_replacing(
                &request,
                &planning_snapshot,
                replacing.as_deref(),
            ) {
                Ok(plan) => break plan,
                Err(error) => {
                    let api_error = ApiError::from(error);
                    // A planning refusal says no plan fits at this reading. That
                    // is the card-full case a user actually hits, so peers are
                    // checked here too: without this the refusal names no peer
                    // and the client has no button to offer.
                    if !asked_peers && is_memory_refusal(&api_error.code) {
                        asked_peers = true;
                        if let Some(yielder) = self.peer_yielder.clone() {
                            if let Some(shortfall) = planning_shortfall(&api_error.code, &api_error.details) {
                                let report = yielder.yield_for(shortfall).await;
                                peer_yield_lines = report.row_warnings();
                                let freed = !report.released().is_empty();
                                peer_yield_report = Some(report);
                                // A release is worth one retry: the plan belongs
                                // to the card that is actually there.
                                if freed {
                                    if let Some(fresh) = (self.hardware_probe)()
                                        .await
                                        .ok()
                                        .map(|info| HardwareSnapshot::from_hardware(&info))
                                    {
                                        planning_snapshot = fresh;
                                        continue;
                                    }
                                }
                            }
                        }
                    }
                    let api_error = with_peer_yield_hints(api_error, &peer_yield_report);
                    attempt.reject(
                        scheduler_failure_kind(&api_error),
                        OutcomeStage::Admission,
                        None,
                    );
                    // Nothing was unloaded, so the old model stays.
                    return Err(api_error);
                }
            }
        };

        
        // Peer-engine yield runs here, between the plan and its admission:
        // the claim is known, nothing has been loaded, and a peer that
        // releases changes what "available" means before the fit check rules
        // on it. Without a configured yielder this is a no-op, and a planner
        // that already asked the peers above is not asked twice.
        if let Some(yielder) = self.peer_yielder.clone().filter(|_| !asked_peers) {
            // A swap must be judged against the reading the load will see once
            // the old claim is released, or replacing a 12 GB model with a
            // 15 GB one on a 16 GB card asks peers for memory that is about to
            // be freed anyway.
            let available_now = match replacing.as_deref() {
                Some(id) => self.scheduler.available_excluding(&planning_snapshot, id),
                None => self.scheduler.available(&planning_snapshot),
            };
            let shortfall = crate::peer_yield::shortfall_for(
                (plan.claim.vram_bytes, plan.claim.ram_bytes),
                (available_now.vram_bytes, available_now.ram_bytes),
            );
            if shortfall.needs_yield() {
                let report = yielder.yield_for(shortfall).await;
                peer_yield_lines = report.row_warnings();
                // A release counts when the resource the claim was short of
                // moved: a RAM-short admission is helped by an unload that
                // leaves the card alone.
                let freed = !report.released().is_empty();
                peer_yield_report = Some(report);
                if freed {
                    // Re-probe and re-plan at the freed reading: the plan's
                    // placement belongs to the card that is actually there.
                    if let Some(fresh) = (self.hardware_probe)()
                        .await
                        .ok()
                        .map(|info| HardwareSnapshot::from_hardware(&info))
                    {
                        match self.scheduler.plan_replacing(&request, &fresh, replacing.as_deref())
                        {
                            Ok(replanned) => {
                                plan = replanned;
                                planning_snapshot = fresh;
                            }
                            Err(error) => {
                                let api_error = with_peer_yield_hints(
                                    ApiError::from(error),
                                    &peer_yield_report,
                                );
                                attempt.reject(
                                    scheduler_failure_kind(&api_error),
                                    OutcomeStage::Admission,
                                    None,
                                );
                                return Err(api_error);
                            }
                        }
                    }
                }
            }
        }
        let mut warnings = Vec::new();
        if let (Some(requested), Some(resolution)) = (&requested_speculative, &draft_resolution) {
            if !backend.capabilities().speculative_decoding {
                let rejection = ClaimRejection::SpeculativeUnsupported;
                attempt.reject(rejection_kind(&rejection), OutcomeStage::Admission, None);
                return Err(claim_rejection_error(&rejection, attempt.outcome_id));
            }
            let capabilities = backend.capabilities();
            let claim_input = ClaimInput {
                target: TargetClaimInput {
                    target_artifact_sha256: Some(artifact.sha256.clone()),
                    weights_bytes: requirements.weights_bytes,
                    kv_cache_bytes: plan.kv_cache_bytes,
                    total_layers: plan.total_layers,
                    gpu_layers: plan.gpu_layers,
                    overhead_bytes: target_overhead(requirements.weights_bytes),
                    expert_cache_bytes: 0,
                    artifact_tokenizer: artifact.tokenizer.clone(),
                    model_tokenizer: record.tokenizer.clone(),
                },
                speculative: Some(SpeculativeClaimInput {
                    plan: requested.clone(),
                    draft_artifact_sha256: Some(resolution.artifact.sha256.clone()),
                    draft_artifact_tokenizer: resolution.artifact.tokenizer.clone(),
                    draft_weights_bytes: resolution.artifact.size_bytes,
                    draft_ram_bytes: 0,
                    draft_kv_per_token_bytes: resolution.kv_per_token_bytes,
                    backend_supports_speculative: capabilities.speculative_decoding,
                    backend_draft_separate_process: capabilities.draft_model_separate_process,
                }),
                streaming: None,
            };
            let available = match replacing.as_deref() {
                Some(id) => self.scheduler.available_excluding(&planning_snapshot, id),
                None => self.scheduler.available(&planning_snapshot),
            };
            match claim_for(&claim_input, &available) {
                Ok(decision) => {
                    warnings = decision.warnings;
                    plan.claim = decision.claim.target;
                    plan.draft_claim = decision.claim.draft;
                    plan.streaming_claim = decision.claim.streaming;
                    plan.speculative_decoding = true;
                }
                Err(rejection) => {
                    attempt.reject(rejection_kind(&rejection), OutcomeStage::Admission, None);
                    return Err(claim_rejection_error(&rejection, attempt.outcome_id));
                }
            }
        }
        let mut row_warnings: Vec<String> = warnings
            .iter()
            .map(|warning| warning.as_str().to_string())
            .chain(peer_yield_lines.iter().cloned())
            .chain(mtp_replaced_request.then(|| {
                "the backend speculates inside the target (mtp); the draft request was not loaded"
                    .to_string()
            }))
            .collect();
        attempt.set_warnings(row_warnings.clone());
        let mut unloaded_for_admission: Option<LoadedModel> = None;
        let reservation = loop {
            let replacing_now = if unloaded_for_admission.is_some() {
                None
            } else {
                replacing.as_deref()
            };
            match self
                .scheduler
                .admit_replacing(plan.clone(), replacing_now, &planning_snapshot)
            {
                Ok(reservation) => break reservation,
                Err(error) => {
                    let api_error =
                        with_peer_yield_hints(ApiError::from(error), &peer_yield_report);
                    // A switch is judged against the memory the old model will
                    // release, and the planner picks its placement on that
                    // projection. When admission still says no, the projection
                    // was not enough: unload the old model, read the card
                    // again, and plan against what is actually there, instead
                    // of refusing a switch that fits once the old one is gone.
                    // A switch that fits as projected never comes here, so an
                    // ordinary refusal still leaves the old model serving.
                    if unloaded_for_admission.is_none()
                        && replacing.is_some()
                        && is_memory_refusal(&api_error.code)
                    {
                        if let Some(previous) = self.loaded.write().await.take() {
                            if self.stop_loaded(&previous).await {
                                let freed_before = planning_snapshot.vram_free;
                                let mut fresh = (self.hardware_probe)()
                                    .await
                                    .ok()
                                    .map(|info| HardwareSnapshot::from_hardware(&info));
                                // `unload_model` returns when the engine is gone,
                                // not when WDDM reports the memory back. Reading
                                // at that instant plans against a card that still
                                // looks occupied, and the plan admission then
                                // rejects is a plan nobody could satisfy.
                                for _ in 0..12 {
                                    if fresh
                                        .as_ref()
                                        .is_none_or(|snapshot| snapshot.vram_free > freed_before)
                                    {
                                        break;
                                    }
                                    tokio::time::sleep(std::time::Duration::from_millis(500))
                                        .await;
                                    fresh = (self.hardware_probe)()
                                        .await
                                        .ok()
                                        .map(|info| HardwareSnapshot::from_hardware(&info));
                                }
                                // A driver that has still not reported the
                                // release plans the replacement into the room
                                // it just gave up: plan against what the card
                                // owes, and let admission re-measure before it
                                // commits.
                                let expected_free = freed_before
                                    .saturating_add(previous.plan.total_vram_bytes());
                                let fresh = fresh.map(|snapshot| {
                                    if snapshot.vram_free < expected_free {
                                        HardwareSnapshot {
                                            vram_free: expected_free,
                                            ..snapshot
                                        }
                                    } else {
                                        snapshot
                                    }
                                });
                                if let Some(fresh) = fresh {
                                    match self.scheduler.plan_replacing(&request, &fresh, None) {
                                        Ok(replanned) => {
                                            plan = replanned;
                                            planning_snapshot = fresh;
                                            unloaded_for_admission = Some(previous);
                                            continue;
                                        }
                                        Err(error) => {
                                            let api_error = with_peer_yield_hints(
                                                ApiError::from(error),
                                                &peer_yield_report,
                                            );
                                            attempt.reject(
                                                scheduler_failure_kind(&api_error),
                                                OutcomeStage::Admission,
                                                None,
                                            );
                                            // The old model was stopped to make
                                            // room and the replacement still
                                            // does not plan: put the model the
                                            // box had back before reporting the
                                            // refusal, or a refused switch
                                            // leaves nothing serving at all.
                                            if let Some(reason) =
                                                self.restore_previous(Some(previous)).await
                                            {
                                                tracing::warn!(
                                                    reason = %reason,
                                                    "the previous model could not be restored after a refused switch"
                                                );
                                            }
                                            return Err(api_error);
                                        }
                                    }
                                }
                                // No fresh reading: put the model back rather
                                // than leave the box with nothing loaded.
                                *self.loaded.write().await = Some(previous);
                            } else {
                                tracing::warn!(
                                    model = previous.record.id,
                                    "could not stop the loaded model to make room for the switch"
                                );
                                *self.loaded.write().await = Some(previous);
                            }
                        }
                    }
                    attempt.reject(
                        scheduler_failure_kind(&api_error),
                        OutcomeStage::Admission,
                        None,
                    );
                    // The switch was refused after the old model was stopped to
                    // make room, so put it back. A failed switch returns the
                    // box to the model it had, not to an empty one.
                    if let Some(previous) = unloaded_for_admission.take() {
                        if let Some(reason) = self.restore_previous(Some(previous)).await {
                            tracing::warn!(
                                reason = %reason,
                                "the previous model could not be restored after a refused switch"
                            );
                        }
                    }
                    return Err(api_error);
                }
            }
        };

        // Admission is complete. Only now may the old model go away -- unless
        // making room for the admission already stopped it.
        attempt.set_stage(OutcomeStage::Unload);
        let (previous, unload_error) = match unloaded_for_admission {
            Some(previous) => (Some(previous), None),
            None => {
                let previous = self.loaded.write().await.take();
                let unload_error = match &previous {
                    Some(previous_model) => {
                        let draft_unload = if let Some(draft) = &previous_model.draft_handle {
                            previous_model.backend.unload_model(draft.clone()).await
                        } else {
                            Ok(())
                        };
                        match draft_unload {
                            Ok(()) => match previous_model
                                .backend
                                .unload_model(previous_model.handle.clone())
                                .await
                            {
                                Ok(()) => {
                                    self.scheduler.release(&previous_model.reservation_id);
                                    None
                                }
                                Err(error) => Some(error),
                            },
                            Err(error) => Some(error),
                        }
                    }
                    None => None,
                };
                (previous, unload_error)
            }
        };
        if let Some(error) = unload_error {
            // The old reservation still stands because the unload failed.
            self.scheduler.release(&reservation.id);
            *self.loaded.write().await = previous;
            attempt.fail(PlanErrorKind::UnloadFailed, OutcomeStage::Unload, None);
            return Err(ApiError::new(
                axum::http::StatusCode::SERVICE_UNAVAILABLE,
                "unload_failed",
                format!("could not unload the current model: {error}"),
            ));
        }
        let approved_vram_bytes = self.scheduler.available(&self.snapshot).vram_bytes;
        let mut moe_plan = self.plan_moe_cache(&record, &backend);
        let mut ledger_expert_cache_bytes = 0u64;
        if moe_plan.mode != ExpertCacheMode::Disabled
            && backend.capabilities().moe_expert_cache_accounting
        {
            match self.scheduler.reserve_expert_cache(
                &reservation.id,
                moe_plan.budget.vram_bytes,
                &self.snapshot,
            ) {
                Ok(claim) => {
                    plan.claim = claim;
                    moe_plan.enforcement = ExpertCacheEnforcement::LedgerReserved;
                    ledger_expert_cache_bytes = claim.expert_cache_bytes;
                    moe_plan.reasons.push(format!(
                        "the scheduler reserved {ledger_expert_cache_bytes} expert-cache bytes in the load reservation"
                    ));
                }
                Err(error) => {
                    tracing::warn!(
                        model = record.id,
                        error = %error,
                        "the scheduler could not reserve the expert cache; the plan is disabled"
                    );
                    let mut disabled =
                        disabled_plan("the scheduler could not reserve the expert cache");
                    disabled.budget_cap = ExpertCacheBudgetCap::SchedulerHeadroom;
                    moe_plan = disabled;
                }
            }
        }
        if moe_plan.mode != ExpertCacheMode::Disabled
            && moe_plan.enforcement == ExpertCacheEnforcement::Advisory
        {
            moe_plan.reasons.push(
                "the expert cache is advisory because the backend does not declare enforceable accounting; the ledger reserves zero bytes"
                    .to_string(),
            );
        }
        let sent_to_backend = Self::should_send_moe_plan(backend.as_ref(), &moe_plan);
        // A failed load must not leave a MoE plan row. The outcome still gets
        // the plan signature and cap reason so autotune can read the attempt.
        attempt.set_plan(&plan.signature(), None, Some(moe_plan.budget_cap.as_str()));
        let config = self.build_load_config(
            &record,
            &plan,
            strict_verify,
            if sent_to_backend {
                Some(&moe_plan)
            } else {
                None
            },
        );
        attempt.set_stage(OutcomeStage::BackendLoad);
        if startup.is_cancelled() {
            attempt.fail(PlanErrorKind::EngineStopped, OutcomeStage::BackendLoad, None);
            self.scheduler.release(&reservation.id);
            return Err(engine_stopping_error());
        }
        let mut config = config;
        config.cancel = Some(startup.clone());
        let capabilities = backend.capabilities();
        let separate_draft =
            draft_resolution.is_some() && capabilities.draft_model_separate_process;
        // The in-process draft goes to the target's own command line: one
        // process tree, the target's force_stop covers the draft. The
        // drafter is the registry-resolved artifact path -- verified against
        // its SHA-256 at admission -- never a loose path.
        let in_process_draft = draft_resolution.is_some()
            && !separate_draft
            && capabilities.draft_model_in_process;
        if in_process_draft {
            let resolution = draft_resolution.as_ref().expect("a draft resolution");
            let requested = requested_speculative.as_ref().expect("a requested plan");
            config.extra.insert(
                "newton.draft_model_path".to_string(),
                json!(resolution.artifact.path.clone()),
            );
            config.extra.insert(
                "newton.draft_max_tokens".to_string(),
                json!(u64::from(requested.max_draft_tokens)),
            );
        }
        let mut draft_config = match (&draft_resolution, &requested_speculative) {
            (Some(resolution), Some(requested)) if !in_process_draft => {
                Some(self.build_draft_config(
                    &resolution.artifact,
                    requested,
                    plan.threads,
                    strict_verify,
                    Some(startup.clone()),
                ))
            }
            _ => None,
        };
        let mut draft_handle: Option<ModelHandle> = None;
        // A separate draft process starts first, so the target can connect to
        // it. A shared-process backend loads the target first and then the
        // draft into the same process.
        if separate_draft {
            let config = draft_config.take().expect("a draft config");
            match backend.load_draft_model(config).await {
                Ok(draft) => draft_handle = Some(draft),
                Err(error) => {
                    let cancelled = startup.is_cancelled();
                    attempt.fail(
                        if cancelled {
                            PlanErrorKind::EngineStopped
                        } else {
                            backend_failure_kind(&error)
                        },
                        OutcomeStage::BackendLoad,
                        None,
                    );
                    self.scheduler.release(&reservation.id);
                    if cancelled {
                        return Err(engine_stopping_error());
                    }
                    let restore = self.restore_previous(previous).await;
                    return Err(with_restore_reason(ApiError::from(error), restore));
                }
            }
        }
        let mut handle: Option<ModelHandle> = match backend.load_model(config).await {
            Ok(target) => Some(target),
            Err(error) => {
                if let Some(draft) = draft_handle.take() {
                    let _ = backend.unload_model(draft).await;
                }
                let cancelled = startup.is_cancelled();
                attempt.fail(
                    if cancelled {
                        PlanErrorKind::EngineStopped
                    } else {
                        backend_failure_kind(&error)
                    },
                    OutcomeStage::BackendLoad,
                    None,
                );
                self.scheduler.release(&reservation.id);
                if cancelled {
                    return Err(engine_stopping_error());
                }
                let restore = self.restore_previous(previous).await;
                return Err(with_restore_reason(ApiError::from(error), restore));
            }
        };
        if !separate_draft {
            if let Some(config) = draft_config.take() {
                match backend.load_draft_model(config).await {
                    Ok(draft) => draft_handle = Some(draft),
                    Err(error) => {
                        if let Some(target) = handle.take() {
                            let _ = backend.unload_model(target).await;
                        }
                        let cancelled = startup.is_cancelled();
                        attempt.fail(
                            if cancelled {
                                PlanErrorKind::EngineStopped
                            } else {
                                backend_failure_kind(&error)
                            },
                            OutcomeStage::BackendLoad,
                            None,
                        );
                        self.scheduler.release(&reservation.id);
                        if cancelled {
                            return Err(engine_stopping_error());
                        }
                        let restore = self.restore_previous(previous).await;
                        return Err(with_restore_reason(ApiError::from(error), restore));
                    }
                }
            }
        }
        let handle = handle.expect("the target handle after a successful load");
        if startup.is_cancelled() {
            if let Some(draft) = draft_handle.take() {
                let _ = backend.unload_model(draft).await;
            }
            let _ = backend.unload_model(handle.clone()).await;
            self.scheduler.release(&reservation.id);
            attempt.fail(PlanErrorKind::EngineStopped, OutcomeStage::BackendLoad, None);
            return Err(engine_stopping_error());
        }
        if !record.sha256.is_empty() {
            if let Some(reported) = backend.loaded_artifact_sha256() {
                if reported != record.sha256 {
                    if let Some(draft) = draft_handle.take() {
                        let _ = backend.unload_model(draft).await;
                    }
                    let _ = backend.unload_model(handle.clone()).await;
                    self.scheduler.release(&reservation.id);
                    attempt.fail(
                        PlanErrorKind::ArtifactMismatch,
                        OutcomeStage::BackendLoad,
                        Some(reported.clone()),
                    );
                    let error = ApiError::new(
                        axum::http::StatusCode::CONFLICT,
                        "artifact_mismatch",
                        "the backend did not confirm the registered artifact",
                    )
                    .with_details([
                        (
                            "expected_sha256".to_string(),
                            json!(record.sha256.clone()),
                        ),
                        ("actual_sha256".to_string(), json!(reported)),
                        ("path".to_string(), json!(record.path.clone())),
                    ]);
                    let restore = if startup.is_cancelled() {
                        None
                    } else {
                        self.restore_previous(previous).await
                    };
                    return Err(with_restore_reason(error, restore));
                }
            }
        }

        let moe_plan_id = self.record_moe_plan(
            &record,
            &artifact_id,
            backend.name(),
            approved_vram_bytes,
            &moe_plan,
            sent_to_backend,
            ledger_expert_cache_bytes,
            variant_id.as_deref(),
        );
        attempt.set_plan(
            &plan.signature(),
            moe_plan_id,
            Some(moe_plan.budget_cap.as_str()),
        );
        // The backend reported the model loaded. This is the second free
        // reading: it shows what the load itself took.
        let loaded_hardware = (self.hardware_probe)().await.ok();
        let loaded_snapshot = loaded_hardware.as_ref().map(HardwareSnapshot::from_hardware);
        attempt.set_load_free(loaded_snapshot.as_ref().map(|snap| FreeMemory {
            ram_bytes: snap.ram_available,
            vram_bytes: snap.vram_free,
        }));
        // WDDM shares VRAM with system RAM when a card is oversubscribed: an
        // allocation "succeeds" while the card holds far less than the plan
        // claimed, and prefill runs at PCIe rates. The plan is already
        // admitted, so this is telemetry, not a gate — and it is the one
        // field that would have made the 600 s prefill diagnosable at a
        // glance (row 421).
        if let Some(snap) = &loaded_snapshot {
            let used = snap.vram_total.saturating_sub(snap.vram_free);
            let claim = plan.claim.vram_bytes;
            if claim > 0 && used.saturating_mul(100) < claim.saturating_mul(85) {
                tracing::warn!(
                    claimed_mib = claim / (1024 * 1024),
                    held_mib = used / (1024 * 1024),
                    "wddm_spill_detected: the card holds less VRAM than the plan claimed"
                );
                row_warnings.push(format!(
                    "wddm_spill_detected: the plan claimed {} MiB of VRAM but the card holds {} MiB",
                    claim / (1024 * 1024),
                    used / (1024 * 1024)
                ));
                attempt.set_warnings(row_warnings);
            }
        }
        attempt.complete();
        let draft_backend = draft_handle.as_ref().map(|draft| DraftBackend {
            backend: backend.clone(),
            handle: draft.clone(),
        });
        let loaded = LoadedModel {
            max_context_fit_tokens: max_context_fit_tokens(&plan, &planning_snapshot),
            record,
            plan,
            backend_name: backend.name().to_string(),
            handle,
            backend,
            reservation_id: reservation.id,
            variant_id,
            artifact_id,
            refusal_policy,
            moe_plan,
            moe_plan_id,
            draft_handle,
            draft_backend,
            draft_artifact_id: draft_resolution
                .as_ref()
                .map(|resolution| resolution.artifact.id.clone()),
            draft_plan: effective_speculative,
        };
        *self.last_resource_delta
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner()) = None;
        *self.loaded.write().await = Some(loaded.clone());
        Ok(loaded)
    }

    pub async fn resource_delta(&self) -> Value {
        if let Some(delta) = self
            .last_resource_delta
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clone()
        {
            return json!(delta);
        }
        let loaded = self.loaded.read().await;
        match loaded.as_ref().and_then(|model| model.backend.take_resource_delta()) {
            Some(delta) => json!(delta),
            None => json!(null),
        }
    }

    pub fn keep_resource_delta(&self, delta: &RuntimeResourceDelta) {
        *self
            .last_resource_delta
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner()) = Some(delta.clone());
    }

    pub async fn unload(&self) -> Result<(), ApiError> {
        let _guard = self.load_lock.lock().await;
        // The same identity rule as the load path: a diverged cache must not
        // be taken down, or the registry's instance would keep serving with
        // no reservation. Engine off skips this on purpose: it force-stops
        // regardless, because a safety exit is never blocked by bookkeeping.
        if let Some(current) = self.loaded.read().await.as_ref() {
            if self.loaded_diverges_from_registry(current) {
                return Err(state_registry_divergence_error());
            }
        }
        self.unload_locked().await
    }

    async fn unload_locked(&self) -> Result<(), ApiError> {
        let current = self.loaded.write().await.take();
        if let Some(current) = current {
            // Release the ledger only after the backend confirms the unload. A
            // failed unload keeps both the model and its reservation.
            if let Some(draft) = &current.draft_handle {
                if let Err(error) = current.backend.unload_model(draft.clone()).await {
                    *self.loaded.write().await = Some(current);
                    return Err(ApiError::from(error));
                }
            }
            if let Err(error) = current
                .backend
                .unload_model(current.handle.clone())
                .await
            {
                *self.loaded.write().await = Some(current);
                return Err(ApiError::from(error));
            }
            self.scheduler.release(&current.reservation_id);
            *self
                .last_resource_delta
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner()) = None;
        }
        Ok(())
    }

    /// Watchdog: a loaded backend process can exit without an unload call.
    /// The `alive` flag and the ledger would then still say the model is
    /// loaded. This check drops the stale model and releases its reservation,
    /// so status and the next load tell the truth. Returns true when it
    /// dropped a dead model.
    pub async fn check_loaded_process(&self) -> bool {
        let _guard = self.load_lock.lock().await;
        let (exited, last_stderr) = match self.loaded.read().await.as_ref() {
            Some(model) => (
                model.backend.process_exited().await,
                model.backend.last_stderr(),
            ),
            None => (false, None),
        };
        if !exited {
            return false;
        }
        let current = self.loaded.write().await.take();
        if let Some(model) = current {
            self.scheduler.release(&model.reservation_id);
            *self
                .last_resource_delta
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner()) = None;
            // The process that died knows why; without its tail the row only
            // says "no typed failure", which is how a crashed backend hid
            // behind stream errors for a night (2026-12-16).
            match last_stderr {
                Some(tail) => tracing::warn!(
                    model_id = model.record.id,
                    model = %model.record.name,
                    stderr = %tail,
                    "the backend process exited; the model is no longer loaded"
                ),
                None => tracing::warn!(
                    model_id = model.record.id,
                    model = %model.record.name,
                    "the backend process exited; the model is no longer loaded"
                ),
            }
        }
        true
    }

    pub fn record_run(&self, run: &RunRecordInput) -> Result<i64, ApiError> {
        self.models.insert_run(run).map_err(ApiError::from)
    }

    /// True when the loaded handle is no longer the backend the registry
    /// selects for its format. state.loaded is a cache of the registry; this
    /// proves identity, not just liveness.
    fn loaded_diverges_from_registry(&self, loaded: &LoadedModel) -> bool {
        self.backends
            .select(loaded.record.format, self.hardware.best_accelerator())
            .map(|current| !Arc::ptr_eq(&current, &loaded.backend))
            .unwrap_or(true)
    }

    fn select_backend(&self, record: &ModelRecord) -> Result<Arc<dyn InferenceBackend>, ApiError> {
        let accelerator = self.hardware.best_accelerator();
        self.backends
            .select(record.format, accelerator)
            .ok_or_else(|| {
                ApiError::new(
                    axum::http::StatusCode::SERVICE_UNAVAILABLE,
                    "backend_unavailable",
                    format!(
                        "no backend supports {:?} on {:?}",
                        record.format, accelerator
                    ),
                )
            })
    }
}

fn state_registry_divergence_error() -> ApiError {
    ApiError::new(
        axum::http::StatusCode::SERVICE_UNAVAILABLE,
        "state_registry_divergence",
        "the loaded model's backend no longer matches the registry; restart Newton to reconcile",
    )
}

fn rejection_kind(rejection: &ClaimRejection) -> PlanErrorKind {
    match rejection {
        ClaimRejection::SpeculativeUnsupported => PlanErrorKind::SpeculativeUnsupported,
        ClaimRejection::DraftArtifactMismatch => PlanErrorKind::DraftArtifactMismatch,
        ClaimRejection::TokenizerIncompatible(
            DraftIncompatibilityReason::TokenizerHashVersionUnsupported,
        ) => PlanErrorKind::TokenizerHashVersionUnsupported,
        ClaimRejection::TokenizerIncompatible(
            DraftIncompatibilityReason::TokenizerHashVersionMismatch,
        ) => PlanErrorKind::TokenizerHashVersionMismatch,
        ClaimRejection::TokenizerIncompatible(
            DraftIncompatibilityReason::TokenizerIdentityPartial,
        ) => PlanErrorKind::TokenizerIdentityPartial,
        ClaimRejection::TokenizerIncompatible(_) => PlanErrorKind::TokenizerIncompatible,
        ClaimRejection::TokenizerIdentityMissing => PlanErrorKind::TokenizerIdentityMissing,
        ClaimRejection::DraftOutOfMemory => PlanErrorKind::DraftOutOfMemory,
        ClaimRejection::DraftKvMetadataMissing => PlanErrorKind::DraftKvMetadataMissing,
        ClaimRejection::SpeculativeNotReady => PlanErrorKind::SpeculativeNotReady,
        ClaimRejection::OutOfMemory => PlanErrorKind::ClaimOutOfMemory,
    }
}

fn claim_rejection_error(rejection: &ClaimRejection, outcome_id: i64) -> ApiError {
    let mut details = vec![
        ("outcome_id".to_string(), json!(outcome_id)),
        ("error_kind".to_string(), json!(rejection.reason())),
    ];
    if let Some(detail) = rejection.detail() {
        details.push(("reason".to_string(), json!(detail)));
    }
    ApiError::new(
        axum::http::StatusCode::CONFLICT,
        rejection.reason(),
        format!("speculative admission rejected: {}", rejection.reason()),
    )
    .with_details(details)
}

fn backend_failure_kind(error: &BackendError) -> PlanErrorKind {
    match error.failure() {
        Some(BackendFailure::Oom) => PlanErrorKind::Oom,
        Some(BackendFailure::PerceptionOutOfMemory) => PlanErrorKind::PerceptionOutOfMemory,
        Some(BackendFailure::ArtifactMismatch) => PlanErrorKind::ArtifactMismatch,
        Some(BackendFailure::AliasMismatch) => PlanErrorKind::AliasMismatch,
        Some(BackendFailure::WeightHashMismatch) => PlanErrorKind::WeightHashMismatch,
        Some(BackendFailure::Cancelled) => PlanErrorKind::Cancelled,
        Some(BackendFailure::RestoreFailed) => PlanErrorKind::RestoreFailed,
        Some(BackendFailure::BackendExited) => PlanErrorKind::BackendExited,
        Some(BackendFailure::Timeout) => PlanErrorKind::Timeout,
        None => PlanErrorKind::BackendExited,
    }
}

/// Scheduler rejection is an admission event, not a backend allocation event.
/// The stage keeps the two OOM classes separate in autotune.
fn scheduler_failure_kind(error: &ApiError) -> PlanErrorKind {
    match error.code.as_str() {
        "insufficient_vram" => PlanErrorKind::InsufficientVram,
        "context_exceeds_memory" => PlanErrorKind::ContextExceedsMemory,
        "insufficient_ram" | "insufficient_resources" => PlanErrorKind::ClaimOutOfMemory,
        "invalid_request" => PlanErrorKind::ClaimInvalidRequest,
        _ => PlanErrorKind::ClaimUnsupported,
    }
}

/// The largest context this plan's placement could hold under the headroom
/// rule, from the admission probe and the plan's own KV geometry. A
/// placement that keeps its KV out of VRAM reports no VRAM-driven ceiling.
fn max_context_fit_tokens(plan: &PlacementPlan, snapshot: &HardwareSnapshot) -> u32 {
    let kv_per_token = plan.kv_cache_bytes / u64::from(plan.context_tokens.max(1));
    if kv_per_token == 0 {
        return u32::MAX;
    }
    let fixed = plan.claim.vram_bytes.saturating_sub(plan.kv_cache_bytes);
    let budget = snapshot
        .vram_free
        .saturating_sub(newton_scheduler::memory::vram_headroom(snapshot));
    let largest = budget
        .saturating_sub(fixed)
        .checked_div(kv_per_token)
        .unwrap_or(0);
    let vram_fit = largest.min(u64::from(u32::MAX)) as u32;
    // The loaded plan is already being served: its own context is real, even
    // when the KV sits partly in host RAM and the VRAM-only arithmetic comes
    // out below it. The ceiling never lies downward about a live plan.
    vram_fit.max(plan.context_tokens)
}

fn moe_metadata(record: &ModelRecord) -> Option<MoeMetadata> {
    let expert_count = record.expert_count?;
    // Use the MoE layer count from the expert tensor table. The total block
    // count includes dense attention layers and is not a safe fallback.
    let layer_count = record.moe_layer_count?;
    if expert_count == 0 || layer_count == 0 {
        return None;
    }
    // A missing maximum is not zero. The planner turns it into
    // `UnknownExpertSize` and makes no numeric budget.
    Some(MoeMetadata {
        layer_count,
        expert_count_per_layer: expert_count,
        expert_bytes: record.expert_bytes_max,
        top_k: record.expert_used_count.unwrap_or(0),
        activation_sparsity: 0.0,
        latent_width: record.latent_width,
        shared_expert: record.shared_expert,
    })
}

fn registered_model(record: &ModelRecord, backend_name: &str) -> RegisteredModel {
    RegisteredModel {
        id: ModelId::new(format!("model_{}", record.id)),
        display_name: record.name.clone(),
        architecture: record
            .architecture
            .clone()
            .unwrap_or_else(|| "unknown".to_string()),
        parameter_count: record.parameter_count,
        license: record.license.clone(),
        backend_compatibility: vec![backend_name.to_string()],
    }
}

fn model_artifact(record: &ModelRecord) -> ModelArtifact {
    let original_filename = Path::new(&record.path)
        .file_name()
        .map(|name| name.to_string_lossy().to_string())
        .unwrap_or_else(|| record.name.clone());
    let imported_at = record.imported_at.max(0) as u64;
    ModelArtifact {
        id: ArtifactId::from_sha256(&record.sha256),
        sha256: record.sha256.clone(),
        path: record.path.clone(),
        size_bytes: record.size_bytes,
        format: record.format,
        verified_at: Some(imported_at),
        provenance: ModelProvenance {
            source: "local-import".to_string(),
            download_url: None,
            imported_at,
            original_filename,
        },
    }
}

fn with_restore_reason(mut error: ApiError, reason: Option<String>) -> ApiError {
    if let Some(reason) = reason {
        error.details.extend([
            ("restore_failed".to_string(), json!(true)),
            ("restore_reason".to_string(), json!(reason)),
            (
                "restore_events".to_string(),
                json!("/v1/newton/restore-events"),
            ),
        ]);
    }
    error
}

fn enforcement_name(enforcement: ExpertCacheEnforcement) -> &'static str {
    match enforcement {
        ExpertCacheEnforcement::None => "none",
        ExpertCacheEnforcement::Advisory => "advisory",
        ExpertCacheEnforcement::LedgerReserved => "ledger_reserved",
    }
}

fn engine_off_error() -> ApiError {
    ApiError::new(
        axum::http::StatusCode::CONFLICT,
        "engine_off",
        "the engine is off; call POST /v1/newton/engine/on",
    )
}

fn engine_starting_error() -> ApiError {
    ApiError::new(
        axum::http::StatusCode::CONFLICT,
        "engine_starting",
        "a model load is in progress; wait for it to finish or call POST /v1/newton/engine/off",
    )
}

fn engine_stopping_error() -> ApiError {
    ApiError::new(
        axum::http::StatusCode::CONFLICT,
        "engine_stopping",
        "the engine is stopping; wait for it to reach off",
    )
}

fn engine_error_error() -> ApiError {
    ApiError::new(
        axum::http::StatusCode::SERVICE_UNAVAILABLE,
        "engine_error",
        "engine off did not finish; call POST /v1/newton/engine/off again",
    )
}

fn engine_error_for(state: EngineState) -> ApiError {
    match state {
        EngineState::Off => engine_off_error(),
        EngineState::Starting => engine_starting_error(),
        EngineState::Stopping => engine_stopping_error(),
        EngineState::Error => engine_error_error(),
        EngineState::On => engine_stopping_error(),
    }
}

fn engine_failure_kind(state: EngineState) -> PlanErrorKind {
    match state {
        EngineState::Off => PlanErrorKind::EngineOff,
        EngineState::Error => PlanErrorKind::EngineError,
        EngineState::On | EngineState::Starting | EngineState::Stopping => {
            PlanErrorKind::EngineStopping
        }
    }
}

fn now_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_secs())
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
    use std::sync::{Arc, Mutex as StdMutex};

    use async_trait::async_trait;
    use axum::body::{to_bytes, Body};
    use axum::http::{Request, StatusCode};
    use tower::ServiceExt;
    use newton_backends::{BackendRegistry, LlamaCppBackend, LlamaCppConfig, LlamaGpu};
    use newton_core::{
        Accelerator, AcceptancePolicy, BackendCapabilities, BackendError, BackendMetrics, CpuInfo,
        FinishReason, GenerationEvent, GenerationRequest, GenerationStream, GpuInfo, GpuVendor,
        HardwareInfo, KvOffload, MemoryInfo, MemoryPlacement, ModelFormat,
    };
    use newton_moe::{ExpertCacheBudgetCap, ExpertCacheMode};
    use tokio_util::sync::CancellationToken;

    const GIB: u64 = 1024 * 1024 * 1024;
    /// What the fake backend pins in host RAM under `kv_offload auto`. The
    /// reclaim test watches the probe return to baseline after engine off.
    const HOST_KV_HOLD_BYTES: u64 = 512 * 1024 * 1024;
    static NEXT_TEMP: AtomicU64 = AtomicU64::new(1);

    fn next_temp() -> u64 {
        NEXT_TEMP.fetch_add(1, Ordering::SeqCst)
    }

    /// Fails exactly one load. The event log proves the order of the swap.
    struct FlakyBackend {
        next: AtomicU64,
        fail_next: AtomicBool,
        fail_oom: AtomicBool,
        change_file_on_failure: StdMutex<Option<PathBuf>>,
        last_config: StdMutex<Option<ModelLoadConfig>>,
        events: StdMutex<Vec<String>>,
        moe_accounting: AtomicBool,
        moe_capability: AtomicBool,
        alive: AtomicBool,
        draft_alive: AtomicBool,
        force_stop_fails: AtomicBool,
        draft_force_stop_fails: AtomicBool,
        speculative: AtomicBool,
        separate_draft: AtomicBool,
        fail_draft: AtomicBool,
        long_stream: AtomicBool,
        load_error_code: StdMutex<Option<String>>,
        kv_offload_capability: AtomicBool,
        host_kv_hold: Arc<AtomicU64>,
    }

    impl FlakyBackend {
        fn new() -> Self {
            Self {
                next: AtomicU64::new(1),
                fail_next: AtomicBool::new(false),
                fail_oom: AtomicBool::new(false),
                change_file_on_failure: StdMutex::new(None),
                last_config: StdMutex::new(None),
                events: StdMutex::new(Vec::new()),
                moe_accounting: AtomicBool::new(true),
                moe_capability: AtomicBool::new(true),
                alive: AtomicBool::new(false),
                draft_alive: AtomicBool::new(false),
                force_stop_fails: AtomicBool::new(false),
                draft_force_stop_fails: AtomicBool::new(false),
                speculative: AtomicBool::new(true),
                separate_draft: AtomicBool::new(true),
                fail_draft: AtomicBool::new(false),
                long_stream: AtomicBool::new(false),
                load_error_code: StdMutex::new(None),
                kv_offload_capability: AtomicBool::new(false),
                host_kv_hold: Arc::new(AtomicU64::new(0)),
            }
        }

        fn set_moe_accounting(&self, value: bool) {
            self.moe_accounting.store(value, Ordering::SeqCst);
        }

        fn set_moe_capability(&self, value: bool) {
            self.moe_capability.store(value, Ordering::SeqCst);
        }

        fn set_fail_oom(&self, value: bool) {
            self.fail_oom.store(value, Ordering::SeqCst);
        }

        fn set_kv_offload_capability(&self, value: bool) {
            self.kv_offload_capability.store(value, Ordering::SeqCst);
        }

        /// The host KV bytes this backend holds while a `kv_offload auto`
        /// model is loaded. The test's hardware probe reads the same counter.
        fn host_kv_hold(&self) -> Arc<AtomicU64> {
            self.host_kv_hold.clone()
        }

        fn held_host_kv_bytes(&self) -> u64 {
            self.host_kv_hold.load(Ordering::SeqCst)
        }

        fn set_load_error_code(&self, code: &str) {
            *self
                .load_error_code
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner()) = Some(code.to_string());
        }

        fn set_separate_draft(&self, value: bool) {
            self.separate_draft.store(value, Ordering::SeqCst);
        }

        fn record(&self, event: &str) {
            self.events
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .push(event.to_string());
        }

        fn events(&self) -> Vec<String> {
            self.events
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .clone()
        }

        fn change_file_on_failure(&self, path: PathBuf) {
            *self
                .change_file_on_failure
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner()) = Some(path);
        }
    }

    #[async_trait]
    impl InferenceBackend for FlakyBackend {
        fn name(&self) -> &str {
            "flaky"
        }

        fn capabilities(&self) -> BackendCapabilities {
            BackendCapabilities {
                formats: vec![ModelFormat::Gguf],
                accelerators: vec![Accelerator::Cpu],
                gpu_layer_offload: false,
                cpu_offload: true,
                kv_cache_control: true,
                kv_cache_placement: vec![MemoryPlacement::Ram],
                streaming_cancellation: true,
                mmap: true,
                moe_expert_cache: self.moe_capability.load(Ordering::SeqCst),
                moe_expert_cache_accounting: self.moe_accounting.load(Ordering::SeqCst),
                speculative_decoding: self.speculative.load(Ordering::SeqCst),
                draft_model_separate_process: self.separate_draft.load(Ordering::SeqCst),
                max_context_length: Some(131_072),
                kv_offload: self.kv_offload_capability.load(Ordering::SeqCst),
                ..Default::default()
            }
        }

        fn metrics(&self) -> BackendMetrics {
            BackendMetrics::default()
        }

        async fn detect_hardware(&self) -> newton_core::Result<HardwareInfo> {
            Ok(HardwareInfo::default())
        }

        async fn load_model(&self, config: ModelLoadConfig) -> newton_core::Result<ModelHandle> {
            *self
                .last_config
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner()) = Some(config.clone());
            if self.fail_next.swap(false, Ordering::SeqCst) {
                self.record("load_failed");
                if let Some(path) = self
                    .change_file_on_failure
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner())
                    .take()
                {
                    let _ = std::fs::OpenOptions::new()
                        .append(true)
                        .open(&path)
                        .and_then(|mut file| file.write_all(b"changed"));
                    self.record("file_changed");
                }
                if let Some(code) = self
                    .load_error_code
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner())
                    .take()
                {
                    return Err(BackendError::new(code, "forced handshake failure"));
                }
                if self.fail_oom.load(Ordering::SeqCst) {
                    return Err(BackendError::new(
                        "out_of_memory",
                        "llama-server: bad allocation while creating the context",
                    ));
                }
                return Err(BackendError::new(
                    "test_load_failure",
                    "forced failure after the old model was unloaded",
                ));
            }
            self.record("load_ok");
            self.alive.store(true, Ordering::SeqCst);
            if config.kv_offload == Some(KvOffload::Auto) {
                self.host_kv_hold
                    .store(HOST_KV_HOLD_BYTES, Ordering::SeqCst);
                self.record("host_kv_held");
            }
            Ok(ModelHandle {
                id: format!("flaky-{}", self.next.fetch_add(1, Ordering::SeqCst)),
            })
        }

        async fn load_draft_model(
            &self,
            config: ModelLoadConfig,
        ) -> newton_core::Result<ModelHandle> {
            *self
                .last_config
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner()) = Some(config);
            if self.fail_draft.swap(false, Ordering::SeqCst) {
                self.record("draft_load_failed");
                return Err(BackendError::new(
                    "test_draft_failure",
                    "forced draft load failure",
                ));
            }
            self.record("draft_load_ok");
            self.draft_alive.store(true, Ordering::SeqCst);
            Ok(ModelHandle {
                id: format!("flaky-draft-{}", self.next.fetch_add(1, Ordering::SeqCst)),
            })
        }

        async fn generate(
            &self,
            _handle: &ModelHandle,
            _request: GenerationRequest,
            cancel: CancellationToken,
        ) -> newton_core::Result<GenerationStream> {
            let (sender, receiver) = tokio::sync::mpsc::channel(8);
            let request_id = format!("flaky-gen-{}", self.next.fetch_add(1, Ordering::SeqCst));
            let id = request_id.clone();
            let long = self.long_stream.load(Ordering::SeqCst);
            let stream_cancel = cancel.clone();
            tokio::spawn(async move {
                let _ = sender
                    .send(GenerationEvent::Started {
                        request_id: id.clone(),
                    })
                    .await;
                let _ = sender
                    .send(GenerationEvent::Token {
                        request_id: id.clone(),
                        text: "ok".to_string(),
                        index: 0,
                    })
                    .await;
                if long {
                    tokio::select! {
                        _ = cancel.cancelled() => {
                            let _ = sender
                                .send(GenerationEvent::Finished {
                                    request_id: id,
                                    finish_reason: FinishReason::Cancelled,
                                    prompt_tokens: None,
                                    completion_tokens: 1,
                                    prompt_tokens_cached: None,
                            draft_counters: None
                                })
                                .await;
                        }
                        _ = tokio::time::sleep(Duration::from_secs(30)) => {
                            let _ = sender
                                .send(GenerationEvent::Finished {
                                    request_id: id,
                                    finish_reason: FinishReason::Stop,
                                    prompt_tokens: None,
                                    completion_tokens: 1,
                                    prompt_tokens_cached: None,
                            draft_counters: None
                                })
                                .await;
                        }
                    }
                } else {
                    let _ = sender
                        .send(GenerationEvent::Finished {
                            request_id: id,
                            finish_reason: FinishReason::Stop,
                            prompt_tokens: None,
                            completion_tokens: 1,
                            prompt_tokens_cached: None,
                            draft_counters: None
                        })
                        .await;
                }
            });
            Ok(GenerationStream::new(request_id, receiver, stream_cancel))
        }

        async fn unload_model(&self, handle: ModelHandle) -> newton_core::Result<()> {
            if handle.id.contains("draft") {
                self.draft_alive.store(false, Ordering::SeqCst);
            } else {
                self.alive.store(false, Ordering::SeqCst);
            }
            self.record("unload");
            if self.host_kv_hold.swap(0, Ordering::SeqCst) > 0 {
                self.record("host_kv_released");
            }
            Ok(())
        }

        async fn force_stop(&self) -> newton_core::Result<()> {
            if self.force_stop_fails.load(Ordering::SeqCst)
                || self.draft_force_stop_fails.load(Ordering::SeqCst)
            {
                return Err(BackendError::new(
                    "backend_alive",
                    "the forced stop failed",
                ));
            }
            self.alive.store(false, Ordering::SeqCst);
            self.draft_alive.store(false, Ordering::SeqCst);
            Ok(())
        }

        fn process_alive(&self) -> bool {
            self.alive.load(Ordering::SeqCst) || self.draft_alive.load(Ordering::SeqCst)
        }
    }

    /// A load that waits for the startup token. It proves that off cancels a
    /// load in progress instead of waiting for it.
    struct SlowBackend {
        started: AtomicBool,
    }

    impl SlowBackend {
        fn new() -> Self {
            Self {
                started: AtomicBool::new(false),
            }
        }
    }

    #[async_trait]
    impl InferenceBackend for SlowBackend {
        fn name(&self) -> &str {
            "slow"
        }

        fn capabilities(&self) -> BackendCapabilities {
            BackendCapabilities {
                formats: vec![ModelFormat::Gguf],
                accelerators: vec![Accelerator::Cpu],
                gpu_layer_offload: false,
                cpu_offload: true,
                kv_cache_control: true,
                kv_cache_placement: vec![MemoryPlacement::Ram],
                streaming_cancellation: true,
                mmap: true,
                max_context_length: Some(131_072),
                ..Default::default()
            }
        }

        fn metrics(&self) -> BackendMetrics {
            BackendMetrics::default()
        }

        async fn detect_hardware(&self) -> newton_core::Result<HardwareInfo> {
            Ok(HardwareInfo::default())
        }

        async fn load_model(&self, config: ModelLoadConfig) -> newton_core::Result<ModelHandle> {
            self.started.store(true, Ordering::SeqCst);
            if let Some(cancel) = config.cancel {
                cancel.cancelled().await;
                return Err(BackendError::new("cancelled", "the load was cancelled"));
            }
            tokio::time::sleep(Duration::from_secs(30)).await;
            Ok(ModelHandle {
                id: "slow-1".to_string(),
            })
        }

        async fn generate(
            &self,
            _handle: &ModelHandle,
            _request: GenerationRequest,
            _cancel: CancellationToken,
        ) -> newton_core::Result<GenerationStream> {
            Err(BackendError::new(
                "not_implemented",
                "the slow test backend does not generate text",
            ))
        }

        async fn unload_model(&self, _handle: ModelHandle) -> newton_core::Result<()> {
            Ok(())
        }
    }

    fn test_dir() -> PathBuf {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/test-tmp");
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    /// CPU-only hardware with enough RAM for the tiny fixture. The default
    /// `HardwareInfo` has no memory, so admission would reject every load.
    fn test_hardware() -> HardwareInfo {
        HardwareInfo {
            cpu: CpuInfo {
                brand: "test".into(),
                logical_cores: 8,
                physical_cores: 4,
                arch: "x86_64".into(),
            },
            memory: MemoryInfo {
                total_bytes: 8 * GIB,
                available_bytes: 6 * GIB,
            },
            gpus: vec![GpuInfo {
                vendor: GpuVendor::Nvidia,
                name: "test gpu".into(),
                vram_total_bytes: Some(8 * GIB),
                vram_free_bytes: Some(8 * GIB),
                driver: None,
                accelerators: vec![Accelerator::Cuda],
            }],
            ..Default::default()
        }
    }

    #[test]
    fn fits_here_context_matches_largest_fitting_context_at_the_same_probe() {
        // The panel's number and a rejection's arithmetic come from the same
        // scheduler plan at the same snapshot, so they cannot disagree. Two
        // states pin the property: one where the plan admits (the Fits pair
        // equals the plan's context and kv kind), one where the plan rejects
        // (the pair equals the fit detail's weights/available).
        let db_path = test_dir().join(format!(
            "newton-api-fits-here-{}-{}.db",
            std::process::id(),
            next_temp()
        ));
        let store = ModelStore::open(&db_path).unwrap();
        let fixture = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../newton-models/tests/fixtures/tinymoe2m.F16.gguf");
        let record = store.import_gguf(&fixture).unwrap();

        let mut backends = BackendRegistry::new();
        backends.register(Arc::new(SlowBackend::new())).expect("the backend registers");

        // Roomy: the plan admits, so fits_here reports the plan's own pair.
        let roomy = AppState::new(cpu_hardware(), backends, store, None);
        let plan = roomy.plan_model(&record, Profile::Performance).expect("the roomy plan admits");
        let total_artifact_bytes = record.total_artifact_bytes.unwrap_or(record.size_bytes);
        // SlowBackend declares mmap: on a CPU-only snapshot the resident
        // budget is 0 and the whole artifact streams from disk.
        assert_eq!(
            roomy.fits_here_context(&record),
            FitHereContext::FitsStreaming {
                ctx: plan.context_tokens,
                kv_kind: plan.kv_cache_type,
                total_artifact_bytes,
                resident_bytes: plan.claim.vram_bytes,
                streamed_bytes: total_artifact_bytes - plan.claim.vram_bytes,
            },
        );

        // Tight: almost no memory, so the weights themselves cannot fit and
        // the plan rejects with a fit detail to mirror.
        drop(roomy);
        let store = ModelStore::open(&db_path).unwrap();
        let mut backends = BackendRegistry::new();
        backends.register(Arc::new(SlowBackend::new())).expect("the backend registers");
        let mut tight = cpu_hardware();
        tight.memory.available_bytes = 1024;
        let tight_state = AppState::new(tight, backends, store, None);
        let fits_here = tight_state.fits_here_context(&record);
        match tight_state.plan_model(&record, Profile::Performance) {
            Ok(_) => panic!("the tight plan was expected to reject"),
            Err(error) => {
                let detail = |key: &str| {
                    error.details.get(key).and_then(serde_json::Value::as_u64)
                };
                match detail("largest_fitting_context") {
                    Some(largest) if largest >= 512 => assert_eq!(
                        fits_here,
                        FitHereContext::Fits {
                            ctx: largest as u32,
                            kv_kind: KvCacheType::F16,
                            total_artifact_bytes: record
                                .total_artifact_bytes
                                .unwrap_or(record.size_bytes),
                            fit_input_bytes: record
                                .total_artifact_bytes
                                .unwrap_or(record.size_bytes),
                        },
                    ),
                    Some(_) => assert_eq!(
                        fits_here,
                        FitHereContext::WeightsDoNotFit {
                            weights_bytes: detail("weights_bytes").unwrap_or(0),
                            usable_vram_bytes: detail("available_bytes").unwrap_or(0),
                        },
                    ),
                    None => {
                        // A pre-ladder rejection (insufficient_ram and
                        // friends) carries no fit arithmetic, so the honest
                        // answer is Unknown with the rejection's own reason,
                        // never a fabricated or trained number.
                        assert_eq!(
                            fits_here,
                            FitHereContext::Unknown { reason: error.message.clone() },
                        );
                    }
                }
            }
        }
        drop(tight_state);
        std::fs::remove_file(&db_path).ok();
    }

    #[tokio::test]
    async fn does_not_fit_hardware_rejects_archive_of_a_model_that_fits_on_an_empty_card() {
        // The operator reads the panel's free-VRAM number while the card is
        // held by something else, and would retire a model that fits on an
        // empty card. The write-time check compares the model's weights
        // against the card's total minus the headroom rule, never the
        // current free reading.
        let db_path = test_dir().join(format!(
            "newton-api-archive-check-{}-{}.db",
            std::process::id(),
            next_temp()
        ));
        let store = ModelStore::open(&db_path).unwrap();
        let fixture = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../newton-models/tests/fixtures/tinymoe2m.F16.gguf");
        let record = store.import_gguf(&fixture).unwrap();
        let state = AppState::new(
            test_hardware(),
            BackendRegistry::new(),
            store,
            None,
        );

        // The card is 8 GiB: total minus headroom leaves about 7 GiB usable.
        // The claimed free-at-measurement reading (5.06 GiB) must not decide.
        let reason = ArchiveReason::DoesNotFitHardware {
            weights_bytes: 6 * GIB,
            usable_vram_bytes: 5_063_548_928,
            measured_at: 1_765_603_200,
        };
        let error = state
            .validate_archive_reason(&record, &reason)
            .await
            .expect_err("a model that fits cannot be retired as does_not_fit_hardware");
        assert_eq!(error.code, "archive_reason_invalid");
        assert!(
            error.message.contains("empty card"),
            "the refusal says why: {}",
            error.message
        );
        assert_eq!(
            state.models.get(record.id).unwrap().archived,
            false,
            "the refusal happens before the archive is written"
        );

        // A model that genuinely does not fit passes the check.
        let mut oversized = record.clone();
        oversized.size_bytes = 20 * GIB;
        oversized.total_artifact_bytes = Some(20 * GIB);
        state
            .validate_archive_reason(&oversized, &reason)
            .await
            .expect("a model that cannot fit on the empty card is honestly retired");

        // The KV clause has teeth: weights the weights-only reading would
        // call fitting (so it would refuse the reason as a lie) are pushed
        // out by the KV at the smallest usable context. A 4,096-token turn
        // is the floor of "can serve here", and this model cannot serve it.
        assert!(
            newton_models::estimate_kv_bytes(&record, 4_096) > 0,
            "the fixture carries KV geometry"
        );
        let min_kv = newton_models::estimate_kv_bytes(&record, 4_096);
        let mut boundary = record.clone();
        // Weights at (usable - min_kv/2): the weights-only arithmetic calls
        // them fitting, but weights + KV(4,096) + headroom exceeds the card,
        // so the reason is true and the archive passes.
        boundary.size_bytes = 7 * GIB - min_kv / 2;
        boundary.total_artifact_bytes = Some(7 * GIB - min_kv / 2);
        state
            .validate_archive_reason(&boundary, &reason)
            .await
            .expect("weights that fit but KV that cannot hold 4,096 tokens do not fit here");
        std::fs::remove_file(&db_path).ok();
    }

    #[tokio::test]
    async fn archive_reason_usable_vram_is_card_total_minus_headroom_not_free() {
        // Model 3 is archived while hermes holds the card. The stored reason
        // must say "the weights did not fit in the card's usable VRAM", not
        // "in the 0.34 GiB the busy card happened to show". The finalize
        // step overwrites weights and usable with the same arithmetic the
        // write-time check used; the caller's measured_at stands.
        let db_path = test_dir().join(format!(
            "newton-api-reason-freeze-{}-{}.db",
            std::process::id(),
            next_temp()
        ));
        let store = ModelStore::open(&db_path).unwrap();
        let fixture = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../newton-models/tests/fixtures/tinymoe2m.F16.gguf");
        let record = store.import_gguf(&fixture).unwrap();
        let state = Arc::new(AppState::new(
            test_hardware(),
            BackendRegistry::new(),
            store,
            None,
        ));
        // The card is held: the fresh probe sees almost no free VRAM while
        // the total is unchanged.
        let inner = Arc::into_inner(state).expect("the test owns the state");
        let mut held = test_hardware();
        held.gpus[0].vram_free_bytes = Some(346 * 1024 * 1024);
        let mut state = inner;
        state.hardware_probe = {
            let owned = held;
            Arc::new(move || {
                let owned = owned.clone();
                Box::pin(async move { Ok(owned) })
            })
        };
        let state = Arc::new(state);
        let claimed = ArchiveReason::DoesNotFitHardware {
            weights_bytes: 6 * GIB,
            usable_vram_bytes: 5_063_548_928,
            measured_at: 1_765_603_200,
        };
        let stored = state
            .finalize_archive_reason(&record, &claimed)
            .await
            .unwrap();
        let ArchiveReason::DoesNotFitHardware {
            weights_bytes,
            usable_vram_bytes,
            measured_at,
        } = stored
        else {
            panic!("the reason keeps its kind");
        };
        // The card's total minus the scheduler's headroom rule, not the
        // busy reading.
        assert_eq!(usable_vram_bytes, 7 * GIB);
        // The artifact's actual weights, not the operator's claim.
        assert_eq!(weights_bytes, record.size_bytes);
        // The decision's timestamp stands.
        assert_eq!(measured_at, 1_765_603_200);
        std::fs::remove_file(&db_path).ok();
    }

    fn cpu_hardware() -> HardwareInfo {
        HardwareInfo {
            cpu: CpuInfo {
                brand: "test".into(),
                logical_cores: 8,
                physical_cores: 4,
                arch: "x86_64".into(),
            },
            memory: MemoryInfo {
                total_bytes: 8 * GIB,
                available_bytes: 6 * GIB,
            },
            gpus: Vec::new(),
            ..Default::default()
        }
    }

    fn temp_gguf() -> PathBuf {
        let path = test_dir().join(format!(
            "newton-api-swap-{}-{}.gguf",
            std::process::id(),
            next_temp()
        ));
        let mut buffer = Vec::new();
        buffer.extend_from_slice(b"GGUF");
        buffer.extend_from_slice(&3u32.to_le_bytes());
        buffer.extend_from_slice(&0u64.to_le_bytes());
        buffer.extend_from_slice(&4u64.to_le_bytes());
        for (key, value) in [
            ("general.architecture", "llama"),
            ("general.name", "Swap Test Model"),
            ("llama.context_length", "8192"),
            ("llama.block_count", "32"),
        ] {
            buffer.extend_from_slice(&(key.len() as u64).to_le_bytes());
            buffer.extend_from_slice(key.as_bytes());
            if value.chars().all(|character| character.is_ascii_digit())
                && !key.ends_with("architecture")
                && !key.ends_with("name")
            {
                buffer.extend_from_slice(&4u32.to_le_bytes());
                buffer.extend_from_slice(&value.parse::<u32>().unwrap().to_le_bytes());
            } else {
                buffer.extend_from_slice(&8u32.to_le_bytes());
                buffer.extend_from_slice(&(value.len() as u64).to_le_bytes());
                buffer.extend_from_slice(value.as_bytes());
            }
        }
        let mut file = std::fs::File::create(&path).unwrap();
        file.write_all(&buffer).unwrap();
        path
    }

    fn push_text(buffer: &mut Vec<u8>, text: &str) {
        buffer.extend_from_slice(&(text.len() as u64).to_le_bytes());
        buffer.extend_from_slice(text.as_bytes());
    }

    fn push_text_value(buffer: &mut Vec<u8>, key: &str, value: &str) {
        push_text(buffer, key);
        buffer.extend_from_slice(&8u32.to_le_bytes());
        push_text(buffer, value);
    }

    fn push_u32_value(buffer: &mut Vec<u8>, key: &str, value: u32) {
        push_text(buffer, key);
        buffer.extend_from_slice(&4u32.to_le_bytes());
        buffer.extend_from_slice(&value.to_le_bytes());
    }

    fn push_string_array(buffer: &mut Vec<u8>, key: &str, values: &[&str]) {
        push_text(buffer, key);
        buffer.extend_from_slice(&9u32.to_le_bytes());
        buffer.extend_from_slice(&8u32.to_le_bytes());
        buffer.extend_from_slice(&(values.len() as u64).to_le_bytes());
        for value in values {
            push_text(buffer, value);
        }
    }

    fn push_i32_array(buffer: &mut Vec<u8>, key: &str, values: &[i32]) {
        push_text(buffer, key);
        buffer.extend_from_slice(&9u32.to_le_bytes());
        buffer.extend_from_slice(&5u32.to_le_bytes());
        buffer.extend_from_slice(&(values.len() as u64).to_le_bytes());
        for value in values {
            buffer.extend_from_slice(&value.to_le_bytes());
        }
    }

    /// A tiny GGUF with a real token list and KV metadata. Model type, token
    /// list and special tokens are the identity; the name and file bytes are
    /// not.
    fn temp_tokenizer_gguf(name: &str, tokens: &[&str]) -> PathBuf {
        let path = test_dir().join(format!(
            "newton-api-tokenizer-{}-{}.gguf",
            std::process::id(),
            next_temp()
        ));
        let mut buffer = Vec::new();
        buffer.extend_from_slice(b"GGUF");
        buffer.extend_from_slice(&3u32.to_le_bytes());
        buffer.extend_from_slice(&0u64.to_le_bytes());
        buffer.extend_from_slice(&13u64.to_le_bytes());
        push_text_value(&mut buffer, "general.architecture", "llama");
        push_text_value(&mut buffer, "general.name", name);
        push_text_value(&mut buffer, "tokenizer.ggml.model", "llama");
        push_string_array(&mut buffer, "tokenizer.ggml.tokens", tokens);
        push_i32_array(
            &mut buffer,
            "tokenizer.ggml.token_type",
            &vec![1i32; tokens.len()],
        );
        push_string_array(&mut buffer, "tokenizer.ggml.merges", &["a b"]);
        push_u32_value(&mut buffer, "tokenizer.ggml.bos_token_id", 1);
        push_u32_value(&mut buffer, "tokenizer.ggml.eos_token_id", 2);
        push_u32_value(&mut buffer, "llama.block_count", 2);
        push_u32_value(&mut buffer, "llama.embedding_length", 16);
        push_u32_value(&mut buffer, "llama.attention.head_count", 2);
        push_u32_value(&mut buffer, "llama.attention.head_count_kv", 1);
        push_u32_value(&mut buffer, "llama.context_length", 4096);
        std::fs::write(&path, buffer).unwrap();
        path
    }

    /// A tokenizer GGUF with no KV metadata. The tokenizer identity is valid,
    /// but the draft KV cost is unknown.
    fn temp_tokenizer_gguf_without_kv(name: &str, tokens: &[&str]) -> PathBuf {
        let path = test_dir().join(format!(
            "newton-api-tokenizer-nokv-{}-{}.gguf",
            std::process::id(),
            next_temp()
        ));
        let mut buffer = Vec::new();
        buffer.extend_from_slice(b"GGUF");
        buffer.extend_from_slice(&3u32.to_le_bytes());
        buffer.extend_from_slice(&0u64.to_le_bytes());
        buffer.extend_from_slice(&8u64.to_le_bytes());
        push_text_value(&mut buffer, "general.architecture", "llama");
        push_text_value(&mut buffer, "general.name", name);
        push_text_value(&mut buffer, "tokenizer.ggml.model", "llama");
        push_string_array(&mut buffer, "tokenizer.ggml.tokens", tokens);
        push_i32_array(
            &mut buffer,
            "tokenizer.ggml.token_type",
            &vec![1i32; tokens.len()],
        );
        push_string_array(&mut buffer, "tokenizer.ggml.merges", &["a b"]);
        push_u32_value(&mut buffer, "tokenizer.ggml.bos_token_id", 1);
        push_u32_value(&mut buffer, "tokenizer.ggml.eos_token_id", 2);
        std::fs::write(&path, buffer).unwrap();
        path
    }

    async fn load_speculative_fails(env: &TestEnv, plan: SpeculativePlan) -> ApiError {
        match env
            .state
            .load_model_with_speculative(
                env.record.clone(),
                Profile::Balanced,
                None,
                false,
                Some(plan),
            )
            .await
        {
            Ok(_) => panic!("the speculative load must fail"),
            Err(error) => error,
        }
    }

    fn speculative_body(record: &ModelRecord, draft: &ModelRecord) -> Value {
        json!({
            "model_id": record.id,
            "speculative": {
                "intent": "enabled",
                "draft_artifact_sha256": draft.sha256,
                "draft_ngl": 0,
                "draft_ctx": 512,
                "max_draft_tokens": 2,
                "acceptance_policy": "greedy",
                "fallback_allowed": false
            }
        })
    }

    fn draft_plan(draft: &ModelRecord) -> SpeculativePlan {
        SpeculativePlan {
            intent: SpeculativeIntent::Enabled,
            draft_artifact_id: Some(format!("sha256:{}", draft.sha256)),
            draft_artifact_sha256: Some(draft.sha256.clone()),
            draft_variant_id: None,
            draft_tokenizer_identity: draft.tokenizer.clone(),
            draft_ngl: 0,
            draft_ctx: 512,
            max_draft_tokens: 2,
            acceptance_policy: AcceptancePolicy::Greedy,
            fallback_allowed: false,
            spec_source: None,
            lossless_claimed: false,
            lossless_verified: None,
            deterministic_at_temp_zero: false,
        }
    }

    fn push_tensor(buffer: &mut Vec<u8>, name: &str, tensor_type: u32) {
        push_text(buffer, name);
        buffer.extend_from_slice(&3u32.to_le_bytes());
        for dimension in [4u64, 8, 8] {
            buffer.extend_from_slice(&dimension.to_le_bytes());
        }
        buffer.extend_from_slice(&tensor_type.to_le_bytes());
        buffer.extend_from_slice(&0u64.to_le_bytes());
    }

    /// A tiny MoE GGUF: 2 layers, 8 experts, 2 active, F16 expert tensors.
    fn temp_moe_gguf() -> PathBuf {
        let path = test_dir().join(format!(
            "newton-api-moe-{}-{}.gguf",
            std::process::id(),
            next_temp()
        ));
        let mut buffer = Vec::new();
        buffer.extend_from_slice(b"GGUF");
        buffer.extend_from_slice(&3u32.to_le_bytes());
        buffer.extend_from_slice(&6u64.to_le_bytes());
        buffer.extend_from_slice(&5u64.to_le_bytes());
        push_text_value(&mut buffer, "general.architecture", "llama");
        push_u32_value(&mut buffer, "llama.block_count", 2);
        push_u32_value(&mut buffer, "llama.expert_count", 8);
        push_u32_value(&mut buffer, "llama.expert_used_count", 2);
        push_u32_value(&mut buffer, "llama.context_length", 4096);
        for layer in 0..2 {
            for tensor in ["ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"] {
                push_tensor(&mut buffer, &format!("blk.{layer}.{tensor}"), 1);
            }
        }
        let mut file = std::fs::File::create(&path).unwrap();
        file.write_all(&buffer).unwrap();
        path
    }

    struct TestEnv {
        state: Arc<AppState>,
        backend: Arc<FlakyBackend>,
        record: ModelRecord,
        model_path: PathBuf,
        db_path: PathBuf,
    }

    impl TestEnv {
        fn new() -> Self {
            Self::with_model(temp_gguf())
        }

        fn with_model(model_path: PathBuf) -> Self {
            Self::with_model_and_probe(model_path, None)
        }

        fn with_probe(probe: HardwareProbe) -> Self {
            Self::with_model_and_probe(temp_gguf(), Some(probe))
        }

        fn with_model_and_probe(model_path: PathBuf, probe: Option<HardwareProbe>) -> Self {
            let db_path = test_dir().join(format!(
                "newton-api-swap-{}-{}.db",
                std::process::id(),
                next_temp()
            ));
            let store = ModelStore::open(&db_path).unwrap();
            let record = store.import_gguf(&model_path).unwrap();
            let backend = Arc::new(FlakyBackend::new());
            let mut backends = BackendRegistry::new();
            backends.register(backend.clone()).expect("the backend registers");
            let hardware = test_hardware();
            let mut state = AppState::new(hardware, backends, store, None);
            if let Some(probe) = probe {
                state = state.with_hardware_probe(probe);
            }
            Self {
                state: Arc::new(state),
                backend,
                record,
                model_path,
                db_path,
            }
        }

        async fn load(&self) -> LoadedModel {
            self.state
                .load_model(self.record.clone(), Profile::Balanced, None, false)
                .await
                .unwrap()
        }

        async fn load_fails(&self) -> ApiError {
            match self
                .state
                .load_model(self.record.clone(), Profile::Balanced, None, false)
                .await
            {
                Ok(_) => panic!("the forced load must fail"),
                Err(error) => error,
            }
        }

        fn cleanup(self) {
            drop(self.state);
            let _ = std::fs::remove_file(self.model_path);
            let _ = std::fs::remove_file(&self.db_path);
            let _ = std::fs::remove_file(format!("{}-wal", self.db_path.display()));
            let _ = std::fs::remove_file(format!("{}-shm", self.db_path.display()));
        }
    }

    #[tokio::test]
    async fn a_load_records_free_memory_at_admission_and_load() {
        let calls = Arc::new(AtomicU64::new(0));
        let counter = Arc::clone(&calls);
        let probe: HardwareProbe = Arc::new(move || {
            let step = counter.fetch_add(1, Ordering::SeqCst);
            let mut hardware = test_hardware();
            hardware.memory.available_bytes = if step == 0 { 6 * GIB } else { 5 * GIB };
            hardware.gpus[0].vram_free_bytes = Some(if step == 0 { 8 * GIB } else { 7 * GIB });
            Box::pin(async move { Ok(hardware) })
        });
        let env = TestEnv::with_probe(probe);
        let loaded = env.load().await;

        let outcomes = env.state.models.list_plan_outcomes(10).unwrap();
        let row = outcomes.first().expect("one load outcome");
        assert_eq!(row.status, "ok");
        assert_eq!(row.admission_free_ram_bytes, Some(6 * GIB));
        assert_eq!(row.admission_free_vram_bytes, Some(8 * GIB));
        assert_eq!(row.load_free_ram_bytes, Some(5 * GIB));
        assert_eq!(row.load_free_vram_bytes, Some(7 * GIB));
        assert_eq!(
            calls.load(Ordering::SeqCst),
            2,
            "one probe at admission and one after the load"
        );
        drop(loaded);
        env.cleanup();
    }

    /// FlakyBackend with its weights pinned to VRAM: the shape that makes
    /// the VRAM fit gate binding, the way the CUDA llama.cpp backend is.
    struct GpuOnlyBackend(Arc<FlakyBackend>);

    #[async_trait]
    impl InferenceBackend for GpuOnlyBackend {
        fn name(&self) -> &str {
            "gpu-only"
        }

        fn capabilities(&self) -> BackendCapabilities {
            BackendCapabilities {
                gpu_layer_offload: true,
                cpu_offload: false,
                ..self.0.capabilities()
            }
        }

        fn metrics(&self) -> BackendMetrics {
            self.0.metrics()
        }

        async fn detect_hardware(&self) -> newton_core::Result<HardwareInfo> {
            self.0.detect_hardware().await
        }

        async fn load_model(&self, config: ModelLoadConfig) -> newton_core::Result<ModelHandle> {
            self.0.load_model(config).await
        }

        async fn generate(
            &self,
            handle: &ModelHandle,
            request: GenerationRequest,
            cancel: CancellationToken,
        ) -> newton_core::Result<GenerationStream> {
            self.0.generate(handle, request, cancel).await
        }

        async fn unload_model(&self, handle: ModelHandle) -> newton_core::Result<()> {
            self.0.unload_model(handle).await
        }
    }

    fn gpu_env_with_probe(
        probe: HardwareProbe,
    ) -> (Arc<AppState>, ModelRecord, PathBuf, PathBuf) {
        let db_path = test_dir().join(format!(
            "newton-api-fit-{}-{}.db",
            std::process::id(),
            next_temp()
        ));
        let store = ModelStore::open(&db_path).unwrap();
        let model_path = temp_gguf();
        let record = store.import_gguf(&model_path).unwrap();
        let backend: Arc<dyn InferenceBackend> =
            Arc::new(GpuOnlyBackend(Arc::new(FlakyBackend::new())));
        let mut backends = BackendRegistry::new();
        backends.register(backend).expect("the backend registers");
        let state = AppState::new(test_hardware(), backends, store, None)
            .with_hardware_probe(probe);
        (Arc::new(state), record, model_path, db_path)
    }

    /// The same fixed-card environment as `gpu_env_with_probe`, plus a peer
    /// yielder with an injected transport, so a refusal can be read through
    /// the real load route.
    fn gpu_env_with_peer(
        probe: HardwareProbe,
        peers: Vec<crate::peer_yield::PeerSettings>,
        transport: Arc<dyn crate::peer_yield::PeerTransport>,
    ) -> (Arc<AppState>, ModelRecord, PathBuf, PathBuf) {
        let db_path = test_dir().join(format!(
            "newton-api-peer-{}-{}.db",
            std::process::id(),
            next_temp()
        ));
        let store = ModelStore::open(&db_path).unwrap();
        let model_path = temp_gguf();
        let record = store.import_gguf(&model_path).unwrap();
        let backend: Arc<dyn InferenceBackend> =
            Arc::new(GpuOnlyBackend(Arc::new(FlakyBackend::new())));
        let mut backends = BackendRegistry::new();
        backends.register(backend).expect("the backend registers");
        // The peer's state is the subject here; whether its port answers is
        // covered in peer_yield, and probing it would tie this fixture to a
        // socket that no one is listening on.
        let yielder = crate::peer_yield::PeerEngineYielder::new(peers, probe.clone())
            .with_transport(transport)
            .with_known_liveness(false);
        let state = AppState::new(test_hardware(), backends, store, None)
            .with_hardware_probe(probe)
            .with_peer_yielder(Arc::new(yielder));
        (Arc::new(state), record, model_path, db_path)
    }

    /// A card with 512 MiB free: every load in these tests is refused.
    fn full_card_probe() -> HardwareProbe {
        Arc::new(move || {
            let mut hardware = test_hardware();
            hardware.gpus[0].vram_free_bytes = Some(512 * 1024 * 1024);
            Box::pin(async move { Ok(hardware) })
        })
    }

    /// Posts the load route and returns the refusal body's `error` object, the
    /// shape a client reads.
    async fn load_refusal(state: Arc<AppState>, record: &ModelRecord) -> Value {
        let response = crate::app(state)
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/newton/load")
                    .header("content-type", "application/json")
                    .body(Body::from(json!({"model_id": record.id}).to_string()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::CONFLICT);
        let bytes = to_bytes(response.into_body(), 1024 * 1024).await.unwrap();
        let body: Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(body["error"]["code"], "insufficient_vram");
        body["error"].clone()
    }

    /// A known peer is the holder DSH needs: the row is always on the refusal,
    /// and the hints name the peer, the port and the flag. Nothing may be
    /// asked of a known peer, so the transport panics if it is touched.
    /// A run that loses the terminal race -- the resolver says another path
    /// already claimed the row, which is the path the "cancel_reason unknown"
    /// invariant takes -- must still leave the active set. An entry that
    /// outlives its run answers every later model switch with
    /// `model_switch_in_progress` until the process restarts.
    #[tokio::test]
    async fn a_run_that_lost_the_row_does_not_hold_the_switch_gate() {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/test-tmp");
        std::fs::create_dir_all(&dir).ok();
        let store = ModelStore::open(dir.join("newton-forget-generation.db")).unwrap();
        let state = AppState::new(test_hardware(), BackendRegistry::new(), store, None);
        let resolver = Arc::new(crate::terminal::TerminalResolver::new());
        // Already abandoned by engine off: claim refuses to remove the entry.
        state.register_generation(
            4321,
            CancellationToken::new(),
            resolver,
            Arc::new(std::sync::atomic::AtomicBool::new(true)),
        );
        assert_eq!(state.active_generation_count(), 1);
        assert!(!state.claim_generation_finish(4321), "the row belongs elsewhere");

        state.forget_generation(4321);
        assert_eq!(
            state.active_generation_count(),
            0,
            "the run is over, so the gate must be free"
        );
    }

    #[tokio::test]
    async fn a_memory_refusal_from_the_load_route_names_a_known_peer_as_a_holder() {
        use crate::peer_yield::{PeerError, PeerKind, PeerSettings, PeerTransport};

        struct NeverAsked;

        #[async_trait]
        impl PeerTransport for NeverAsked {
            async fn get_json(&self, url: &str) -> Result<String, PeerError> {
                panic!("a known peer must not be asked: {url}")
            }
            async fn post_json(
                &self,
                url: &str,
                _body: Value,
            ) -> Result<String, PeerError> {
                panic!("a known peer must not be asked: {url}")
            }
            async fn run_program(
                &self,
                program: &str,
                _args: &[String],
            ) -> Result<String, PeerError> {
                panic!("no program may run for a known peer: {program}")
            }
            async fn stop_process(&self, image: &str, _port: u16) -> Result<String, PeerError> {
                panic!("no process may be stopped for a known peer: {image}")
            }
            async fn port_listening(&self, _port: u16) -> Result<bool, PeerError> {
                Ok(true)
            }
        }

        let peer = PeerSettings::read_only(PeerKind::LlamaServer, "http://127.0.0.1:8620", 8620);
        let (state, record, model_path, db_path) =
            gpu_env_with_peer(full_card_probe(), vec![peer], Arc::new(NeverAsked));

        let error = load_refusal(state.clone(), &record).await;

        assert_eq!(
            error["peer_yield"]["version"], 1,
            "the row is attached on every refusal a peer check preceded: {error}"
        );
        assert_eq!(error["peer_yield"]["events"][0]["outcome"], "declined");
        let hints = &error["peer_yield_hints"];
        assert_eq!(hints["resource"], "vram");
        let holder = &hints["holders"][0];
        assert_eq!(holder["peer"], "llama_server");
        assert_eq!(holder["port"], 8620);
        assert_eq!(holder["method"], "process_stop_available_but_disabled");
        assert!(
            holder["flag"]
                .as_str()
                .unwrap_or_default()
                .contains("--yield-allow-process-stop"),
            "the hint names the flag that would let Newton ask: {holder}"
        );

        fit_cleanup(state, &model_path, &db_path);
    }

    /// A peer that answered and had nothing loaded is not a holder: the row
    /// stays, the hints do not appear, and the client knows a check ran.
    #[tokio::test]
    async fn a_memory_refusal_with_nothing_to_unload_keeps_the_row_and_no_hints() {
        use crate::peer_yield::{PeerError, PeerKind, PeerSettings, PeerTransport};

        struct NothingLoaded;

        #[async_trait]
        impl PeerTransport for NothingLoaded {
            async fn get_json(&self, _url: &str) -> Result<String, PeerError> {
                Ok("{\"models\":[]}".into())
            }
            async fn post_json(
                &self,
                _url: &str,
                _body: Value,
            ) -> Result<String, PeerError> {
                Ok("{}".into())
            }
            async fn run_program(
                &self,
                _program: &str,
                _args: &[String],
            ) -> Result<String, PeerError> {
                Ok(String::new())
            }
            async fn stop_process(&self, image: &str, _port: u16) -> Result<String, PeerError> {
                panic!("an unload peer is not stopped: {image}")
            }
            async fn port_listening(&self, _port: u16) -> Result<bool, PeerError> {
                Ok(true)
            }
        }

        let peer = PeerSettings::unload_only(PeerKind::Ollama, "http://127.0.0.1:11434", 11434);
        let (state, record, model_path, db_path) =
            gpu_env_with_peer(full_card_probe(), vec![peer], Arc::new(NothingLoaded));

        let error = load_refusal(state.clone(), &record).await;

        assert_eq!(error["peer_yield"]["version"], 1, "{error}");
        assert_eq!(
            error["peer_yield"]["events"][0]["outcome"],
            "nothing_to_unload"
        );
        assert!(
            error.get("peer_yield_hints").is_none(),
            "no holder means no hints: {error}"
        );
        assert!(error.get("peer_yield_hint_lines").is_none());

        fit_cleanup(state, &model_path, &db_path);
    }

    fn fit_cleanup(state: Arc<AppState>, model_path: &PathBuf, db_path: &PathBuf) {
        drop(state);
        let _ = std::fs::remove_file(model_path);
        let _ = std::fs::remove_file(db_path);
        let _ = std::fs::remove_file(format!("{}-wal", db_path.display()));
        let _ = std::fs::remove_file(format!("{}-shm", db_path.display()));
    }

    #[tokio::test]
    async fn a_plan_whose_weights_and_kv_exceed_free_vram_rejects_at_admission() {
        let started = std::time::Instant::now();
        let probe: HardwareProbe = Arc::new(move || {
            let mut hardware = test_hardware();
            hardware.gpus[0].vram_free_bytes = Some(512 * 1024 * 1024);
            Box::pin(async move { Ok(hardware) })
        });
        let (state, record, model_path, db_path) = gpu_env_with_probe(probe);
        let error = match state
            .load_model(record, Profile::Balanced, None, false)
            .await
        {
            Ok(loaded) => panic!("the load must be refused: {:?}", loaded.plan.signature()),
            Err(error) => error,
        };

        assert!(
            started.elapsed().as_secs() < 2,
            "the refusal must be immediate, not a load attempt"
        );
        assert_eq!(error.status, StatusCode::CONFLICT);
        assert_eq!(error.code, "insufficient_vram");
        assert_eq!(
            error.details.get("error_kind").and_then(|value| value.as_str()),
            Some("insufficient_vram")
        );
        assert!(error.details.contains_key("required_bytes"));
        assert!(error.details.contains_key("available_bytes"));
        assert!(error.details.contains_key("free_vram_at_admission"));
        assert!(error.details.contains_key("weights_bytes"));
        assert!(error.details.contains_key("kv_bytes"));
        assert!(error.details.contains_key("headroom_bytes"));
        assert!(error.details.contains_key("context_tokens"));

        let outcomes = state.models.list_plan_outcomes(10).unwrap();
        let row = outcomes.first().expect("one admission row");
        assert_eq!(row.status, "rejected");
        assert_eq!(row.stage, "admission");
        assert_eq!(row.error_kind.as_deref(), Some("insufficient_vram"));
        assert!(
            state.scheduler.reservations().is_empty(),
            "a rejected plan takes no reservation"
        );
        fit_cleanup(state, &model_path, &db_path);
    }

    #[tokio::test]
    async fn a_prompt_that_needs_more_context_than_memory_holds_rejects_with_context_exceeds_memory() {
        let probe: HardwareProbe = Arc::new(move || {
            let mut hardware = test_hardware();
            hardware.gpus[0].vram_free_bytes = Some(2 * GIB + 256 * 1024 * 1024);
            Box::pin(async move { Ok(hardware) })
        });
        let (state, record, model_path, db_path) = gpu_env_with_probe(probe);
        let error = match state
            .load_model_for_prompt(record, Profile::Balanced, None, false, 8_192)
            .await
        {
            Ok(loaded) => panic!("the load must be refused: {:?}", loaded.plan.signature()),
            Err(error) => error,
        };

        assert_eq!(error.status, StatusCode::BAD_REQUEST);
        assert_eq!(error.code, "context_exceeds_memory");
        let largest = error
            .details
            .get("largest_fitting_context")
            .and_then(|value| value.as_u64())
            .expect("the largest fitting context is named");
        assert!(largest >= 512, "a smaller context would fit: {largest}");
        assert!(largest < 8_192);
        let cut = error
            .details
            .get("tokens_to_cut")
            .and_then(|value| value.as_u64())
            .expect("the cut is named");
        assert_eq!(cut, 8_192 - largest);

        let outcomes = state.models.list_plan_outcomes(10).unwrap();
        let row = outcomes.first().expect("one admission row");
        assert_eq!(row.status, "rejected");
        assert_eq!(row.stage, "admission");
        assert_eq!(row.error_kind.as_deref(), Some("context_exceeds_memory"));
        assert!(state.scheduler.reservations().is_empty());
        fit_cleanup(state, &model_path, &db_path);
    }

    #[tokio::test]
    async fn a_load_holding_less_vram_than_claimed_records_wddm_spill() {
        let calls = Arc::new(AtomicU64::new(0));
        let counter = Arc::clone(&calls);
        let probe: HardwareProbe = Arc::new(move || {
            let step = counter.fetch_add(1, Ordering::SeqCst);
            let mut hardware = test_hardware();
            // Admission sees a free card; after the load the card holds far
            // less than the plan claimed: the WDDM shared-memory shape.
            hardware.gpus[0].vram_free_bytes = Some(if step == 0 { 8 * GIB } else { 5 * GIB });
            Box::pin(async move { Ok(hardware) })
        });
        let (state, record, model_path, db_path) = gpu_env_with_probe(probe);
        let loaded = match state
            .load_model(record, Profile::Balanced, None, false)
            .await
        {
            Ok(loaded) => loaded,
            Err(error) => panic!("the load must succeed: {error}"),
        };
        assert!(loaded.plan.claim.vram_bytes > 0, "the plan claims VRAM");

        let outcomes = state.models.list_plan_outcomes(10).unwrap();
        let row = outcomes.first().expect("one load row");
        assert!(
            row.warnings
                .iter()
                .any(|warning| warning.contains("wddm_spill_detected")),
            "the spill must be on the row: {:?}",
            row.warnings
        );
        drop(loaded);
        fit_cleanup(state, &model_path, &db_path);
    }

    #[tokio::test]
    async fn chat_load_requires_prompt_plus_max_tokens() {
        let probe: HardwareProbe = Arc::new(move || {
            let mut hardware = test_hardware();
            hardware.gpus[0].vram_free_bytes = Some(2 * GIB + 256 * 1024 * 1024);
            Box::pin(async move { Ok(hardware) })
        });
        let (state, record, model_path, db_path) = gpu_env_with_probe(probe);

        // The prompt alone fits: a 500-token floor plans at the minimum.
        let prompt_only = state
            .load_model_for_prompt(record.clone(), Profile::Balanced, None, false, 500)
            .await;
        assert!(
            prompt_only.is_ok(),
            "the prompt alone must admit: {:?}",
            prompt_only.err().map(|error| error.code)
        );
        // Unload: the next load must stand on its own arithmetic.
        state.unload().await.unwrap();

        // The prompt plus the reply budget does not: a 500-token prompt with
        // max_tokens 4_096 needs 4_596 tokens of context, and the card only
        // holds a fraction of that.
        let error = match state
            .load_model_for_prompt(record, Profile::Balanced, None, false, 500 + 4_096)
            .await
        {
            Ok(loaded) => panic!("the prompt-plus-reply load must be refused: {:?}", loaded.plan.signature()),
            Err(error) => error,
        };
        assert_eq!(error.code, "context_exceeds_memory");
        let largest = error
            .details
            .get("largest_fitting_context")
            .and_then(|value| value.as_u64())
            .expect("the largest fitting context is named");
        assert!(largest >= 500, "the prompt itself fits: {largest}");
        assert!(largest < 4_596, "the reply budget is the driver: {largest}");
        fit_cleanup(state, &model_path, &db_path);
    }

    #[tokio::test]
    async fn kv_grow_rejects_with_context_exceeds_memory() {
        let probe: HardwareProbe = Arc::new(move || {
            let mut hardware = test_hardware();
            hardware.gpus[0].vram_free_bytes = Some(2 * GIB + 256 * 1024 * 1024);
            Box::pin(async move { Ok(hardware) })
        });
        let (state, record, model_path, db_path) = gpu_env_with_probe(probe);

        // Turn one: the model loads at the smallest context the card holds.
        let first = state
            .load_model_for_prompt(record.clone(), Profile::Balanced, None, false, 512)
            .await
            .expect("turn one must load");
        let first_context = first.plan.context_tokens;
        drop(first);

        // Turn ten: the conversation grew past what the card can hold. The
        // grow is a load and the fit gate refuses it; the old model stays
        // loaded and serving, and nothing was reserved for the refusal.
        let error = match state
            .load_model_for_prompt(record, Profile::Performance, None, false, 512 + 4_096)
            .await
        {
            Ok(loaded) => panic!("the grow must be refused: {:?}", loaded.plan.signature()),
            Err(error) => error,
        };
        assert_eq!(error.code, "context_exceeds_memory");
        let outcomes = state.models.list_plan_outcomes(10).unwrap();
        let rejected = outcomes
            .iter()
            .find(|row| row.error_kind.as_deref() == Some("context_exceeds_memory"))
            .expect("the grow refusal writes its own row");
        assert_eq!(rejected.stage, "admission");
        assert!(
            state.scheduler.reservations().len() == 1,
            "the refusal takes no new reservation; the old model keeps its own"
        );
        let loaded = state.loaded.read().await;
        assert!(
            loaded.as_ref().is_some_and(|model| model.plan.context_tokens == first_context),
            "the old model stays on its context"
        );
        drop(loaded);
        fit_cleanup(state, &model_path, &db_path);
    }

    #[tokio::test]
    async fn a_host_kv_plan_does_not_lower_the_ceiling_below_its_own_context() {
        // A plan whose KV sits in host RAM holds 8,192 tokens while the
        // VRAM-only arithmetic sees almost nothing. The ceiling must never
        // come out below the context the loaded plan actually serves, or a
        // prompt the plan holds would be refused with a bogus limit.
        let plan = PlacementPlan {
            backend: "llama.cpp".into(),
            model_id: 7,
            variant_id: None,
            profile_id: None,
            gpu_layers: 4,
            total_layers: 44,
            context_tokens: 8_192,
            threads: 8,
            mmap: true,
            managed_memory: false,
            speculative_decoding: false,
            kv_cache_bytes: 1_456_128_512,
            kv_host_bytes: 0,
            kv_on_ssd_bytes: 0,
            claim: newton_core::ResourceClaim { vram_bytes: 268_435_456, ram_bytes: 0, expert_cache_bytes: 0 },
            draft_claim: None,
            streaming_claim: None,
            expert_routing: None,
            kv_offload: None,
            kv_cache_type: KvCacheType::F16,
            warnings: Vec::new(),
        };
        let mut hardware = test_hardware();
        hardware.gpus[0].vram_free_bytes = Some(512 * 1024 * 1024);
        let snapshot = HardwareSnapshot::from_hardware(&hardware);
        assert_eq!(max_context_fit_tokens(&plan, &snapshot), 8_192);
    }

    #[tokio::test]
    async fn claim_rejection_records_an_admission_outcome() {
        let env = TestEnv::new();
        let id = env
            .state
            .record_claim_rejection(
                &env.record,
                &ClaimRejection::DraftOutOfMemory,
                Some(&env.record.sha256),
                Some("draftsha"),
                &[TokenizerWarning::IdentityDrift],
            )
            .unwrap();
        let outcomes = env.state.models.list_plan_outcomes(10).unwrap();
        let row = outcomes.iter().find(|row| row.id == id).unwrap();
        assert_eq!(row.status, "rejected");
        assert_eq!(row.stage, "admission");
        assert_eq!(row.outcome, "rejected");
        assert_eq!(row.error_kind.as_deref(), Some("draft_out_of_memory"));
        assert_eq!(row.cancel_reason, None);
        assert_eq!(row.finish_reason, None);
        assert_eq!(row.warnings, vec!["tokenizer_identity_drift".to_string()]);
        assert_eq!(row.draft_artifact_sha256.as_deref(), Some("draftsha"));
        assert_eq!(row.expected_sha256.as_deref(), Some(env.record.sha256.as_str()));
        assert_eq!(
            row.target_artifact_sha256.as_deref(),
            Some(env.record.sha256.as_str())
        );
        assert!(env.state.scheduler.reservations().is_empty());
        assert!(env.state.loaded.read().await.is_none());
        env.cleanup();
    }

    #[tokio::test]
    async fn state_registry_divergence_rejects_load_and_unload_until_restart() {
        let env = TestEnv::new();
        env.load().await;

        // Force the divergence: state.loaded now holds a backend instance the
        // registry does not. The registry is the source of truth; the cache
        // is stale.
        let stale: Arc<dyn InferenceBackend> = Arc::new(FlakyBackend::new());
        {
            let mut loaded = env.state.loaded.write().await;
            let current = loaded.as_mut().expect("a model is loaded");
            current.backend = stale;
        }

        // The load is rejected with a typed reason, the old model stays, and
        // the row names the divergence.
        let error = env.load_fails().await;
        assert_eq!(error.status, axum::http::StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(error.code, "state_registry_divergence");
        assert!(env.state.loaded.read().await.is_some());
        let row = env
            .state
            .models
            .list_plan_outcomes(10)
            .unwrap()
            .into_iter()
            .next()
            .expect("the rejection must own a row");
        assert_eq!(row.status, "rejected");
        assert_eq!(row.stage, "admission");
        assert_eq!(
            row.error_kind.as_deref(),
            Some("state_registry_divergence")
        );

        // The unload is rejected for the same reason: taking the stale handle
        // down would leave the registry's instance serving with no
        // reservation.
        let error = env.state.unload().await.unwrap_err();
        assert_eq!(error.code, "state_registry_divergence");

        // Next start: a fresh state rebuilds the cache from the registry and
        // loads cleanly. The reconciliation is the restart.
        let record = env.record.clone();
        let model_path = env.model_path.clone();
        let db_path = env.db_path.clone();
        drop(env.state);
        let store = ModelStore::open(&db_path).unwrap();
        let mut backends = BackendRegistry::new();
        backends.register(Arc::new(FlakyBackend::new()) as Arc<dyn InferenceBackend>).expect("the backend registers");
        let fresh = AppState::new(test_hardware(), backends, store, None);
        fresh
            .load_model(record, Profile::Balanced, None, false)
            .await
            .expect("a fresh state must load cleanly");
        drop(fresh);
        let _ = std::fs::remove_file(&model_path);
        let _ = std::fs::remove_file(&db_path);
        let _ = std::fs::remove_file(format!("{}-wal", db_path.display()));
        let _ = std::fs::remove_file(format!("{}-shm", db_path.display()));
    }

    #[tokio::test]
    async fn kv_offload_auto_splits_host_bytes_and_off_reclaims_the_ram() {
        // The probe reads what the backend holds, so the test can watch the
        // host RAM budget move and come back.
        let slot: Arc<StdMutex<Option<Arc<AtomicU64>>>> = Arc::new(StdMutex::new(None));
        let probe_slot = slot.clone();
        let probe: HardwareProbe = Arc::new(move || {
            let held = probe_slot
                .lock()
                .unwrap()
                .as_ref()
                .map(|hold| hold.load(Ordering::SeqCst))
                .unwrap_or(0);
            let mut hardware = test_hardware();
            hardware.memory.available_bytes -= held;
            Box::pin(async move { Ok(hardware) })
        });
        let env = TestEnv::with_probe(probe);
        *slot.lock().unwrap() = Some(env.backend.host_kv_hold());
        env.backend.set_kv_offload_capability(true);
        let baseline = env
            .state
            .probe_free_memory()
            .await
            .expect("the probe reads the fake hardware");

        let loaded = env
            .state
            .load_model_with_placement(
                env.record.clone(),
                Profile::Balanced,
                None,
                false,
                None,
                PlacementRequest {
                    kv_offload: Some(KvOffload::Auto),
                    ..PlacementRequest::default()
                },
                None,
            )
            .await
            .unwrap();
        assert_eq!(loaded.plan.kv_offload, Some(KvOffload::Auto));
        assert_eq!(
            env.backend.held_host_kv_bytes(),
            HOST_KV_HOLD_BYTES,
            "the backend holds the host split the load requested"
        );
        let during = env.state.probe_free_memory().await.unwrap();
        assert_eq!(
            during.ram_bytes,
            baseline.ram_bytes - HOST_KV_HOLD_BYTES,
            "the host split must show up in the RAM budget while loaded"
        );

        // Engine off releases the pinned host KV and the RAM budget returns
        // to the pre-load baseline. The fake reclaims exactly; on real
        // hardware the tolerance is the one stated in RFC 0013 section 5.
        env.state.engine_off().await.unwrap();
        let after = env.state.probe_free_memory().await.unwrap();
        assert_eq!(
            after.ram_bytes,
            baseline.ram_bytes,
            "engine off must reclaim the host KV bytes"
        );
        assert!(env.state.loaded.read().await.is_none());
        env.cleanup();
    }

    #[tokio::test]
    async fn engine_off_rejects_load_and_on_allows_reload() {
        let env = TestEnv::new();
        let first = env.load().await;
        assert_eq!(first.record.id, env.record.id);
        assert_eq!(env.state.engine_state().await, EngineState::On);
        let status = env.state.engine_status().await;
        assert_eq!(status["state"], "on");
        assert_eq!(status["loaded_model"]["id"], env.record.id);
        assert!(status["loaded_variant_id"].is_null());

        env.state.engine_off().await.unwrap();
        env.state.engine_off().await.unwrap();
        assert_eq!(env.state.engine_state().await, EngineState::Off);
        assert!(env.state.loaded.read().await.is_none());
        assert!(env.state.scheduler.reservations().is_empty());
        let status = env.state.engine_status().await;
        assert_eq!(status["state"], "off");
        assert!(status["loaded_model"].is_null());
        assert!(status["loaded_variant_id"].is_null());
        assert_eq!(status["active_runs"], 0);
        assert_eq!(status["reservations"], 0);

        let error = match env
            .state
            .load_model(env.record.clone(), Profile::Balanced, None, false)
            .await
        {
            Ok(_) => panic!("a load while off must fail"),
            Err(error) => error,
        };
        assert_eq!(error.code, "engine_off");
        assert_eq!(error.status, axum::http::StatusCode::CONFLICT);
        let outcomes = env.state.models.list_plan_outcomes(10).unwrap();
        let rejected = outcomes
            .iter()
            .find(|outcome| outcome.error_kind.as_deref() == Some("engine_off"))
            .expect("the rejected load must be recorded");
        assert_eq!(rejected.stage, "admission");
        assert_eq!(rejected.status, "rejected");
        assert_eq!(rejected.outcome, "rejected");
        assert_eq!(rejected.cancel_reason, None);
        assert_eq!(rejected.finish_reason, None);
        assert_eq!(rejected.artifact_id, None);
        assert_eq!(rejected.expected_sha256, None);
        assert!(env.state.scheduler.reservations().is_empty());

        env.state.engine_on().await.unwrap();
        env.state.engine_on().await.unwrap();
        assert_eq!(env.state.engine_state().await, EngineState::On);
        let reloaded = env.load().await;
        assert_eq!(reloaded.record.id, env.record.id);
        assert!(env.state.loaded.read().await.is_some());

        env.cleanup();
    }

    fn register_stuck_run(env: &TestEnv) -> (i64, CancellationToken, Arc<AtomicBool>) {
        register_stuck_run_for(&env.state, &env.record)
    }

    fn register_stuck_run_for(
        state: &AppState,
        record: &ModelRecord,
    ) -> (i64, CancellationToken, Arc<AtomicBool>) {
        let outcome_id = state
            .models
            .start_plan_outcome(&PlanOutcomeStart {
                plan_signature: "stuck:model1".into(),
                model_id: Some(record.id),
                variant_id: None,
                stage: OutcomeStage::Inference,
                artifact_id: Some(format!("sha256:{}", record.sha256)),
                expected_sha256: Some(record.sha256.clone()),
                moe_plan_id: None,
                moe_cap_reason: None,
                started_at: 100,
            })
            .unwrap();
        let token = CancellationToken::new();
        let abandoned = Arc::new(AtomicBool::new(false));
        state.register_generation(
            outcome_id,
            token.clone(),
            Arc::new(crate::terminal::TerminalResolver::new()),
            abandoned.clone(),
        );
        (outcome_id, token, abandoned)
    }

    #[tokio::test]
    async fn engine_off_force_stops_a_stuck_run() {
        let env = TestEnv::new();
        env.load().await;
        env.backend.alive.store(true, Ordering::SeqCst);
        env.state
            .set_engine_off_timeout(Duration::from_millis(50));
        let (outcome_id, token, abandoned) = register_stuck_run(&env);

        let report = env.state.engine_off().await.unwrap();
        assert_eq!(report["state"], "off");
        assert_eq!(report["changed"], true);
        assert_eq!(report["timed_out"], true);
        assert_eq!(report["remaining_runs"], 0);
        assert_eq!(report["engine_uptime_secs"], 0);
        assert!(token.is_cancelled(), "off must cancel the stuck run");
        assert!(
            abandoned.load(Ordering::SeqCst),
            "the run guard must not write after off"
        );
        assert!(!env.backend.process_alive(), "the backend must be gone");
        assert!(env.state.loaded.read().await.is_none());
        assert!(env.state.scheduler.reservations().is_empty());
        assert_eq!(env.state.active_generation_count(), 0);

        let outcomes = env.state.models.list_plan_outcomes(10).unwrap();
        let row = outcomes
            .iter()
            .find(|row| row.id == outcome_id)
            .expect("the stuck run must still have a row");
        let expected = {
            let resolver = crate::terminal::TerminalResolver::new();
            resolver
                .resolve(crate::terminal::TerminalSignal::EngineOffTimeout)
                .row
        };
        assert_eq!(row.status, expected.status.as_str());
        assert_eq!(row.outcome, expected.outcome);
        assert_eq!(
            row.error_kind.as_deref(),
            expected.error_kind.map(PlanErrorKind::as_str)
        );
        assert_eq!(row.stage, expected.stage.as_str());
        assert_eq!(row.cancel_reason.as_deref(), expected.cancel_reason);
        assert_eq!(row.finish_reason.as_deref(), Some(expected.finish_reason));
        assert_eq!(expected.finish_reason, "error");
        assert_eq!(row.cancel_reason, None);

        env.cleanup();
    }

    #[tokio::test]
    async fn engine_off_keeps_reservations_when_the_backend_survives() {
        let env = TestEnv::new();
        env.load().await;
        env.backend.alive.store(true, Ordering::SeqCst);
        env.backend.force_stop_fails.store(true, Ordering::SeqCst);
        env.state
            .set_engine_off_timeout(Duration::from_millis(50));
        let (outcome_id, _token, abandoned) = register_stuck_run(&env);

        let error = env.state.engine_off().await.unwrap_err();
        assert_eq!(error.status, axum::http::StatusCode::INTERNAL_SERVER_ERROR);
        assert_eq!(error.code, "engine_off_failed");
        assert_eq!(error.details["backend_alive"], true);
        assert_eq!(error.details["remaining_runs"], 1);
        assert_eq!(env.state.engine_state().await, EngineState::Error);
        assert!(
            env.state.loaded.read().await.is_some(),
            "a live backend keeps its model"
        );
        assert_eq!(
            env.state.scheduler.reservations().len(),
            1,
            "a live backend keeps its reservation"
        );
        assert_eq!(env.state.active_generation_count(), 1);
        assert!(
            !abandoned.load(Ordering::SeqCst),
            "a live run must not be marked failed"
        );
        let outcomes = env.state.models.list_plan_outcomes(10).unwrap();
        let row = outcomes.iter().find(|row| row.id == outcome_id).unwrap();
        assert_eq!(row.status, "running");

        let on_error = env.state.engine_on().await.unwrap_err();
        assert_eq!(on_error.code, "engine_error");

        env.backend
            .force_stop_fails
            .store(false, Ordering::SeqCst);
        let report = env.state.engine_off().await.unwrap();
        assert_eq!(report["state"], "off");
        assert_eq!(report["timed_out"], true);
        assert!(env.state.scheduler.reservations().is_empty());
        let outcomes = env.state.models.list_plan_outcomes(10).unwrap();
        let row = outcomes.iter().find(|row| row.id == outcome_id).unwrap();
        assert_eq!(row.status, "failed");
        assert_eq!(row.error_kind.as_deref(), Some("interrupted_by_engine_off"));

        env.cleanup();
    }

    fn slow_env() -> (Arc<AppState>, Arc<SlowBackend>, ModelRecord, PathBuf, PathBuf) {
        let model_path = temp_gguf();
        let db_path = test_dir().join(format!(
            "newton-api-slow-{}-{}.db",
            std::process::id(),
            next_temp()
        ));
        let store = ModelStore::open(&db_path).unwrap();
        let record = store.import_gguf(&model_path).unwrap();
        let backend = Arc::new(SlowBackend::new());
        let mut backends = BackendRegistry::new();
        backends.register(backend.clone()).expect("the backend registers");
        let state = Arc::new(AppState::new(cpu_hardware(), backends, store, None));
        (state, backend, record, model_path, db_path)
    }

    async fn wait_for_starting(state: &AppState, backend: &SlowBackend) {
        for _ in 0..300 {
            if backend.started.load(Ordering::SeqCst)
                && state.engine_state().await == EngineState::Starting
            {
                return;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        panic!("the slow load did not reach the starting state");
    }

    #[tokio::test]
    async fn engine_off_during_starting_cancels_the_load() {
        let (state, backend, record, model_path, db_path) = slow_env();
        let load_state = state.clone();
        let load = tokio::spawn(async move {
            load_state
                .load_model(record, Profile::Balanced, None, false)
                .await
        });
        wait_for_starting(&state, &backend).await;

        let report = state.engine_off().await.unwrap();
        assert_eq!(report["state"], "off");
        assert_eq!(report["changed"], true);
        assert_eq!(report["timed_out"], false);
        assert_eq!(report["remaining_runs"], 0);

        let result = load.await.unwrap();
        assert!(result.is_err(), "the cancelled load must not succeed");
        assert_eq!(state.engine_state().await, EngineState::Off);
        assert!(state.loaded.read().await.is_none());
        assert!(state.scheduler.reservations().is_empty());
        let outcomes = state.models.list_plan_outcomes(10).unwrap();
        assert_eq!(outcomes.len(), 1);
        assert_eq!(outcomes[0].status, "failed");
        assert_eq!(outcomes[0].error_kind.as_deref(), Some("engine_stopped"));

        drop(state);
        let _ = std::fs::remove_file(model_path);
        let _ = std::fs::remove_file(&db_path);
        let _ = std::fs::remove_file(format!("{}-wal", db_path.display()));
        let _ = std::fs::remove_file(format!("{}-shm", db_path.display()));
    }

    #[tokio::test]
    async fn engine_on_while_starting_is_a_conflict() {
        let (state, backend, record, model_path, db_path) = slow_env();
        let load_state = state.clone();
        let load = tokio::spawn(async move {
            load_state
                .load_model(record, Profile::Balanced, None, false)
                .await
        });
        wait_for_starting(&state, &backend).await;

        let error = state.engine_on().await.unwrap_err();
        assert_eq!(error.status, axum::http::StatusCode::CONFLICT);
        assert_eq!(error.code, "engine_starting");

        state.engine_off().await.unwrap();
        let _ = load.await.unwrap();
        assert_eq!(state.engine_state().await, EngineState::Off);

        drop(state);
        let _ = std::fs::remove_file(model_path);
        let _ = std::fs::remove_file(&db_path);
        let _ = std::fs::remove_file(format!("{}-wal", db_path.display()));
        let _ = std::fs::remove_file(format!("{}-shm", db_path.display()));
    }

    fn helper_binary() -> PathBuf {
        PathBuf::from(env!("OUT_DIR")).join(format!(
            "newton-stubborn-backend{}",
            std::env::consts::EXE_SUFFIX
        ))
    }

    fn free_port() -> u16 {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        listener.local_addr().unwrap().port()
    }

    fn pid_alive(pid: u32) -> bool {
        #[cfg(windows)]
        {
            let output = std::process::Command::new("tasklist")
                .args(["/FI", &format!("PID eq {pid}"), "/NH"])
                .output();
            match output {
                Ok(output) => String::from_utf8_lossy(&output.stdout).contains(&pid.to_string()),
                Err(_) => false,
            }
        }
        #[cfg(unix)]
        {
            std::process::Command::new("kill")
                .args(["-0", &pid.to_string()])
                .status()
                .map(|status| status.success())
                .unwrap_or(false)
        }
    }

    fn port_open(port: u16) -> bool {
        std::net::TcpStream::connect_timeout(
            &std::net::SocketAddr::from(([127, 0, 0, 1], port)),
            Duration::from_millis(200),
        )
        .is_ok()
    }

    fn read_ready(path: &std::path::Path) -> Option<(u32, u32, u16, u16)> {
        let text = std::fs::read_to_string(path).ok()?;
        if text.split_whitespace().next() != Some("READY") {
            return None;
        }
        let mut parent = None;
        let mut child = None;
        let mut parent_port = None;
        let mut child_port = None;
        for part in text.split_whitespace() {
            if let Some(value) = part.strip_prefix("parent_pid=") {
                parent = value.parse().ok();
            }
            if let Some(value) = part.strip_prefix("child_pid=") {
                child = value.parse().ok();
            }
            if let Some(value) = part.strip_prefix("parent_port=") {
                parent_port = value.parse().ok();
            }
            if let Some(value) = part.strip_prefix("child_port=") {
                child_port = value.parse().ok();
            }
        }
        Some((parent?, child?, parent_port?, child_port?))
    }

    /// Kill both trees even when the test panics. The parent and the child
    /// lead separate trees on Windows, so both need an explicit tree kill.
    struct ProcessTreeGuard {
        pids: [u32; 2],
        files: Vec<std::path::PathBuf>,
    }

    impl Drop for ProcessTreeGuard {
        fn drop(&mut self) {
            for pid in self.pids {
                #[cfg(windows)]
                {
                    let _ = std::process::Command::new("taskkill")
                        .args(["/PID", &pid.to_string(), "/T", "/F"])
                        .stdout(std::process::Stdio::null())
                        .stderr(std::process::Stdio::null())
                        .status();
                }
                #[cfg(unix)]
                {
                    let _ = std::process::Command::new("kill")
                        .args(["-KILL", &format!("-{pid}")])
                        .status();
                }
            }
            for file in &self.files {
                let _ = std::fs::remove_file(file);
            }
        }
    }

    #[derive(Clone)]
    struct HelperProc {
        parent: u32,
        child: u32,
        parent_port: u16,
        child_port: u16,
    }

    /// A backend with one stubborn helper tree for the target and one for the
    /// draft. Both trees ignore SIGTERM. `force_stop` must kill both.
    struct StubbornDraftBackend {
        program: PathBuf,
        target_proc: StdMutex<Option<std::process::Child>>,
        draft_proc: StdMutex<Option<std::process::Child>>,
        target_ready: StdMutex<Option<HelperProc>>,
        draft_ready: StdMutex<Option<HelperProc>>,
        target_gate: StdMutex<bool>,
        target_release: tokio::sync::Notify,
        target_started: AtomicBool,
        target_cancelled: AtomicBool,
    }

    impl StubbornDraftBackend {
        fn new(program: PathBuf) -> Self {
            Self {
                program,
                target_proc: StdMutex::new(None),
                draft_proc: StdMutex::new(None),
                target_ready: StdMutex::new(None),
                draft_ready: StdMutex::new(None),
                target_gate: StdMutex::new(false),
                target_release: tokio::sync::Notify::new(),
                target_started: AtomicBool::new(false),
                target_cancelled: AtomicBool::new(false),
            }
        }

        /// Hold the target load after the draft helper is ready. The startup
        /// token releases it, so off can stop a draft-first load.
        fn hold_target(&self) {
            *self.target_gate.lock().unwrap() = true;
        }

        fn target_started(&self) -> bool {
            self.target_started.load(Ordering::SeqCst)
        }

        fn target_cancelled(&self) -> bool {
            self.target_cancelled.load(Ordering::SeqCst)
        }

        async fn spawn_helper(&self, draft: bool) -> newton_core::Result<ModelHandle> {
            let port = free_port();
            let mut child = std::process::Command::new(&self.program)
                .arg("--port")
                .arg(port.to_string())
                .spawn()
                .map_err(|error| BackendError::new("spawn_failed", error.to_string()))?;
            let dir = self.program.parent().expect("the helper directory");
            let ready_path = dir.join(format!("newton-stubborn-{port}.ready"));
            let child_ready_path =
                dir.join(format!("newton-stubborn-child-{port}.ready"));
            let deadline = std::time::Instant::now() + Duration::from_secs(5);
            let ready = loop {
                if let Some((parent, child_pid, parent_port, child_port)) = read_ready(&ready_path)
                {
                    break Some(HelperProc {
                        parent,
                        child: child_pid,
                        parent_port,
                        child_port,
                    });
                }
                if std::time::Instant::now() >= deadline {
                    break None;
                }
                tokio::time::sleep(Duration::from_millis(10)).await;
            };
            let Some(info) = ready else {
                let _ = child.kill();
                let _ = child.wait();
                let _ = std::fs::remove_file(&ready_path);
                let _ = std::fs::remove_file(&child_ready_path);
                return Err(BackendError::new(
                    "spawn_failed",
                    "the stubborn helper did not write READY",
                ));
            };
            if draft {
                *self.draft_proc.lock().unwrap() = Some(child);
                *self.draft_ready.lock().unwrap() = Some(info);
            } else {
                *self.target_proc.lock().unwrap() = Some(child);
                *self.target_ready.lock().unwrap() = Some(info);
            }
            Ok(ModelHandle {
                id: if draft {
                    "stubborn-draft".to_string()
                } else {
                    "stubborn-target".to_string()
                },
            })
        }

        fn procs(&self) -> (Option<HelperProc>, Option<HelperProc>) {
            (
                self.target_ready.lock().unwrap().clone(),
                self.draft_ready.lock().unwrap().clone(),
            )
        }
    }

    fn kill_process_tree(pid: u32) {
        #[cfg(windows)]
        {
            let _ = std::process::Command::new("taskkill")
                .args(["/PID", &pid.to_string(), "/T", "/F"])
                .stdout(std::process::Stdio::null())
                .stderr(std::process::Stdio::null())
                .status();
        }
        #[cfg(unix)]
        {
            let _ = std::process::Command::new("kill")
                .args(["-KILL", &format!("-{pid}")])
                .status();
        }
    }

    #[async_trait]
    impl InferenceBackend for StubbornDraftBackend {
        fn name(&self) -> &str {
            "stubborn-draft"
        }

        fn capabilities(&self) -> BackendCapabilities {
            BackendCapabilities {
                formats: vec![ModelFormat::Gguf],
                accelerators: vec![Accelerator::Cpu],
                gpu_layer_offload: false,
                cpu_offload: true,
                kv_cache_control: true,
                kv_cache_placement: vec![MemoryPlacement::Ram],
                streaming_cancellation: true,
                mmap: true,
                speculative_decoding: true,
                draft_model_separate_process: true,
                max_context_length: Some(131_072),
                ..Default::default()
            }
        }

        fn metrics(&self) -> BackendMetrics {
            BackendMetrics::default()
        }

        async fn detect_hardware(&self) -> newton_core::Result<HardwareInfo> {
            Ok(HardwareInfo::default())
        }

        async fn load_model(&self, config: ModelLoadConfig) -> newton_core::Result<ModelHandle> {
            self.target_started.store(true, Ordering::SeqCst);
            if *self.target_gate.lock().unwrap() {
                let cancelled = match config.cancel.as_ref() {
                    Some(cancel) => tokio::select! {
                        _ = self.target_release.notified() => false,
                        _ = cancel.cancelled() => true,
                    },
                    None => {
                        self.target_release.notified().await;
                        false
                    }
                };
                if cancelled {
                    self.target_cancelled.store(true, Ordering::SeqCst);
                    return Err(BackendError::new(
                        "cancelled",
                        "the target load was cancelled",
                    ));
                }
            }
            self.spawn_helper(false).await
        }

        async fn load_draft_model(
            &self,
            _config: ModelLoadConfig,
        ) -> newton_core::Result<ModelHandle> {
            self.spawn_helper(true).await
        }

        async fn generate(
            &self,
            _handle: &ModelHandle,
            _request: GenerationRequest,
            cancel: CancellationToken,
        ) -> newton_core::Result<GenerationStream> {
            let (sender, receiver) = tokio::sync::mpsc::channel(2);
            let request_id = "stubborn-gen".to_string();
            let id = request_id.clone();
            tokio::spawn(async move {
                let _ = sender
                    .send(GenerationEvent::Started {
                        request_id: id.clone(),
                    })
                    .await;
                let _ = sender
                    .send(GenerationEvent::Finished {
                        request_id: id,
                        finish_reason: FinishReason::Stop,
                        prompt_tokens: None,
                        completion_tokens: 0,
                        prompt_tokens_cached: None,
                            draft_counters: None
                    })
                    .await;
            });
            Ok(GenerationStream::new(request_id, receiver, cancel))
        }

        async fn unload_model(&self, handle: ModelHandle) -> newton_core::Result<()> {
            let draft = handle.id == "stubborn-draft";
            let info = if draft {
                self.draft_ready.lock().unwrap().take()
            } else {
                self.target_ready.lock().unwrap().take()
            };
            if let Some(info) = info {
                kill_process_tree(info.parent);
                kill_process_tree(info.child);
                let deadline = std::time::Instant::now() + Duration::from_secs(5);
                while pid_alive(info.parent) || pid_alive(info.child) {
                    if std::time::Instant::now() >= deadline {
                        return Err(BackendError::new(
                            "backend_alive",
                            "a helper tree survived unload",
                        ));
                    }
                    tokio::time::sleep(Duration::from_millis(50)).await;
                }
            }
            let slot = if draft {
                &self.draft_proc
            } else {
                &self.target_proc
            };
            if let Some(mut child) = slot.lock().unwrap().take() {
                let _ = child.wait();
            }
            Ok(())
        }

        async fn force_stop(&self) -> newton_core::Result<()> {
            let target = self.target_ready.lock().unwrap().clone();
            let draft = self.draft_ready.lock().unwrap().clone();
            for info in [draft.clone(), target.clone()].into_iter().flatten() {
                kill_process_tree(info.parent);
                kill_process_tree(info.child);
            }
            let deadline = std::time::Instant::now() + Duration::from_secs(5);
            for info in [draft, target].into_iter().flatten() {
                while pid_alive(info.parent) || pid_alive(info.child) {
                    if std::time::Instant::now() >= deadline {
                        return Err(BackendError::new(
                            "backend_alive",
                            "a stubborn helper tree survived the forced stop",
                        ));
                    }
                    tokio::time::sleep(Duration::from_millis(50)).await;
                }
            }
            for slot in [&self.draft_proc, &self.target_proc] {
                if let Some(mut child) = slot.lock().unwrap().take() {
                    let _ = child.kill();
                    let _ = child.wait();
                }
            }
            self.draft_ready.lock().unwrap().take();
            self.target_ready.lock().unwrap().take();
            Ok(())
        }

        fn process_alive(&self) -> bool {
            let target = self.target_ready.lock().unwrap().clone();
            let draft = self.draft_ready.lock().unwrap().clone();
            target
                .is_some_and(|info| pid_alive(info.parent) || pid_alive(info.child))
                || draft.is_some_and(|info| pid_alive(info.parent) || pid_alive(info.child))
        }
    }

    /// An HTTP test: the router must accept discovery while the engine is in
    /// `error`. Discovery is metadata only and touches no VRAM.
    #[tokio::test]
    async fn discovery_succeeds_while_the_engine_is_in_error() {
        use axum::body::Body;
        use axum::http::{Request, StatusCode};
        use tower::ServiceExt as _;

        let db_path = test_dir().join(format!(
            "newton-api-discover-error-{}-{}.db",
            std::process::id(),
            next_temp()
        ));
        let store = ModelStore::open(&db_path).unwrap();
        let fake = newton_model_catalog::FakeHub::with_sizes(&[2 * 1024 * 1024 * 1024]);
        let state = Arc::new(
            AppState::new(cpu_hardware(), BackendRegistry::new(), store, None)
                .with_catalog_hub(Arc::new(fake)),
        );
        *state.engine.write().await = EngineState::Error;

        let app = crate::routes::router().with_state(Arc::clone(&state));
        let response = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/newton/catalog/discover")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();

        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(state.engine_state().await, EngineState::Error);
        assert_eq!(state.catalog.lock().unwrap().list().len(), 1);
        let _ = std::fs::remove_file(&db_path);
    }

    #[tokio::test]
    async fn discovery_runs_one_at_a_time() {
        let db_path = test_dir().join(format!(
            "newton-api-discover-{}-{}.db",
            std::process::id(),
            next_temp()
        ));
        let store = ModelStore::open(&db_path).unwrap();
        let state = AppState::new(cpu_hardware(), BackendRegistry::new(), store, None);

        let first = state.begin_discovery().expect("the first run starts");
        let busy = state.begin_discovery().unwrap_err();
        assert_eq!(busy.status, axum::http::StatusCode::CONFLICT);
        assert_eq!(busy.code, "discover_in_progress");
        assert!(busy.message.contains("already running"));

        drop(first);
        assert!(
            state.begin_discovery().is_ok(),
            "the slot must reopen when the run ends"
        );
        let _ = std::fs::remove_file(&db_path);
    }

    #[tokio::test]
    async fn engine_off_force_kills_a_real_process_tree() {
        let helper = helper_binary();
        assert!(
            helper.exists(),
            "the stubborn backend helper must be built: {}",
            helper.display()
        );
        let port = free_port();
        let backend = Arc::new(LlamaCppBackend::new(LlamaCppConfig {
            program: helper.clone(),
            port,
            gpu: LlamaGpu::None,
            device: None,
            no_mmap: false,
            mlock: false,
            no_thinking: false,
            pid_ledger: None,
            speculative_dflash2: false,
            min_dflash2_build: None,
        }));
        let mut backends = BackendRegistry::new();
        backends.register(backend).expect("the backend registers");

        let fixture = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../newton-models/tests/fixtures/tinymoe2m.F16.gguf");
        let db_path = test_dir().join(format!(
            "newton-api-tree-{}-{}.db",
            std::process::id(),
            next_temp()
        ));
        let store = ModelStore::open(&db_path).unwrap();
        let record = store.import_gguf(&fixture).unwrap();
        let state = AppState::new(cpu_hardware(), backends, store, None);
        let loaded = state
            .load_model(record.clone(), Profile::Balanced, None, false)
            .await
            .unwrap();
        assert_eq!(loaded.backend_name, "llama.cpp");

        let ready_path = helper
            .parent()
            .expect("the helper has a directory")
            .join(format!("newton-stubborn-{port}.ready"));
        let child_ready_path = helper
            .parent()
            .expect("the helper has a directory")
            .join(format!("newton-stubborn-child-{port}.ready"));
        let deadline = std::time::Instant::now() + Duration::from_secs(5);
        let (parent, child, parent_port, child_port) = loop {
            if let Some(pids) = read_ready(&ready_path) {
                break pids;
            }
            assert!(
                std::time::Instant::now() < deadline,
                "the helper must write its READY line: {}",
                ready_path.display()
            );
            tokio::time::sleep(Duration::from_millis(25)).await;
        };
        let _guard = ProcessTreeGuard {
            pids: [parent, child],
            files: vec![ready_path.clone(), child_ready_path],
        };
        assert!(pid_alive(parent), "the backend parent must be alive");
        assert!(pid_alive(child), "the backend child must be alive");

        let outcome_id = state
            .models
            .start_plan_outcome(&PlanOutcomeStart {
                plan_signature: "stuck:model1".into(),
                model_id: Some(record.id),
                variant_id: None,
                stage: OutcomeStage::Inference,
                artifact_id: Some(format!("sha256:{}", record.sha256)),
                expected_sha256: Some(record.sha256.clone()),
                moe_plan_id: None,
                moe_cap_reason: None,
                started_at: 100,
            })
            .unwrap();
        let token = CancellationToken::new();
        let abandoned = Arc::new(AtomicBool::new(false));
        state.register_generation(
            outcome_id,
            token.clone(),
            Arc::new(crate::terminal::TerminalResolver::new()),
            abandoned,
        );
        state.set_engine_off_timeout(Duration::from_millis(100));

        let report = state.engine_off().await.unwrap();
        assert_eq!(report["state"], "off");
        assert_eq!(report["timed_out"], true);
        assert_eq!(report["remaining_runs"], 0);
        assert!(state.scheduler.reservations().is_empty());
        assert!(state.loaded.read().await.is_none());
        assert!(token.is_cancelled());

        let outcomes = state.models.list_plan_outcomes(10).unwrap();
        let row = outcomes
            .iter()
            .find(|row| row.id == outcome_id)
            .expect("the stuck run must still have a row");
        assert_eq!(row.status, "failed");
        assert_eq!(row.error_kind.as_deref(), Some("interrupted_by_engine_off"));

        let deadline = std::time::Instant::now() + Duration::from_secs(5);
        while (pid_alive(parent) || pid_alive(child)) && std::time::Instant::now() < deadline {
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
        assert!(!pid_alive(parent), "the backend parent must be gone");
        assert!(!pid_alive(child), "the backend child must be gone");
        assert!(!port_open(parent_port), "the backend port must be closed");
        assert!(!port_open(child_port), "the child port must be closed");

        drop(state);
        let _ = std::fs::remove_file(&db_path);
        let _ = std::fs::remove_file(format!("{}-wal", db_path.display()));
        let _ = std::fs::remove_file(format!("{}-shm", db_path.display()));
    }

    #[tokio::test]
    async fn engine_off_with_dflash2_inprocess_stops_the_single_tree() {
        // In-process DFlash2: the drafter rides the target's own command
        // line (--model-draft with --spec-type draft-dflash2), so there is
        // one process tree and the target's force_stop covers the draft.
        // The load carries the draft plan, the ready file proves the flags
        // were actually sent, and engine off ends the tree.
        let helper = helper_binary();
        assert!(
            helper.exists(),
            "the stubborn backend helper must be built: {}",
            helper.display()
        );
        let port = free_port();
        let backend = Arc::new(LlamaCppBackend::new(LlamaCppConfig {
            program: helper.clone(),
            port,
            gpu: LlamaGpu::None,
            device: None,
            no_mmap: false,
            mlock: false,
            no_thinking: false,
            pid_ledger: None,
            speculative_dflash2: true,
            min_dflash2_build: None,
        }));
        let mut backends = BackendRegistry::new();
        backends.register(backend).expect("the backend registers");

        let db_path = test_dir().join(format!(
            "newton-api-dflash2-{}-{}.db",
            std::process::id(),
            next_temp()
        ));
        let store = ModelStore::open(&db_path).unwrap();
        // The target and the drafter share a tokenizer family: the draft
        // compatibility check refuses a vocab mismatch, as it should.
        let target_path = temp_tokenizer_gguf("dflash2-target", &["a", "b", "c"]);
        let record = store.import_gguf(&target_path).unwrap();
        // The drafter is the registry-resolved artifact, referenced by id
        // and verified against its SHA-256 at admission. The draft window is
        // left unset so the wiring's default (4) is what reaches the flags.
        let draft_path = temp_tokenizer_gguf("dflash2-draft", &["a", "b", "c"]);
        let draft = store.import_gguf(&draft_path).unwrap();
        let state = AppState::new(test_hardware(), backends, store, None);
        let draft_plan = SpeculativePlan {
            intent: SpeculativeIntent::Enabled,
            draft_artifact_id: Some(format!("sha256:{}", draft.sha256)),
            draft_artifact_sha256: Some(draft.sha256.clone()),
            draft_variant_id: None,
            draft_tokenizer_identity: draft.tokenizer.clone(),
            draft_ngl: 0,
            draft_ctx: 512,
            max_draft_tokens: 0,
            acceptance_policy: AcceptancePolicy::Greedy,
            fallback_allowed: false,
            spec_source: None,
            lossless_claimed: false,
            lossless_verified: None,
            deterministic_at_temp_zero: false,
        };
        let loaded = state
            .load_model_with_speculative(
                record.clone(),
                Profile::Balanced,
                None,
                false,
                Some(draft_plan),
            )
            .await
            .expect("the dflash2 load proceeds against the declared build");
        assert_eq!(loaded.backend_name, "llama.cpp");
        assert!(loaded.draft_handle.is_none(), "in-process: no second load");

        let ready_path = helper
            .parent()
            .expect("the helper has a directory")
            .join(format!("newton-stubborn-{port}.ready"));
        let deadline = std::time::Instant::now() + Duration::from_secs(5);
        let ready_text = loop {
            if let Ok(text) = std::fs::read_to_string(&ready_path) {
                if text.contains("READY") {
                    break text;
                }
            }
            assert!(
                std::time::Instant::now() < deadline,
                "the helper must write its READY line: {}",
                ready_path.display()
            );
            tokio::time::sleep(Duration::from_millis(25)).await;
        };
        assert!(
            ready_text.contains("--model-draft"),
            "the drafter reached the command line: {ready_text}"
        );
        // The ready file prints the argv in Rust's Debug format: each flag
        // and value is its own quoted element, so the pairs are matched
        // element-wise, not as a space-joined string.
        assert!(
            ready_text.contains("\"--spec-type\"") && ready_text.contains("\"draft-dflash2\""),
            "the DFlash2 spec type was sent: {ready_text}"
        );
        assert!(
            ready_text.contains("\"--spec-draft-n-max\"") && ready_text.contains("\"4\""),
            "the unset window gets the default 4: {ready_text}"
        );

        let (parent_pid, _child, _, _) =
            read_ready(&ready_path).expect("the ready file carries the pids");
        let _guard = ProcessTreeGuard {
            pids: [parent_pid, 0],
            files: vec![ready_path.clone()],
        };

        let outcome_id = state
            .models
            .start_plan_outcome(&PlanOutcomeStart {
                plan_signature: "stuck:model1".into(),
                model_id: Some(record.id),
                variant_id: None,
                stage: OutcomeStage::Inference,
                artifact_id: Some(format!("sha256:{}", record.sha256)),
                expected_sha256: Some(record.sha256.clone()),
                moe_plan_id: None,
                moe_cap_reason: None,
                started_at: 100,
            })
            .unwrap();
        let token = CancellationToken::new();
        let abandoned = Arc::new(AtomicBool::new(false));
        state.register_generation(
            outcome_id,
            token.clone(),
            Arc::new(crate::terminal::TerminalResolver::new()),
            abandoned,
        );
        state.set_engine_off_timeout(Duration::from_millis(100));

        let report = state.engine_off().await.unwrap();
        assert_eq!(report["state"], "off");
        assert!(state.loaded.read().await.is_none());

        let outcomes = state.models.list_plan_outcomes(10).unwrap();
        let row = outcomes
            .iter()
            .find(|row| row.id == outcome_id)
            .expect("the stuck run must still have a row");
        assert_eq!(row.status, "failed");
        assert_eq!(row.error_kind.as_deref(), Some("interrupted_by_engine_off"));

        {
            let deadline = std::time::Instant::now() + Duration::from_secs(5);
            while pid_alive(parent_pid) && std::time::Instant::now() < deadline {
                tokio::time::sleep(Duration::from_millis(50)).await;
            }
            assert!(!pid_alive(parent_pid), "the engine must be gone");
        }

        drop(state);
        let _ = std::fs::remove_file(&db_path);
        let _ = std::fs::remove_file(format!("{}-wal", db_path.display()));
        let _ = std::fs::remove_file(format!("{}-shm", db_path.display()));
    }

    #[tokio::test]
    async fn engine_off_force_kills_a_stubborn_draft_tree() {
        let helper = helper_binary();
        assert!(
            helper.exists(),
            "the stubborn helper must be built: {}",
            helper.display()
        );
        let backend = Arc::new(StubbornDraftBackend::new(helper.clone()));
        let mut backends = BackendRegistry::new();
        backends.register(backend.clone()).expect("the backend registers");

        let target_path = temp_tokenizer_gguf("target", &["a", "b", "c"]);
        let draft_path = temp_tokenizer_gguf("draft", &["a", "b", "c"]);
        let db_path = test_dir().join(format!(
            "newton-api-draft-tree-{}-{}.db",
            std::process::id(),
            next_temp()
        ));
        let store = ModelStore::open(&db_path).unwrap();
        let target = store.import_gguf(&target_path).unwrap();
        let draft = store.import_gguf(&draft_path).unwrap();
        let state = AppState::new(test_hardware(), backends, store, None);
        let loaded = state
            .load_model_with_speculative(
                target.clone(),
                Profile::Balanced,
                None,
                false,
                Some(draft_plan(&draft)),
            )
            .await
            .unwrap();
        assert!(loaded.draft_handle.is_some());
        assert!(loaded.draft_backend.is_some());

        let (target_proc, draft_proc) = backend.procs();
        let target_proc = target_proc.expect("the target helper");
        let draft_proc = draft_proc.expect("the draft helper");
        println!(
            "target parent={} child={} ports={}/{}; draft parent={} child={} ports={}/{}",
            target_proc.parent,
            target_proc.child,
            target_proc.parent_port,
            target_proc.child_port,
            draft_proc.parent,
            draft_proc.child,
            draft_proc.parent_port,
            draft_proc.child_port
        );
        let dir = helper.parent().expect("the helper directory");
        let target_ready = dir.join(format!("newton-stubborn-{}.ready", target_proc.parent_port));
        let target_child_ready = dir.join(format!(
            "newton-stubborn-child-{}.ready",
            target_proc.parent_port
        ));
        let draft_ready = dir.join(format!("newton-stubborn-{}.ready", draft_proc.parent_port));
        let draft_child_ready = dir.join(format!(
            "newton-stubborn-child-{}.ready",
            draft_proc.parent_port
        ));
        let _target_guard = ProcessTreeGuard {
            pids: [target_proc.parent, target_proc.child],
            files: vec![target_ready, target_child_ready],
        };
        let _draft_guard = ProcessTreeGuard {
            pids: [draft_proc.parent, draft_proc.child],
            files: vec![draft_ready, draft_child_ready],
        };

        assert!(pid_alive(target_proc.parent));
        assert!(pid_alive(target_proc.child));
        assert!(pid_alive(draft_proc.parent));
        assert!(pid_alive(draft_proc.child));
        assert!(port_open(target_proc.parent_port));
        assert!(port_open(draft_proc.parent_port));

        state.set_engine_off_timeout(Duration::from_millis(100));
        let (outcome_id, token, abandoned) = register_stuck_run_for(&state, &target);
        let report = state.engine_off().await.unwrap();
        assert_eq!(report["state"], "off");
        assert_eq!(report["timed_out"], true);
        assert_eq!(report["remaining_runs"], 0);
        assert!(token.is_cancelled());
        assert!(abandoned.load(Ordering::SeqCst));
        assert!(state.scheduler.reservations().is_empty());
        assert!(state.loaded.read().await.is_none());
        assert_eq!(state.active_generation_count(), 0);

        let deadline = std::time::Instant::now() + Duration::from_secs(5);
        while (pid_alive(target_proc.parent)
            || pid_alive(target_proc.child)
            || pid_alive(draft_proc.parent)
            || pid_alive(draft_proc.child))
            && std::time::Instant::now() < deadline
        {
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
        assert!(
            !pid_alive(target_proc.parent),
            "the target parent must be gone"
        );
        assert!(
            !pid_alive(target_proc.child),
            "the target child must be gone"
        );
        assert!(
            !pid_alive(draft_proc.parent),
            "the draft parent must be gone"
        );
        assert!(
            !pid_alive(draft_proc.child),
            "the draft child must be gone"
        );
        assert!(!port_open(target_proc.parent_port));
        assert!(!port_open(target_proc.child_port));
        assert!(!port_open(draft_proc.parent_port));
        assert!(!port_open(draft_proc.child_port));

        let outcomes = state.models.list_plan_outcomes(10).unwrap();
        let row = outcomes.iter().find(|row| row.id == outcome_id).unwrap();
        assert_eq!(
            row.error_kind.as_deref(),
            Some("interrupted_by_engine_off")
        );

        drop(state);
        let _ = std::fs::remove_file(&target_path);
        let _ = std::fs::remove_file(&draft_path);
        let _ = std::fs::remove_file(&db_path);
        let _ = std::fs::remove_file(format!("{}-wal", db_path.display()));
        let _ = std::fs::remove_file(format!("{}-shm", db_path.display()));
    }

    #[tokio::test]
    async fn engine_off_during_draft_first_starting_stops_the_draft_helper() {
        let helper = helper_binary();
        assert!(
            helper.exists(),
            "the stubborn helper must be built: {}",
            helper.display()
        );
        let backend = Arc::new(StubbornDraftBackend::new(helper.clone()));
        backend.hold_target();
        let mut backends = BackendRegistry::new();
        backends.register(backend.clone()).expect("the backend registers");

        let target_path = temp_tokenizer_gguf("target", &["a", "b", "c"]);
        let draft_path = temp_tokenizer_gguf("draft", &["a", "b", "c"]);
        let db_path = test_dir().join(format!(
            "newton-api-draft-first-off-{}-{}.db",
            std::process::id(),
            next_temp()
        ));
        let store = ModelStore::open(&db_path).unwrap();
        let target = store.import_gguf(&target_path).unwrap();
        let draft = store.import_gguf(&draft_path).unwrap();
        let state = Arc::new(AppState::new(test_hardware(), backends, store, None));

        let load_state = state.clone();
        let load = tokio::spawn(async move {
            load_state
                .load_model_with_speculative(
                    target,
                    Profile::Balanced,
                    None,
                    false,
                    Some(draft_plan(&draft)),
                )
                .await
        });

        let deadline = std::time::Instant::now() + Duration::from_secs(5);
        let draft_proc = loop {
            if let (_, Some(draft_proc)) = backend.procs() {
                break draft_proc;
            }
            assert!(
                std::time::Instant::now() < deadline,
                "the draft helper must write READY before the target load completes"
            );
            tokio::time::sleep(Duration::from_millis(10)).await;
        };
        assert!(
            backend.target_started(),
            "the target load must be in progress"
        );
        assert!(
            backend.procs().0.is_none(),
            "the target helper must not start before off"
        );
        assert!(pid_alive(draft_proc.parent));
        assert!(pid_alive(draft_proc.child));
        assert!(port_open(draft_proc.parent_port));

        let dir = helper.parent().expect("the helper directory");
        let draft_ready = dir.join(format!("newton-stubborn-{}.ready", draft_proc.parent_port));
        let draft_child_ready = dir.join(format!(
            "newton-stubborn-child-{}.ready",
            draft_proc.parent_port
        ));
        let _guard = ProcessTreeGuard {
            pids: [draft_proc.parent, draft_proc.child],
            files: vec![draft_ready, draft_child_ready],
        };

        let report = state.engine_off().await.unwrap();
        assert_eq!(report["state"], "off");
        assert_eq!(report["timed_out"], false);
        assert_eq!(report["remaining_runs"], 0);

        // The off boundary must already be clean. These checks run before the
        // load task is awaited, so a draft tree or a claim that outlives off
        // fails the test.
        assert!(
            !pid_alive(draft_proc.parent),
            "the draft parent must be dead when off returns"
        );
        assert!(
            !pid_alive(draft_proc.child),
            "the draft child must be dead when off returns"
        );
        assert!(
            !port_open(draft_proc.parent_port),
            "the draft parent port must be closed when off returns"
        );
        assert!(
            !port_open(draft_proc.child_port),
            "the draft child port must be closed when off returns"
        );
        assert!(
            backend.procs().0.is_none(),
            "the target helper must never start"
        );
        assert!(
            state.scheduler.reservations().is_empty(),
            "the combined claim must be released when off returns"
        );
        assert!(state.loaded.read().await.is_none());
        assert_eq!(state.engine_state().await, EngineState::Off);
        assert_eq!(state.active_generation_count(), 0);

        let result = load.await.unwrap();
        assert!(
            result.is_err(),
            "the cancelled draft-first load must not succeed"
        );
        assert!(
            backend.target_cancelled(),
            "the startup token must cancel the target load"
        );
        let outcomes = state.models.list_plan_outcomes(10).unwrap();
        assert!(
            outcomes.iter().all(|row| row.status != "running"),
            "no running row may remain"
        );

        drop(state);
        let _ = std::fs::remove_file(&target_path);
        let _ = std::fs::remove_file(&draft_path);
        let _ = std::fs::remove_file(&db_path);
        let _ = std::fs::remove_file(format!("{}-wal", db_path.display()));
        let _ = std::fs::remove_file(format!("{}-shm", db_path.display()));
    }

    #[tokio::test]
    async fn engine_off_with_a_shared_process_draft_kills_the_target_tree() {
        let env = TestEnv::with_model(temp_tokenizer_gguf("target", &["a", "b", "c"]));
        env.backend.set_separate_draft(false);
        let draft_path = temp_tokenizer_gguf("draft", &["a", "b", "c"]);
        let draft = env.state.models.import_gguf(&draft_path).unwrap();
        let loaded = env
            .state
            .load_model_with_speculative(
                env.record.clone(),
                Profile::Balanced,
                None,
                false,
                Some(draft_plan(&draft)),
            )
            .await
            .unwrap();
        assert!(loaded.draft_handle.is_some());
        assert!(loaded.draft_backend.is_some());
        assert!(env.backend.process_alive());

        let report = env.state.engine_off().await.unwrap();
        assert_eq!(report["state"], "off");
        assert_eq!(report["timed_out"], false);
        assert_eq!(report["remaining_runs"], 0);
        assert!(!env.backend.process_alive());
        assert!(env.state.scheduler.reservations().is_empty());
        assert!(env.state.loaded.read().await.is_none());
        assert_eq!(env.state.engine_state().await, EngineState::Off);

        env.cleanup();
    }

    #[tokio::test]
    async fn engine_off_keeps_the_claim_when_the_draft_survives() {
        let env = TestEnv::with_model(temp_tokenizer_gguf("target", &["a", "b", "c"]));
        let draft_path = temp_tokenizer_gguf("draft", &["a", "b", "c"]);
        let draft = env.state.models.import_gguf(&draft_path).unwrap();
        let loaded = env
            .state
            .load_model_with_speculative(
                env.record.clone(),
                Profile::Balanced,
                None,
                false,
                Some(draft_plan(&draft)),
            )
            .await
            .unwrap();
        assert!(loaded.draft_handle.is_some());
        env.backend
            .draft_force_stop_fails
            .store(true, Ordering::SeqCst);

        let error = env.state.engine_off().await.unwrap_err();
        assert_eq!(error.code, "engine_off_failed");
        assert_eq!(error.details["backend_alive"], true);
        assert_eq!(error.details["state"], "error");
        assert_eq!(env.state.engine_state().await, EngineState::Error);

        let still = env
            .state
            .loaded
            .read()
            .await
            .clone()
            .expect("the model must stay loaded on a failed off");
        assert_eq!(still.handle.id, loaded.handle.id);
        assert!(still.draft_handle.is_some());
        assert!(still.draft_backend.is_some());
        let reservations = env.state.scheduler.reservations();
        assert_eq!(reservations.len(), 1, "the combined claim must stay");
        assert!(reservations[0].draft_claim.is_some());

        let on = env.state.engine_on().await.unwrap_err();
        assert_eq!(on.code, "engine_error");
        assert_eq!(on.status, StatusCode::SERVICE_UNAVAILABLE);

        // A second off retries the force-stop and can succeed.
        env.backend
            .draft_force_stop_fails
            .store(false, Ordering::SeqCst);
        let report = env.state.engine_off().await.unwrap();
        assert_eq!(report["state"], "off");
        assert!(env.state.scheduler.reservations().is_empty());
        assert!(env.state.loaded.read().await.is_none());

        let _ = std::fs::remove_file(draft_path);
        env.cleanup();
    }

    #[tokio::test]
    async fn engine_off_during_an_active_embed_stops_the_tree() {
        let model_path = temp_gguf();
        let db_path = test_dir().join(format!(
            "newton-api-perception-{}-{}.db",
            std::process::id(),
            next_temp()
        ));
        let store = ModelStore::open(&db_path).unwrap();
        store.import_gguf(&model_path).unwrap();
        let mut backends = BackendRegistry::new();
        backends.register(Arc::new(FlakyBackend::new())).expect("the backend registers");
        let probe: HardwareProbe = Arc::new(|| Box::pin(async { Ok(cpu_hardware()) }));
        let state = Arc::new(
            AppState::new(cpu_hardware(), backends, store, None)
                .with_hardware_probe(probe)
                .with_perception_config(crate::perception::PerceptionConfig {
                    spike: true,
                    test_worker: true,
                    embed_delay_ms: 3_000,
                    ..Default::default()
                }),
        );

        let run_state = state.clone();
        let run = tokio::spawn(async move {
            run_state
                .embed_perception("xtiny", vec![0.5, 1.0, 1.5], None, None)
                .await
        });

        let deadline = std::time::Instant::now() + Duration::from_secs(30);
        let (pid, child_pid) = loop {
            if let Some(sidecar) = state.perception.read().await.as_ref() {
                break (sidecar.pid, sidecar.child_pid);
            }
            assert!(
                std::time::Instant::now() < deadline,
                "the sidecar did not start"
            );
            tokio::time::sleep(Duration::from_millis(25)).await;
        };
        let deadline = std::time::Instant::now() + Duration::from_secs(10);
        while state.active_embed.lock().await.is_none() {
            assert!(
                std::time::Instant::now() < deadline,
                "the embed did not become active"
            );
            tokio::time::sleep(Duration::from_millis(25)).await;
        }
        assert_ne!(pid, child_pid, "the fixture tree needs two processes");
        assert!(pid_alive(pid), "the sidecar parent must be alive");
        assert!(pid_alive(child_pid), "the sidecar worker must be alive");

        let started = std::time::Instant::now();
        let report = tokio::time::timeout(Duration::from_secs(15), state.engine_off())
            .await
            .expect("engine off must return within 15 s")
            .unwrap();
        assert_eq!(report["state"], "off");
        assert!(
            started.elapsed() < Duration::from_secs(10),
            "engine off took {:?}",
            started.elapsed()
        );

        let deadline = std::time::Instant::now() + Duration::from_secs(5);
        while (pid_alive(pid) || pid_alive(child_pid))
            && std::time::Instant::now() < deadline
        {
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
        assert!(!pid_alive(pid), "the sidecar parent must be dead");
        assert!(!pid_alive(child_pid), "the sidecar worker must be dead");
        assert!(
            state.perception.read().await.is_none(),
            "the claim must be released"
        );
        assert!(
            state.active_embed.lock().await.is_none(),
            "no embed may stay active"
        );

        let error = run.await.unwrap().unwrap_err();
        assert_eq!(error.code, "interrupted_by_engine_off");

        let rows = state.models.list_plan_outcomes(10).unwrap();
        assert_eq!(rows.len(), 1, "one embed row, got {rows:?}");
        let row = &rows[0];
        assert_eq!(row.stage, "generate");
        assert_eq!(row.status, "failed");
        assert_eq!(row.outcome, "failed");
        assert_eq!(
            row.error_kind.as_deref(),
            Some("interrupted_by_engine_off")
        );
        assert_eq!(row.finish_reason.as_deref(), Some("error"));
        assert_eq!(row.cancel_reason, None);

        drop(state);
        let _ = std::fs::remove_file(&model_path);
        let _ = std::fs::remove_file(&db_path);
        let _ = std::fs::remove_file(format!("{}-wal", db_path.display()));
        let _ = std::fs::remove_file(format!("{}-shm", db_path.display()));
    }

    #[tokio::test]
    async fn engine_off_during_a_slow_sidecar_load_kills_the_process() {
        let marker = test_dir().join("perception-slow-start.pid");
        let _ = std::fs::remove_file(&marker);
        let (state, db_path) = perception_test_state(crate::perception::PerceptionConfig {
            script: PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("tests/support/slow_start_sidecar.py"),
            spike: true,
            ..Default::default()
        });
        let run_state = state.clone();
        let run = tokio::spawn(async move {
            run_state
                .embed_perception("xtiny", vec![0.5, 1.0, 1.5], None, None)
                .await
        });

        let deadline = std::time::Instant::now() + Duration::from_secs(10);
        let pid = loop {
            if let Ok(text) = std::fs::read_to_string(&marker) {
                if let Ok(pid) = text.trim().parse::<u32>() {
                    break pid;
                }
            }
            assert!(
                std::time::Instant::now() < deadline,
                "the slow sidecar did not write its PID"
            );
            tokio::time::sleep(Duration::from_millis(25)).await;
        };
        assert!(pid_alive(pid), "the sidecar must be loading");

        let started = std::time::Instant::now();
        let report = tokio::time::timeout(Duration::from_secs(10), state.engine_off())
            .await
            .expect("engine off must return within 10 s")
            .unwrap();
        assert_eq!(report["state"], "off");
        assert!(
            started.elapsed() < Duration::from_secs(5),
            "engine off waited for the slow load"
        );

        // Off must not report before the cancelled start killed its process and
        // wrote its row. Both checks therefore run right after off returns.
        assert!(
            !pid_alive(pid),
            "engine off returned while the slow sidecar was still alive"
        );
        let rows = state.models.list_plan_outcomes(10).unwrap();
        assert_eq!(
            rows.len(),
            1,
            "one off row right after off, got {rows:?}"
        );
        assert_eq!(rows[0].status, "failed");
        assert_eq!(rows[0].outcome, "failed");
        assert_eq!(
            rows[0].error_kind.as_deref(),
            Some("interrupted_by_engine_off")
        );
        assert_eq!(rows[0].finish_reason.as_deref(), Some("error"));

        let error = tokio::time::timeout(Duration::from_secs(10), run)
            .await
            .expect("the embed must return")
            .unwrap()
            .unwrap_err();
        assert_eq!(error.code, "interrupted_by_engine_off");
        assert!(state.perception.read().await.is_none());
        assert!(state.active_embed.lock().await.is_none());

        let _ = std::fs::remove_file(&marker);
        cleanup_perception(state, &db_path);
    }

    #[tokio::test]
    async fn a_warm_sidecar_reuses_the_same_process() {
        let (state, db_path) = perception_test_state(crate::perception::PerceptionConfig {
            spike: true,
            ..Default::default()
        });
        let first = state
            .embed_perception("xtiny", vec![0.5, 1.0, 1.5], None, None)
            .await
            .unwrap();
        assert_eq!(first["mode"].as_str(), Some("spike"));
        let pid = state.perception.read().await.as_ref().unwrap().pid;

        let second = state
            .embed_perception("xtiny", vec![0.5, 1.0, 1.5], None, None)
            .await
            .unwrap();
        assert_eq!(second["mode"].as_str(), Some("spike"));
        assert_eq!(
            state.perception.read().await.as_ref().unwrap().pid,
            pid,
            "a warm sidecar must be reused"
        );
        assert_eq!(state.models.list_plan_outcomes(10).unwrap().len(), 2);

        let report = state.engine_off().await.unwrap();
        assert_eq!(report["state"], "off");
        cleanup_perception(state, &db_path);
    }

    #[tokio::test]
    async fn perception_rejects_a_claim_that_does_not_fit() {
        let model_path = temp_gguf();
        let db_path = test_dir().join(format!(
            "newton-api-perception-oom-{}-{}.db",
            std::process::id(),
            next_temp()
        ));
        let store = ModelStore::open(&db_path).unwrap();
        store.import_gguf(&model_path).unwrap();
        let mut backends = BackendRegistry::new();
        backends.register(Arc::new(FlakyBackend::new())).expect("the backend registers");
        let mut hardware = cpu_hardware();
        hardware.memory.available_bytes = 64 * 1024 * 1024;
        let source = hardware.clone();
        let probe: HardwareProbe = Arc::new(move || {
            let hardware = source.clone();
            Box::pin(async move { Ok(hardware) })
        });
        let state = Arc::new(
            AppState::new(hardware, backends, store, None)
                .with_hardware_probe(probe)
                .with_perception_config(crate::perception::PerceptionConfig {
                    spike: true,
                    ..Default::default()
                }),
        );

        let error = state
            .embed_perception("xtiny", vec![1.0], None, None)
            .await
            .unwrap_err();
        assert_eq!(error.code, "perception_out_of_memory");
        assert!(
            state.perception.read().await.is_none(),
            "a rejected claim must not start the sidecar"
        );

        let rows = state.models.list_plan_outcomes(10).unwrap();
        assert_eq!(rows.len(), 1);
        let row = &rows[0];
        assert_eq!(row.status, "rejected");
        assert_eq!(row.outcome, "rejected");
        assert_eq!(row.stage, "admission");
        assert_eq!(row.error_kind.as_deref(), Some("perception_out_of_memory"));
        assert_eq!(row.finish_reason, None);
        assert_eq!(row.cancel_reason, None);

        drop(state);
        let _ = std::fs::remove_file(&model_path);
        let _ = std::fs::remove_file(&db_path);
        let _ = std::fs::remove_file(format!("{}-wal", db_path.display()));
        let _ = std::fs::remove_file(format!("{}-shm", db_path.display()));
    }

    fn perception_test_state(
        config: crate::perception::PerceptionConfig,
    ) -> (Arc<AppState>, PathBuf) {
        let db_path = test_dir().join(format!(
            "newton-api-perception-{}-{}.db",
            std::process::id(),
            next_temp()
        ));
        let store = ModelStore::open(&db_path).unwrap();
        let mut backends = BackendRegistry::new();
        backends.register(Arc::new(FlakyBackend::new())).expect("the backend registers");
        let probe: HardwareProbe = Arc::new(|| Box::pin(async { Ok(cpu_hardware()) }));
        let state = Arc::new(
            AppState::new(cpu_hardware(), backends, store, None)
                .with_hardware_probe(probe)
                .with_perception_config(config),
        );
        (state, db_path)
    }

    fn cleanup_perception(state: Arc<AppState>, db_path: &PathBuf) {
        drop(state);
        let _ = std::fs::remove_file(db_path);
        let _ = std::fs::remove_file(format!("{}-wal", db_path.display()));
        let _ = std::fs::remove_file(format!("{}-shm", db_path.display()));
    }

    #[tokio::test]
    async fn perception_refuses_to_start_without_weights() {
        let (state, db_path) = perception_test_state(crate::perception::PerceptionConfig {
            weights: None,
            license: None,
            ..Default::default()
        });
        let error = state
            .embed_perception(
                "xtiny",
                vec![1.0],
                Some(vec![1, 1, 1]),
                Some(vec![vec![0.0, 0.0, 0.0]]),
            )
            .await
            .unwrap_err();
        assert_eq!(error.code, "perception_weights_missing");
        assert!(state.perception.read().await.is_none());
        assert!(
            state.models.list_plan_outcomes(10).unwrap().is_empty(),
            "a refused start writes no run row"
        );
        cleanup_perception(state, &db_path);
    }

    #[tokio::test]
    async fn perception_refuses_to_start_without_a_license_record() {
        let weights_path = test_dir().join(format!(
            "perception-checkpoint-{}-{}",
            std::process::id(),
            next_temp()
        ));
        std::fs::create_dir_all(&weights_path).unwrap();
        std::fs::write(weights_path.join("config.json"), "{}").unwrap();
        let (state, db_path) = perception_test_state(crate::perception::PerceptionConfig {
            weights: Some(weights_path.clone()),
            license: None,
            ..Default::default()
        });
        let error = state
            .embed_perception(
                "xtiny",
                vec![1.0],
                Some(vec![1, 1, 1]),
                Some(vec![vec![0.0, 0.0, 0.0]]),
            )
            .await
            .unwrap_err();
        assert_eq!(error.code, "perception_license_missing");
        assert!(state.perception.read().await.is_none());
        assert!(state.models.list_plan_outcomes(10).unwrap().is_empty());
        cleanup_perception(state, &db_path);
        let _ = std::fs::remove_dir_all(&weights_path);
    }

    #[tokio::test]
    async fn perception_refuses_a_json_fixture_in_production() {
        let weights_path = test_dir().join(format!(
            "perception-fixture-{}-{}.json",
            std::process::id(),
            next_temp()
        ));
        let license_path = test_dir().join(format!(
            "perception-license-{}-{}.json",
            std::process::id(),
            next_temp()
        ));
        std::fs::write(
            &weights_path,
            r#"{"model":"xtiny","projection":[[1.0,0.0]]}"#,
        )
        .unwrap();
        std::fs::write(
            &license_path,
            r#"{"revision":"test","license":"CC BY-NC 4.0","source_url":"https://example.com"}"#,
        )
        .unwrap();
        let (state, db_path) = perception_test_state(crate::perception::PerceptionConfig {
            weights: Some(weights_path.clone()),
            license: Some(license_path.clone()),
            ..Default::default()
        });

        let positions = vec![vec![0.0, 0.0, 0.0], vec![0.0, 0.0, 0.0]];
        let error = state
            .embed_perception(
                "xtiny",
                vec![1.0, 2.0, 3.0, 4.0],
                Some(vec![1, 2, 2]),
                Some(positions),
            )
            .await
            .unwrap_err();
        assert_eq!(error.code, "perception_weights_invalid");
        assert!(
            error.message.contains("JSON"),
            "the refusal must name the JSON fixture"
        );
        assert!(state.perception.read().await.is_none());

        cleanup_perception(state, &db_path);
        let _ = std::fs::remove_file(&weights_path);
        let _ = std::fs::remove_file(&license_path);
    }

    #[tokio::test]
    async fn engine_off_during_a_speculative_stream_records_one_kind() {
        let env = TestEnv::with_model(temp_tokenizer_gguf("target", &["a", "b", "c"]));
        let draft_path = temp_tokenizer_gguf("draft", &["a", "b", "c"]);
        let draft = env.state.models.import_gguf(&draft_path).unwrap();
        env.state
            .load_model_with_speculative(
                env.record.clone(),
                Profile::Balanced,
                None,
                false,
                Some(draft_plan(&draft)),
            )
            .await
            .unwrap();
        env.backend.long_stream.store(true, Ordering::SeqCst);

        let request = json!({
            "model": "local",
            "messages": [{ "role": "user", "content": "hello" }],
            "stream": true,
            "max_tokens": 4,
        });
        let response = crate::app(env.state.clone())
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/chat/completions")
                    .header("content-type", "application/json")
                    .body(Body::from(request.to_string()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);

        let off_state = env.state.clone();
        let off = tokio::spawn(async move { off_state.engine_off().await });
        let body = to_bytes(response.into_body(), 1024 * 1024).await.unwrap();
        let text = String::from_utf8_lossy(&body);
        assert!(text.contains("[DONE]"), "the stream must end: {text}");
        let report = off.await.unwrap().unwrap();
        assert_eq!(report["state"], "off");
        assert_eq!(report["remaining_runs"], 0);
        assert!(env.state.scheduler.reservations().is_empty());
        assert!(env.state.loaded.read().await.is_none());
        assert!(!env.backend.process_alive(), "both processes must be gone");

        let outcomes = env.state.models.list_plan_outcomes(10).unwrap();
        let rows: Vec<_> = outcomes
            .iter()
            .filter(|row| row.stage == "generate")
            .collect();
        assert_eq!(rows.len(), 1, "one speculative run row");
        assert_eq!(rows[0].status, "failed");
        assert_eq!(
            rows[0].error_kind.as_deref(),
            Some("interrupted_by_engine_off")
        );
        assert_eq!(rows[0].outcome, "failed");

        let _ = std::fs::remove_file(draft_path);
        env.cleanup();
    }

    #[tokio::test]
    async fn engine_off_releases_after_the_draft_is_already_dead() {
        let env = TestEnv::with_model(temp_tokenizer_gguf("target", &["a", "b", "c"]));
        let draft_path = temp_tokenizer_gguf("draft", &["a", "b", "c"]);
        let draft = env.state.models.import_gguf(&draft_path).unwrap();
        env.state
            .load_model_with_speculative(
                env.record.clone(),
                Profile::Balanced,
                None,
                false,
                Some(draft_plan(&draft)),
            )
            .await
            .unwrap();
        env.backend.draft_alive.store(false, Ordering::SeqCst);

        let report = env.state.engine_off().await.unwrap();
        assert_eq!(report["state"], "off");
        assert!(env.state.scheduler.reservations().is_empty());
        assert!(env.state.loaded.read().await.is_none());
        assert!(!env.backend.process_alive());

        let _ = std::fs::remove_file(draft_path);
        env.cleanup();
    }

    #[tokio::test]
    async fn engine_off_twice_reports_no_change_the_second_time() {
        let env = TestEnv::new();
        env.load().await;
        let first = env.state.engine_off().await.unwrap();
        assert_eq!(first["state"], "off");
        assert_eq!(first["changed"], true);
        let second = env.state.engine_off().await.unwrap();
        assert_eq!(second["state"], "off");
        assert_eq!(second["changed"], false);
        assert_eq!(second["timed_out"], false);
        assert_eq!(second["remaining_runs"], 0);
        assert!(env.state.scheduler.reservations().is_empty());
        env.cleanup();
    }

    #[tokio::test]
    async fn engine_on_during_stopping_is_a_conflict() {
        let env = TestEnv::new();
        env.load().await;
        env.state
            .set_engine_off_timeout(Duration::from_millis(500));
        let (outcome_id, token, abandoned) = register_stuck_run(&env);

        let off_state = env.state.clone();
        let off = tokio::spawn(async move { off_state.engine_off().await });
        let deadline = tokio::time::Instant::now() + Duration::from_secs(2);
        while env.state.engine_state().await != EngineState::Stopping {
            assert!(
                tokio::time::Instant::now() < deadline,
                "off must enter stopping"
            );
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        let error = env.state.engine_on().await.unwrap_err();
        assert_eq!(error.status, StatusCode::CONFLICT);
        assert_eq!(error.code, "engine_stopping");

        let report = off.await.unwrap().unwrap();
        assert_eq!(report["state"], "off");
        assert!(token.is_cancelled());
        assert!(abandoned.load(Ordering::SeqCst));
        let outcomes = env.state.models.list_plan_outcomes(10).unwrap();
        let row = outcomes.iter().find(|row| row.id == outcome_id).unwrap();
        assert_eq!(row.error_kind.as_deref(), Some("interrupted_by_engine_off"));
        assert!(env.state.scheduler.reservations().is_empty());
        env.cleanup();
    }

    #[tokio::test]
    async fn load_while_the_engine_is_in_error_takes_no_reservation() {
        let env = TestEnv::new();
        let old = env.load().await;
        env.backend.force_stop_fails.store(true, Ordering::SeqCst);
        let error = env.state.engine_off().await.unwrap_err();
        assert_eq!(error.code, "engine_off_failed");
        assert_eq!(env.state.engine_state().await, EngineState::Error);

        let load_error = env.load_fails().await;
        assert_eq!(load_error.status, StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(load_error.code, "engine_error");
        assert_eq!(env.state.scheduler.reservations().len(), 1);
        let still = env.state.loaded.read().await.clone().unwrap();
        assert_eq!(still.handle.id, old.handle.id);

        env.backend.force_stop_fails.store(false, Ordering::SeqCst);
        env.state.engine_off().await.unwrap();
        env.cleanup();
    }

    #[tokio::test]
    async fn engine_off_clears_a_loaded_variant() {
        use newton_core::ModelVariant;

        let env = TestEnv::new();
        let variant_path = temp_gguf();
        std::fs::OpenOptions::new()
            .append(true)
            .open(&variant_path)
            .unwrap()
            .write_all(b"variant bytes")
            .unwrap();
        let variant = env
            .state
            .models
            .register_variant(env.record.id, &variant_path, &ModelVariant::Abliterated)
            .unwrap();
        let loaded = env
            .state
            .load_model(
                env.record.clone(),
                Profile::Balanced,
                Some(variant.id.clone()),
                false,
            )
            .await
            .unwrap();
        assert_eq!(loaded.variant_id.as_deref(), Some(variant.id.as_str()));

        env.state.engine_off().await.unwrap();
        let status = env.state.engine_status().await;
        assert_eq!(status["state"], "off");
        assert!(status["loaded_model"].is_null());
        assert!(
            status["loaded_variant_id"].is_null(),
            "engine off must clear the loaded variant"
        );
        assert!(env.state.scheduler.reservations().is_empty());

        let _ = std::fs::remove_file(variant_path);
        env.cleanup();
    }

    async fn assert_handshake_failure_row(code: &str) {
        let env = TestEnv::new();
        env.backend.fail_next.store(true, Ordering::SeqCst);
        env.backend.set_load_error_code(code);
        let error = env.load_fails().await;
        assert_eq!(error.code, code, "the API must carry the typed code");

        let outcomes = env.state.models.list_plan_outcomes(10).unwrap();
        let row = outcomes
            .iter()
            .find(|row| row.stage == "backend_load" && row.status == "failed")
            .expect("a failed load row");
        assert_eq!(row.outcome, "failed");
        assert_eq!(row.error_kind.as_deref(), Some(code));
        assert_ne!(
            row.error_kind.as_deref(),
            Some("backend_exited"),
            "a handshake failure is not a process exit"
        );
        assert_eq!(row.finish_reason, None);
        assert_eq!(row.cancel_reason, None);
        assert!(env.state.scheduler.reservations().is_empty());
        env.cleanup();
    }

    #[tokio::test]
    async fn alias_mismatch_is_recorded_as_a_typed_load_error() {
        assert_handshake_failure_row("alias_mismatch").await;
    }

    #[tokio::test]
    async fn weight_hash_mismatch_is_recorded_as_a_typed_load_error() {
        assert_handshake_failure_row("weight_hash_mismatch").await;
    }

    #[tokio::test]
    async fn failed_swap_restores_the_previous_model() {
        let env = TestEnv::new();
        let first = env.load().await;
        let first_reservation = first.reservation_id.clone();
        let first_claim = first.plan.claim;

        env.backend.fail_next.store(true, Ordering::SeqCst);
        let error = env.load_fails().await;
        assert_eq!(error.code, "test_load_failure");
        assert_eq!(
            env.backend.events(),
            vec!["load_ok", "unload", "load_failed", "load_ok"],
            "the failure must come after the unload, then the restore loads"
        );

        let restored = env
            .state
            .loaded
            .read()
            .await
            .clone()
            .expect("the previous model must be restored");
        assert_eq!(restored.record.id, env.record.id);
        assert_eq!(restored.plan.claim, first_claim);
        assert_ne!(restored.reservation_id, first_reservation);

        let reservations = env.state.scheduler.reservations();
        assert_eq!(
            reservations.len(),
            1,
            "only the restored model may hold a claim"
        );
        assert_eq!(reservations[0].id, restored.reservation_id);
        assert_eq!(reservations[0].claim, first_claim);

        env.cleanup();
    }

    #[tokio::test]
    async fn speculative_load_route_succeeds_after_2c() {
        let env = TestEnv::with_model(temp_tokenizer_gguf("target", &["a", "b", "c"]));
        let first = env.load().await;
        let draft_path = temp_tokenizer_gguf("draft", &["a", "b", "c"]);
        let draft = env.state.models.import_gguf(&draft_path).unwrap();

        let response = crate::app(env.state.clone())
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/newton/load")
                    .header("content-type", "application/json")
                    .body(Body::from(
                        speculative_body(&env.record, &draft).to_string(),
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let body = to_bytes(response.into_body(), 1024 * 1024).await.unwrap();
        let body: Value = serde_json::from_slice(&body).unwrap();
        assert!(body["draft_artifact_id"].as_str().is_some());
        assert_eq!(body["draft_plan"]["intent"], "enabled");

        let loaded = env.state.loaded.read().await.clone().unwrap();
        assert!(loaded.draft_handle.is_some());
        assert!(loaded.draft_backend.is_some());
        assert_ne!(loaded.handle.id, first.handle.id);
        let reservations = env.state.scheduler.reservations();
        assert_eq!(reservations.len(), 1);
        assert!(reservations[0].draft_claim.is_some());

        let _ = std::fs::remove_file(draft_path);
        env.cleanup();
    }

    #[tokio::test]
    async fn draft_tokenizer_rejection_leaves_the_old_model_serving() {
        let env = TestEnv::with_model(temp_tokenizer_gguf("target", &["a", "b", "c"]));
        let old = env.load().await;
        let old_handle = old.handle.clone();
        let old_reservation = old.reservation_id.clone();

        let draft_path = temp_tokenizer_gguf("draft", &["a", "b", "d"]);
        let draft = env.state.models.import_gguf(&draft_path).unwrap();
        let error = load_speculative_fails(&env, draft_plan(&draft)).await;
        assert_eq!(error.code, "tokenizer_incompatible");
        assert_eq!(
            error.details["reason"].as_str(),
            Some("tokenizer_hash_mismatch")
        );
        assert_eq!(
            error.details["error_kind"].as_str(),
            Some("tokenizer_incompatible")
        );
        assert!(error.details["outcome_id"].as_i64().is_some());

        let loaded = env
            .state
            .loaded
            .read()
            .await
            .clone()
            .expect("the old model must stay loaded");
        assert_eq!(loaded.handle.id, old_handle.id);
        assert_eq!(loaded.reservation_id, old_reservation);
        assert_eq!(env.state.scheduler.reservations().len(), 1);

        // The old model still answers on its original handle.
        let mut stream = env
            .backend
            .generate(
                &old_handle,
                GenerationRequest {
                    messages: Vec::new(),
                    max_tokens: 8,
                    temperature: 0.0,
                    top_p: 1.0,
                    stop: Vec::new(),
                    seed: None,
                    tools: Vec::new(),
                    tool_choice: None,
                },
                CancellationToken::new(),
            )
            .await
            .unwrap();
        let mut tokens = 0;
        while let Some(event) = stream.recv().await {
            if matches!(event, GenerationEvent::Token { .. }) {
                tokens += 1;
            }
        }
        assert_eq!(tokens, 1, "the old model must still generate");

        let outcomes = env.state.models.list_plan_outcomes(10).unwrap();
        assert!(outcomes.iter().any(|row| {
            row.error_kind.as_deref() == Some("tokenizer_incompatible")
                && row.stage == "admission"
        }));

        // Prove the HTTP chat path still serves the old model, not only the
        // backend handle. The request goes through the same routes as a user
        // request and must return the old model's token.
        let TestEnv {
            state,
            model_path,
            db_path,
            ..
        } = env;
        let request = json!({
            "model": "local",
            "messages": [{ "role": "user", "content": "hello" }],
            "stream": true,
            "max_tokens": 4,
        });
        let response = crate::app(state.clone())
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/chat/completions")
                    .header("content-type", "application/json")
                    .body(Body::from(request.to_string()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let content_type = response
            .headers()
            .get(axum::http::header::CONTENT_TYPE)
            .and_then(|value| value.to_str().ok())
            .unwrap_or_default()
            .to_string();
        assert!(
            content_type.starts_with("text/event-stream"),
            "the chat reply must be an SSE stream, got {content_type}"
        );
        let body = to_bytes(response.into_body(), 1024 * 1024).await.unwrap();
        let text = String::from_utf8_lossy(&body);
        assert_eq!(
            text.matches("\"content\":\"ok\"").count(),
            1,
            "one new stream must carry the old token: {text}"
        );
        assert_eq!(
            text.matches("[DONE]").count(),
            1,
            "the one new stream must end once: {text}"
        );

        drop(state);
        let _ = std::fs::remove_file(draft_path);
        let _ = std::fs::remove_file(model_path);
        let _ = std::fs::remove_file(&db_path);
        let _ = std::fs::remove_file(format!("{}-wal", db_path.display()));
        let _ = std::fs::remove_file(format!("{}-shm", db_path.display()));
    }

    #[tokio::test]
    async fn speculative_to_speculative_swap_keeps_one_combined_claim() {
        let env = TestEnv::with_model(temp_tokenizer_gguf("target", &["a", "b", "c"]));
        let draft_a_path = temp_tokenizer_gguf("draft-a", &["a", "b", "c"]);
        let draft_b_path = temp_tokenizer_gguf("draft-b", &["a", "b", "c"]);
        let draft_a = env.state.models.import_gguf(&draft_a_path).unwrap();
        let draft_b = env.state.models.import_gguf(&draft_b_path).unwrap();

        let first = env
            .state
            .load_model_with_speculative(
                env.record.clone(),
                Profile::Balanced,
                None,
                false,
                Some(draft_plan(&draft_a)),
            )
            .await
            .unwrap();
        assert!(first.draft_handle.is_some());
        assert_eq!(env.state.scheduler.reservations().len(), 1);

        let second = env
            .state
            .load_model_with_speculative(
                env.record.clone(),
                Profile::Balanced,
                None,
                false,
                Some(draft_plan(&draft_b)),
            )
            .await
            .unwrap();
        assert!(second.draft_handle.is_some());
        assert_ne!(first.handle.id, second.handle.id);
        let reservations = env.state.scheduler.reservations();
        assert_eq!(reservations.len(), 1, "one combined entry after the swap");
        assert!(reservations[0].draft_claim.is_some());
        assert_eq!(reservations[0].id, second.reservation_id);

        env.cleanup();
        let _ = std::fs::remove_file(draft_a_path);
        let _ = std::fs::remove_file(draft_b_path);
    }

    #[tokio::test]
    async fn speculative_to_target_only_swap_releases_the_draft_claim() {
        let env = TestEnv::with_model(temp_tokenizer_gguf("target", &["a", "b", "c"]));
        let draft_path = temp_tokenizer_gguf("draft", &["a", "b", "c"]);
        let draft = env.state.models.import_gguf(&draft_path).unwrap();

        let first = env
            .state
            .load_model_with_speculative(
                env.record.clone(),
                Profile::Balanced,
                None,
                false,
                Some(draft_plan(&draft)),
            )
            .await
            .unwrap();
        assert!(first.draft_handle.is_some());

        let second = env
            .state
            .load_model(env.record.clone(), Profile::Balanced, None, false)
            .await
            .unwrap();
        assert!(second.draft_handle.is_none());
        let reservations = env.state.scheduler.reservations();
        assert_eq!(reservations.len(), 1, "one target-only entry after the swap");
        assert!(
            reservations[0].draft_claim.is_none(),
            "no orphan draft claim"
        );
        assert_eq!(reservations[0].id, second.reservation_id);

        env.cleanup();
        let _ = std::fs::remove_file(draft_path);
    }

    #[tokio::test]
    async fn target_only_to_speculative_swap_keeps_one_combined_claim() {
        let env = TestEnv::with_model(temp_tokenizer_gguf("target", &["a", "b", "c"]));
        let first = env.load().await;
        assert!(first.draft_handle.is_none());
        assert_eq!(env.state.scheduler.reservations().len(), 1);

        let draft_path = temp_tokenizer_gguf("draft", &["a", "b", "c"]);
        let draft = env.state.models.import_gguf(&draft_path).unwrap();
        let second = env
            .state
            .load_model_with_speculative(
                env.record.clone(),
                Profile::Balanced,
                None,
                false,
                Some(draft_plan(&draft)),
            )
            .await
            .unwrap();
        assert!(second.draft_handle.is_some());
        let reservations = env.state.scheduler.reservations();
        assert_eq!(reservations.len(), 1, "one combined entry after the swap");
        assert!(reservations[0].draft_claim.is_some());
        assert_eq!(reservations[0].id, second.reservation_id);

        env.cleanup();
        let _ = std::fs::remove_file(draft_path);
    }

    #[tokio::test]
    async fn draft_oom_rejection_leaves_the_old_model_serving() {
        let env = TestEnv::with_model(temp_tokenizer_gguf("target", &["a", "b", "c"]));
        let old = env.load().await;
        let draft_path = temp_tokenizer_gguf("draft", &["a", "b", "c"]);
        let draft = env.state.models.import_gguf(&draft_path).unwrap();
        let mut plan = draft_plan(&draft);
        plan.draft_ctx = 1_000_000_000;

        let error = load_speculative_fails(&env, plan).await;
        assert_eq!(error.code, "draft_out_of_memory");
        let loaded = env.state.loaded.read().await.clone().unwrap();
        assert_eq!(loaded.handle.id, old.handle.id);
        assert_eq!(env.state.scheduler.reservations().len(), 1);

        let _ = std::fs::remove_file(draft_path);
        env.cleanup();
    }

    #[tokio::test]
    async fn draft_hash_mismatch_leaves_the_old_model_serving() {
        let env = TestEnv::with_model(temp_tokenizer_gguf("target", &["a", "b", "c"]));
        let old = env.load().await;
        let draft_path = temp_tokenizer_gguf("draft", &["a", "b", "c"]);
        let draft = env.state.models.import_gguf(&draft_path).unwrap();
        let mut plan = draft_plan(&draft);
        plan.draft_artifact_sha256 = Some("0".repeat(64));

        let error = load_speculative_fails(&env, plan).await;
        assert_eq!(error.code, "draft_artifact_mismatch");
        let loaded = env.state.loaded.read().await.clone().unwrap();
        assert_eq!(loaded.handle.id, old.handle.id);
        assert_eq!(env.state.scheduler.reservations().len(), 1);

        let _ = std::fs::remove_file(draft_path);
        env.cleanup();
    }

    #[tokio::test]
    async fn legacy_tokenizer_hash_is_rejected_before_unload() {
        let env = TestEnv::with_model(temp_tokenizer_gguf("target", &["a", "b", "c"]));
        let old = env.load().await;
        let draft_path = temp_tokenizer_gguf("draft", &["a", "b", "c"]);
        let draft = env.state.models.import_gguf(&draft_path).unwrap();

        // A legacy row has no `v1:` prefix. It is not comparable to a
        // versioned draft hash, even when the token lists are equal.
        let mut legacy = env.record.tokenizer.clone().expect("a tokenizer");
        legacy.tokenizer_hash = "plainhex".into();
        env.state
            .models
            .set_artifact_tokenizer(
                &format!("sha256:{}", env.record.sha256),
                Some(&legacy),
            )
            .unwrap();

        let error = load_speculative_fails(&env, draft_plan(&draft)).await;
        assert_eq!(error.code, "tokenizer_incompatible");
        assert_eq!(
            error.details["reason"].as_str(),
            Some("tokenizer_hash_version_unsupported")
        );
        let loaded = env.state.loaded.read().await.clone().unwrap();
        assert_eq!(loaded.handle.id, old.handle.id);
        assert_eq!(env.state.scheduler.reservations().len(), 1);

        let _ = std::fs::remove_file(draft_path);
        env.cleanup();
    }

    #[tokio::test]
    async fn draft_load_failure_restores_the_old_model() {
        let env = TestEnv::with_model(temp_tokenizer_gguf("target", &["a", "b", "c"]));
        let first = env.load().await;
        let draft_path = temp_tokenizer_gguf("draft", &["a", "b", "c"]);
        let draft = env.state.models.import_gguf(&draft_path).unwrap();
        env.backend.fail_draft.store(true, Ordering::SeqCst);

        let error = load_speculative_fails(&env, draft_plan(&draft)).await;
        assert_eq!(error.code, "test_draft_failure");
        assert!(!error.details.contains_key("restore_failed"));

        let restored = env
            .state
            .loaded
            .read()
            .await
            .clone()
            .expect("the old model must be restored");
        assert_eq!(restored.record.id, env.record.id);
        assert_eq!(restored.plan.claim, first.plan.claim);
        let reservations = env.state.scheduler.reservations();
        assert_eq!(reservations.len(), 1, "only the restored model may hold a claim");
        assert_eq!(reservations[0].id, restored.reservation_id);
        assert!(env
            .backend
            .events()
            .contains(&"draft_load_failed".to_string()));

        let _ = std::fs::remove_file(draft_path);
        env.cleanup();
    }

    #[tokio::test]
    async fn draft_without_kv_metadata_is_rejected_before_admission() {
        let env = TestEnv::with_model(temp_tokenizer_gguf("target", &["a", "b", "c"]));
        let old = env.load().await;
        let draft_path = temp_tokenizer_gguf_without_kv("draft-no-kv", &["a", "b", "c"]);
        let draft = env.state.models.import_gguf(&draft_path).unwrap();
        assert!(
            draft.tokenizer.is_some(),
            "the fixture must carry a tokenizer identity"
        );
        assert!(draft.block_count.is_none());

        let error = load_speculative_fails(&env, draft_plan(&draft)).await;
        assert_eq!(error.code, "draft_kv_metadata_missing");
        assert_eq!(
            error.details["error_kind"].as_str(),
            Some("draft_kv_metadata_missing")
        );
        assert!(error.details["outcome_id"].as_i64().is_some());

        let loaded = env.state.loaded.read().await.clone().unwrap();
        assert_eq!(loaded.handle.id, old.handle.id);
        assert_eq!(env.state.scheduler.reservations().len(), 1);
        let outcomes = env.state.models.list_plan_outcomes(10).unwrap();
        assert!(outcomes.iter().any(|row| {
            row.error_kind.as_deref() == Some("draft_kv_metadata_missing")
                && row.stage == "admission"
                && row.draft_artifact_sha256.as_deref() == Some(draft.sha256.as_str())
        }));

        let _ = std::fs::remove_file(draft_path);
        env.cleanup();
    }

    #[tokio::test]
    async fn draft_without_kv_metadata_takes_no_reservation_when_empty() {
        let env = TestEnv::with_model(temp_tokenizer_gguf("target", &["a", "b", "c"]));
        let draft_path = temp_tokenizer_gguf_without_kv("draft-no-kv", &["a", "b", "c"]);
        let draft = env.state.models.import_gguf(&draft_path).unwrap();

        let error = load_speculative_fails(&env, draft_plan(&draft)).await;
        assert_eq!(error.code, "draft_kv_metadata_missing");
        assert!(env.state.loaded.read().await.is_none());
        assert!(
            env.state.scheduler.reservations().is_empty(),
            "a rejected draft must take no reservation"
        );
        let outcomes = env.state.models.list_plan_outcomes(10).unwrap();
        let row = outcomes
            .iter()
            .find(|row| row.stage == "admission")
            .expect("the rejection outcome");
        assert_eq!(row.status, "rejected");
        assert_eq!(
            row.error_kind.as_deref(),
            Some("draft_kv_metadata_missing")
        );
        assert_eq!(
            row.draft_artifact_sha256.as_deref(),
            Some(draft.sha256.as_str())
        );

        let _ = std::fs::remove_file(draft_path);
        env.cleanup();
    }

    #[tokio::test]
    async fn changed_draft_bytes_refuse_the_whole_restore() {
        let env = TestEnv::with_model(temp_tokenizer_gguf("target", &["a", "b", "c"]));
        let old_draft_path = temp_tokenizer_gguf("draft-a", &["a", "b", "c"]);
        let old_draft = env.state.models.import_gguf(&old_draft_path).unwrap();
        let old = env
            .state
            .load_model_with_speculative(
                env.record.clone(),
                Profile::Balanced,
                None,
                false,
                Some(draft_plan(&old_draft)),
            )
            .await
            .unwrap();
        assert!(old.draft_handle.is_some());

        // Change the old draft bytes after the model is loaded. The target is
        // unchanged, but a speculative restore must be all or nothing.
        let mut file = std::fs::OpenOptions::new()
            .append(true)
            .open(&old_draft_path)
            .unwrap();
        file.write_all(b"changed").unwrap();
        file.sync_all().unwrap();
        drop(file);

        let new_draft_path = temp_tokenizer_gguf("draft-b", &["a", "b", "c"]);
        let new_draft = env.state.models.import_gguf(&new_draft_path).unwrap();
        env.backend.fail_next.store(true, Ordering::SeqCst);
        let error = load_speculative_fails(&env, draft_plan(&new_draft)).await;
        assert_eq!(error.code, "test_load_failure");
        assert_eq!(error.details["restore_failed"], true);
        let reason = error.details["restore_reason"]
            .as_str()
            .unwrap_or_default();
        assert!(
            reason.contains("draft"),
            "the restore reason must name the draft: {reason}"
        );

        assert!(
            env.state.loaded.read().await.is_none(),
            "the target must not be marked loaded without its draft"
        );
        assert!(
            env.state.scheduler.reservations().is_empty(),
            "no claim may remain for unverified draft bytes"
        );

        let outcomes = env.state.models.list_plan_outcomes(20).unwrap();
        let restore = outcomes
            .iter()
            .find(|row| row.error_kind.as_deref() == Some("draft_restore_failed"))
            .expect("the refused restore must be recorded");
        assert_eq!(restore.status, "failed");
        assert_eq!(
            restore.error_kind.as_deref(),
            Some("draft_restore_failed")
        );
        assert_eq!(
            restore.draft_artifact_sha256.as_deref(),
            Some(old_draft.sha256.as_str())
        );
        assert_eq!(
            restore.target_artifact_sha256.as_deref(),
            Some(env.record.sha256.as_str())
        );

        let _ = std::fs::remove_file(old_draft_path);
        let _ = std::fs::remove_file(new_draft_path);
        env.cleanup();
    }

    #[tokio::test]
    async fn target_load_failure_after_the_draft_restores_the_old_model() {
        let env = TestEnv::with_model(temp_tokenizer_gguf("target", &["a", "b", "c"]));
        let first = env.load().await;
        let draft_path = temp_tokenizer_gguf("draft", &["a", "b", "c"]);
        let draft = env.state.models.import_gguf(&draft_path).unwrap();
        env.backend.fail_next.store(true, Ordering::SeqCst);

        let error = load_speculative_fails(&env, draft_plan(&draft)).await;
        assert_eq!(error.code, "test_load_failure");
        let restored = env
            .state
            .loaded
            .read()
            .await
            .clone()
            .expect("the old model must be restored");
        assert_eq!(restored.record.id, env.record.id);
        assert_eq!(restored.plan.claim, first.plan.claim);
        assert!(restored.draft_handle.is_none());
        let reservations = env.state.scheduler.reservations();
        assert_eq!(reservations.len(), 1);
        assert_eq!(reservations[0].id, restored.reservation_id);

        let events = env.backend.events();
        assert!(events.contains(&"draft_load_ok".to_string()));
        assert!(events.contains(&"load_failed".to_string()));
        // The failed draft must be unloaded before the old model is restored.
        assert!(events.iter().filter(|event| *event == "unload").count() >= 2);

        let _ = std::fs::remove_file(draft_path);
        env.cleanup();
    }

    #[tokio::test]
    async fn changed_bytes_are_not_restored() {
        let env = TestEnv::new();
        let first = env.load().await;

        env.backend.fail_next.store(true, Ordering::SeqCst);
        env.backend.change_file_on_failure(env.model_path.clone());
        let error = env.load_fails().await;
        assert_eq!(error.code, "test_load_failure");
        assert_eq!(error.details["restore_failed"], true);
        assert!(error.details["restore_reason"]
            .as_str()
            .unwrap_or_default()
            .contains("changed"));
        assert_eq!(
            env.backend.events(),
            vec!["load_ok", "unload", "load_failed", "file_changed"],
            "the restore must not call the backend after the file changed"
        );

        assert!(
            env.state.loaded.read().await.is_none(),
            "the restore must not load unverified bytes"
        );
        assert!(
            env.state.scheduler.reservations().is_empty(),
            "a refused restore must not keep a reservation"
        );

        let events = env.state.models.list_restore_events(10).unwrap();
        assert_eq!(events.len(), 1, "the failed restore must be recorded");
        assert_eq!(events[0].old_artifact_id, format!("sha256:{}", env.record.sha256));
        assert_eq!(events[0].expected_sha256, env.record.sha256);
        assert!(
            events[0].actual_sha256.as_deref() != Some(env.record.sha256.as_str()),
            "the event must show different actual bytes"
        );
        assert_eq!(events[0].ledger_state, "empty");
        assert!(events[0].reason.contains("changed"));

        let outcomes = env.state.models.list_plan_outcomes(20).unwrap();
        let restore = outcomes
            .iter()
            .find(|outcome| outcome.error_kind.as_deref() == Some("restore_failed"))
            .expect("the failed restore must be in plan outcomes");
        assert_eq!(restore.moe_plan_id, first.moe_plan_id);
        assert_eq!(restore.moe_cap_reason.as_deref(), Some("disabled"));

        env.cleanup();
    }

    #[tokio::test]
    async fn moe_plan_is_disabled_when_the_backend_declares_no_control() {
        let env = TestEnv::with_model(temp_moe_gguf());
        for layer in 0..env.record.moe_layer_count.unwrap() {
            env.state
                .record_expert_route(&env.record.sha256, layer, &[1, 2]);
        }
        env.backend.set_moe_capability(false);

        let loaded = env.load().await;
        assert_eq!(loaded.moe_plan.mode, ExpertCacheMode::Disabled);
        assert_eq!(
            loaded.moe_plan.budget_cap,
            ExpertCacheBudgetCap::BackendUnsupported
        );
        assert_eq!(loaded.plan.claim.expert_cache_bytes, 0);
        assert!(loaded.plan.claim.ram_bytes > 0);

        let config = env
            .backend
            .last_config
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clone()
            .expect("the backend must receive a load config");
        assert!(
            config.extra.get("newton.moe_plan").is_none(),
            "a backend without the capability must not receive the key"
        );

        let plans = env.state.models.list_moe_plans(10).unwrap();
        assert_eq!(plans.len(), 1);
        assert_eq!(plans[0].cap, "backend_unsupported");
        assert_eq!(plans[0].enforcement, "none");
        assert_eq!(plans[0].ledger_expert_cache_bytes, 0);
        assert!(!plans[0].sent_to_backend);

        env.cleanup();
    }

    #[tokio::test]
    async fn disabled_moe_plan_is_not_sent_even_with_backend_control() {
        let env = TestEnv::with_model(temp_moe_gguf());

        let loaded = env.load().await;
        assert_eq!(loaded.moe_plan.mode, ExpertCacheMode::Disabled);
        assert_eq!(loaded.moe_plan.budget_cap, ExpertCacheBudgetCap::NoHistory);

        let config = env
            .backend
            .last_config
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clone()
            .expect("the backend must receive a load config");
        assert!(
            config.extra.get("newton.moe_plan").is_none(),
            "a disabled plan is local telemetry and must not be sent"
        );

        let plans = env.state.models.list_moe_plans(10).unwrap();
        assert_eq!(plans.len(), 1);
        assert_eq!(plans[0].cap, "no_history");
        assert_eq!(plans[0].enforcement, "none");
        assert_eq!(plans[0].ledger_expert_cache_bytes, 0);
        assert!(!plans[0].sent_to_backend);

        env.cleanup();
    }

    #[tokio::test]
    async fn moe_plan_without_enforceable_accounting_is_advisory() {
        let env = TestEnv::with_model(temp_moe_gguf());
        for layer in 0..env.record.moe_layer_count.unwrap() {
            env.state
                .record_expert_route(&env.record.sha256, layer, &[1, 2]);
        }
        env.backend.set_moe_accounting(false);

        let loaded = env.load().await;
        assert_eq!(loaded.moe_plan.mode, ExpertCacheMode::GlobalHot);
        assert_eq!(
            loaded.moe_plan.enforcement,
            ExpertCacheEnforcement::Advisory
        );
        assert_eq!(
            loaded.plan.claim.expert_cache_bytes, 0,
            "an advisory plan must reserve zero ledger bytes"
        );
        assert!(loaded.moe_plan.budget.vram_bytes > 0);

        let plans = env.state.models.list_moe_plans(10).unwrap();
        assert_eq!(plans.len(), 1);
        assert_eq!(plans[0].enforcement, "advisory");
        assert_eq!(plans[0].ledger_expert_cache_bytes, 0);
        assert!(plans[0].sent_to_backend);

        let config = env
            .backend
            .last_config
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clone()
            .expect("the backend must receive a load config");
        let sent = config
            .extra
            .get("newton.moe_plan")
            .expect("an advisory plan must reach a backend that declares control");
        assert_eq!(sent["mode"], "global_hot");
        assert_eq!(sent["enforcement"], "advisory");

        env.cleanup();
    }

    #[tokio::test]
    async fn load_rejects_a_variant_from_another_model_before_admission() {
        use newton_core::ModelVariant;

        let env = TestEnv::new();
        let second_path = temp_gguf();
        std::fs::OpenOptions::new()
            .append(true)
            .open(&second_path)
            .unwrap()
            .write_all(b"second model")
            .unwrap();
        let second = env.state.models.import_gguf(&second_path).unwrap();
        assert_ne!(second.id, env.record.id);
        let variant = env
            .state
            .models
            .register_variant(second.id, &second_path, &ModelVariant::Abliterated)
            .unwrap();

        let error = match env
            .state
            .load_model(
                env.record.clone(),
                Profile::Balanced,
                Some(variant.id),
                false,
            )
            .await
        {
            Ok(_) => panic!("a foreign variant must not load"),
            Err(error) => error,
        };
        assert_eq!(error.code, "variant_model_mismatch");
        assert!(
            env.backend.events().is_empty(),
            "the backend must not be called for a foreign variant"
        );
        assert!(
            env.state.scheduler.reservations().is_empty(),
            "a foreign variant must fail before admission creates a claim"
        );
        let outcomes = env.state.models.list_plan_outcomes(10).unwrap();
        assert_eq!(outcomes.len(), 1);
        assert_eq!(outcomes[0].stage, "verification");
        assert_eq!(outcomes[0].variant_id, None);
        assert_eq!(
            outcomes[0].artifact_id, None,
            "a failure before resolution must not guess an artifact"
        );
        assert_eq!(outcomes[0].expected_sha256, None);

        let _ = std::fs::remove_file(&second_path);
        env.cleanup();
    }

    #[tokio::test]
    async fn moe_plan_uses_headroom_and_history_and_records_the_cap() {
        let env = TestEnv::with_model(temp_moe_gguf());
        assert_eq!(env.record.expert_count, Some(8));
        assert_eq!(env.record.expert_used_count, Some(2));
        assert_eq!(env.record.moe_layer_count, Some(2));
        assert_eq!(env.record.expert_bytes_min, Some(192));
        assert_eq!(env.record.expert_bytes_max, Some(192));

        for layer in 0..env.record.moe_layer_count.unwrap() {
            env.state
                .record_expert_route(&env.record.sha256, layer, &[1, 2]);
        }

        let loaded = env.load().await;
        assert_eq!(loaded.moe_plan.mode, ExpertCacheMode::GlobalHot);
        assert_eq!(
            loaded.moe_plan.budget_cap,
            ExpertCacheBudgetCap::TotalExpertBytes
        );
        assert_eq!(loaded.moe_plan.budget.vram_bytes, 2304);
        assert_eq!(
            loaded.moe_plan.enforcement,
            ExpertCacheEnforcement::LedgerReserved
        );
        assert_eq!(loaded.plan.claim.expert_cache_bytes, 2304);

        let config = env
            .backend
            .last_config
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clone()
            .expect("the backend must receive a load config");
        let sent_plan = config
            .extra
            .get("newton.moe_plan")
            .expect("an active plan must be sent to the backend");
        assert_eq!(sent_plan["mode"], "global_hot");
        assert_eq!(sent_plan["budget_cap"], "total_expert_bytes");
        assert_eq!(sent_plan["enforcement"], "ledger_reserved");

        let plans = env.state.models.list_moe_plans(10).unwrap();
        assert_eq!(plans.len(), 1);
        assert_eq!(plans[0].mode, "global_hot");
        assert_eq!(plans[0].cap, "total_expert_bytes");
        assert!(plans[0].sent_to_backend);
        assert_eq!(plans[0].enforcement, "ledger_reserved");
        assert_eq!(plans[0].ledger_expert_cache_bytes, 2304);
        assert_eq!(plans[0].budget_vram_bytes, 2304);
        assert!(plans[0].approved_vram_bytes > 0);

        let reservations = env.state.scheduler.reservations();
        assert_eq!(reservations.len(), 1);
        assert_eq!(reservations[0].claim.expert_cache_bytes, 2304);
        env.state.unload().await.unwrap();
        assert!(env.state.scheduler.reservations().is_empty());

        env.cleanup();
    }

    #[tokio::test]
    async fn failed_swap_restores_the_reserved_expert_cache() {
        let env = TestEnv::with_model(temp_moe_gguf());
        for layer in 0..env.record.moe_layer_count.unwrap() {
            env.state
                .record_expert_route(&env.record.sha256, layer, &[1, 2]);
        }
        let first = env.load().await;
        assert_eq!(first.plan.claim.expert_cache_bytes, 2304);

        env.backend.fail_next.store(true, Ordering::SeqCst);
        env.load_fails().await;

        let restored = env
            .state
            .loaded
            .read()
            .await
            .clone()
            .expect("the MoE model must be restored");
        assert_eq!(restored.plan.claim.expert_cache_bytes, 2304);
        assert_eq!(restored.moe_plan_id, first.moe_plan_id);
        let reservations = env.state.scheduler.reservations();
        assert_eq!(reservations.len(), 1);
        assert_eq!(reservations[0].claim.expert_cache_bytes, 2304);
        assert_eq!(
            env.state.models.list_moe_plans(10).unwrap().len(),
            1,
            "a failed load must not record a second MoE plan"
        );

        env.cleanup();
    }

    #[tokio::test]
    async fn strict_hash_mismatch_records_one_artifact_outcome() {
        let env = TestEnv::new();
        let mut file = std::fs::OpenOptions::new()
            .append(true)
            .open(&env.model_path)
            .unwrap();
        file.write_all(b"x").unwrap();
        drop(file);

        let error = match env
            .state
            .load_model(env.record.clone(), Profile::Balanced, None, true)
            .await
        {
            Ok(_) => panic!("the changed bytes must fail strict verification"),
            Err(error) => error,
        };
        assert_eq!(error.code, "artifact_mismatch");
        assert_eq!(error.status, axum::http::StatusCode::CONFLICT);
        assert_eq!(
            error.details["expected_sha256"],
            env.record.sha256,
            "the 409 must carry the registered hash"
        );
        assert_ne!(
            error.details["actual_sha256"],
            env.record.sha256,
            "the 409 must carry the bytes that were found"
        );

        let outcomes = env.state.models.list_plan_outcomes(10).unwrap();
        assert_eq!(outcomes.len(), 1, "verification must write one outcome");
        let outcome = &outcomes[0];
        assert_eq!(outcome.status, "failed");
        assert_eq!(outcome.stage, "verification");
        assert_eq!(outcome.error_kind.as_deref(), Some("artifact_mismatch"));
        assert_eq!(outcome.expected_sha256.as_deref(), Some(env.record.sha256.as_str()));
        assert!(outcome.actual_sha256.is_some());
        assert!(
            env.state.scheduler.reservations().is_empty(),
            "a verification failure must not keep a reservation"
        );

        env.cleanup();
    }

    #[tokio::test]
    async fn backend_oom_is_classified_at_backend_load() {
        let env = TestEnv::new();
        env.backend.fail_next.store(true, Ordering::SeqCst);
        env.backend.set_fail_oom(true);

        let error = env.load_fails().await;
        assert_eq!(error.code, "out_of_memory");

        let outcomes = env.state.models.list_plan_outcomes(10).unwrap();
        assert_eq!(outcomes.len(), 1, "the load failure must write one outcome");
        let outcome = &outcomes[0];
        assert_eq!(outcome.status, "failed");
        assert_eq!(
            outcome.stage, "backend_load",
            "backend allocation is not an admission rejection"
        );
        assert_eq!(outcome.error_kind.as_deref(), Some("out_of_memory"));
        assert!(env.state.scheduler.reservations().is_empty());

        env.cleanup();
    }

    #[tokio::test]
    async fn scheduler_oom_is_classified_at_admission() {
        // No fit exists after headroom, and the probe reports it fresh: the
        // decision reads the probe, never the startup snapshot. The failure
        // is an admission rejection, not a backend allocation failure.
        let probe: HardwareProbe = Arc::new(move || {
            let mut hardware = test_hardware();
            hardware.memory.available_bytes = 0;
            hardware.memory.total_bytes = 0;
            hardware.gpus[0].vram_free_bytes = Some(0);
            hardware.gpus[0].vram_total_bytes = Some(0);
            Box::pin(async move { Ok(hardware) })
        });
        let env = TestEnv::with_probe(probe);

        let error = env.load_fails().await;
        assert!(
            matches!(
                error.code.as_str(),
                "insufficient_vram" | "insufficient_ram" | "insufficient_resources"
            ),
            "unexpected scheduler error: {}",
            error.code
        );

        let outcomes = env.state.models.list_plan_outcomes(10).unwrap();
        assert_eq!(outcomes.len(), 1, "admission must write one outcome");
        let outcome = &outcomes[0];
        assert_eq!(outcome.status, "rejected");
        assert_eq!(outcome.stage, "admission");
        assert_eq!(outcome.outcome, "rejected");
        assert_eq!(outcome.error_kind.as_deref(), Some("claim_out_of_memory"));
        assert_eq!(outcome.cancel_reason, None);
        assert_eq!(outcome.finish_reason, None);
        assert!(env.state.scheduler.reservations().is_empty());

        env.cleanup();
    }

    #[tokio::test]
    async fn dropped_load_attempt_is_cancelled_not_backend_exited() {
        let env = TestEnv::new();
        let mut attempt = LoadAttempt::start(env.state.models.clone(), &env.record, None).unwrap();
        attempt.set_stage(OutcomeStage::BackendLoad);
        drop(attempt);

        let outcomes = env.state.models.list_plan_outcomes(10).unwrap();
        assert_eq!(outcomes.len(), 1);
        let outcome = &outcomes[0];
        assert_eq!(outcome.status, "cancelled");
        assert_eq!(outcome.stage, "backend_load");
        assert_eq!(outcome.error_kind, None);
        assert_eq!(outcome.cancel_reason.as_deref(), Some("client_disconnect"));
        assert_ne!(outcome.error_kind.as_deref(), Some("backend_exited"));

        env.cleanup();
    }

    #[tokio::test]
    async fn resolved_variant_hash_reaches_outcome_and_moe_plan() {
        use newton_core::ModelVariant;

        let env = TestEnv::new();
        let variant_path = temp_gguf();
        std::fs::OpenOptions::new()
            .append(true)
            .open(&variant_path)
            .unwrap()
            .write_all(b"variant bytes")
            .unwrap();
        let variant = env
            .state
            .models
            .register_variant(env.record.id, &variant_path, &ModelVariant::Abliterated)
            .unwrap();
        let artifact = variant.artifact.clone().expect("variant artifact");

        let loaded = env
            .state
            .load_model(
                env.record.clone(),
                Profile::Balanced,
                Some(variant.id.clone()),
                true,
            )
            .await
            .unwrap();
        assert_eq!(loaded.artifact_id, artifact.id);
        assert_eq!(loaded.record.sha256, artifact.sha256);
        assert_eq!(loaded.variant_id.as_deref(), Some(variant.id.as_str()));

        let outcomes = env.state.models.list_plan_outcomes(10).unwrap();
        assert_eq!(outcomes.len(), 1);
        let outcome = &outcomes[0];
        assert_eq!(outcome.stage, "active");
        assert_eq!(outcome.model_id, Some(env.record.id));
        assert_eq!(outcome.variant_id.as_deref(), Some(variant.id.as_str()));
        assert_eq!(outcome.artifact_id.as_deref(), Some(artifact.id.as_str()));
        assert_eq!(
            outcome.expected_sha256.as_deref(),
            Some(artifact.sha256.as_str())
        );

        let plans = env.state.models.list_moe_plans(10).unwrap();
        assert_eq!(plans.len(), 1);
        assert_eq!(plans[0].model_id, env.record.id);
        assert_eq!(plans[0].variant_id.as_deref(), Some(variant.id.as_str()));
        assert_eq!(plans[0].artifact_id, artifact.id);
        assert_eq!(loaded.moe_plan_id, Some(plans[0].id));

        let reservations = env.state.scheduler.reservations();
        assert_eq!(reservations.len(), 1);
        assert_eq!(reservations[0].model_id, env.record.id);
        assert_eq!(
            reservations[0].variant_id.as_deref(),
            Some(variant.id.as_str())
        );
        assert_eq!(loaded.plan.variant_id.as_deref(), Some(variant.id.as_str()));

        // The resolved variant is also the restore target after a failed swap.
        env.backend.fail_next.store(true, Ordering::SeqCst);
        env.load_fails().await;
        let restored = env
            .state
            .loaded
            .read()
            .await
            .clone()
            .expect("the variant must be restored");
        assert_eq!(restored.artifact_id, artifact.id);
        assert_eq!(restored.record.sha256, artifact.sha256);
        assert_eq!(restored.variant_id.as_deref(), Some(variant.id.as_str()));
        assert_eq!(
            restored.plan.variant_id.as_deref(),
            Some(variant.id.as_str())
        );
        let reservations = env.state.scheduler.reservations();
        assert_eq!(reservations.len(), 1);
        assert_eq!(
            reservations[0].variant_id.as_deref(),
            Some(variant.id.as_str())
        );

        let _ = std::fs::remove_file(variant_path);
        env.cleanup();
    }

    #[tokio::test]
    async fn failed_variant_restore_records_model_and_variant() {
        use newton_core::ModelVariant;

        let env = TestEnv::new();
        let variant_path = temp_gguf();
        std::fs::OpenOptions::new()
            .append(true)
            .open(&variant_path)
            .unwrap()
            .write_all(b"variant bytes")
            .unwrap();
        let variant = env
            .state
            .models
            .register_variant(env.record.id, &variant_path, &ModelVariant::Abliterated)
            .unwrap();
        env.state
            .load_model(
                env.record.clone(),
                Profile::Balanced,
                Some(variant.id.clone()),
                true,
            )
            .await
            .unwrap();

        env.backend.fail_next.store(true, Ordering::SeqCst);
        env.backend
            .change_file_on_failure(variant_path.clone());
        let error = env.load_fails().await;
        assert_eq!(error.code, "test_load_failure");
        assert_eq!(error.details["restore_failed"], true);

        let events = env.state.models.list_restore_events(10).unwrap();
        assert_eq!(events.len(), 1);
        assert_eq!(events[0].model_id, Some(env.record.id));
        assert_eq!(events[0].variant_id.as_deref(), Some(variant.id.as_str()));

        let outcomes = env.state.models.list_plan_outcomes(20).unwrap();
        let restore = outcomes
            .iter()
            .find(|outcome| outcome.error_kind.as_deref() == Some("restore_failed"))
            .expect("the failed restore must be in plan outcomes");
        assert_eq!(restore.model_id, Some(env.record.id));
        assert_eq!(restore.variant_id.as_deref(), Some(variant.id.as_str()));

        let _ = std::fs::remove_file(variant_path);
        env.cleanup();
    }
}
