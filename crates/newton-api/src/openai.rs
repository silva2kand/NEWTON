use std::collections::HashMap;
use std::convert::Infallible;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use axum::extract::State;
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::Json;
use newton_core::{
    resolve_binding, BackendError, BackendFailure, Capability, ChatMessage, DraftCounters,
    FinishReason, GenerationEvent, GenerationRequest, MetricSource, ModelProfile, Role,
    RuntimeResourceDelta,
};
use newton_models::{
    ModelRecord, OutcomeStage, OutcomeStatus, PeakMeasurementSource, PlanErrorKind,
    PlanOutcomeFinish, PlanOutcomeStart, Profile, RunRecordInput,
};
use serde::Deserialize;
use serde_json::{json, Value};
use tokio_util::sync::CancellationToken;

use crate::error::ApiError;
use crate::state::{AppState, LoadedModel};
use crate::terminal::{CancelOrigin, TerminalResolver, TerminalRow, TerminalSignal};

#[derive(Debug, Deserialize)]
pub struct ChatRequest {
    #[serde(default)]
    pub model: Option<String>,
    pub messages: Vec<ChatMessage>,
    #[serde(default)]
    pub stream: bool,
    #[serde(default)]
    pub temperature: Option<f32>,
    #[serde(default)]
    pub top_p: Option<f32>,
    #[serde(default)]
    pub max_tokens: Option<u32>,
    #[serde(default)]
    pub stop: Option<StopField>,
    #[serde(default)]
    pub profile_id: Option<String>,
    #[serde(default)]
    pub virtual_model_id: Option<String>,
    #[serde(default)]
    pub capability: Option<Capability>,
    /// Tool schemas, passed to the engine unchanged.
    #[serde(default)]
    pub tools: Vec<Value>,
    #[serde(default)]
    pub tool_choice: Option<Value>,
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
pub enum StopField {
    One(String),
    Many(Vec<String>),
}

impl StopField {
    fn into_vec(self) -> Vec<String> {
        match self {
            Self::One(value) => vec![value],
            Self::Many(values) => values,
        }
    }
}

pub async fn list_models(
    State(state): State<Arc<AppState>>,
) -> Result<Json<Value>, ApiError> {
    let models = state.models.list()?;
    let bindings = state.models.model_id_bindings()?;
    let labels = model_id_labels(&models, &bindings);
    let loaded = state.loaded.read().await.clone();
    let loaded_id = loaded.as_ref().map(|loaded| loaded.record.id);

    // The response is the OpenAI shape and nothing else: {object, data}.
    // Archived models are out of it entirely; they answer under
    // /v1/newton/models/archived with the verdict the person archived them
    // under, so a strict client SDK never meets a key it did not expect.
    // An archived model that is still loaded keeps its id in `data` until
    // it unloads, flagged `archived: true`: mid-stream retries resolve
    // instead of dying with model_not_found. Archive is retirement, not
    // termination.
    let data: Vec<Value> = models
        .iter()
        .filter(|model| !model.archived || loaded_id == Some(model.id))
        .map(|model| {
            json!({
                "id": public_model_id(model, &labels),
                "object": "model",
                "created": model.imported_at,
                "owned_by": "newton",
                "loaded": loaded_id == Some(model.id),
                "archived": model.archived,
                // Three numbers, because one is not enough to size a prompt:
                // what the model was trained for, what the loaded plan serves,
                // and what the machine can plan on demand.
                "context_trained": model.context_length,
                "context_served": loaded
                    .as_ref()
                    .filter(|loaded| loaded.record.id == model.id)
                    .map(|loaded| loaded.plan.context_tokens),
                "context_max_fitting": state.max_fitting_context(model),
            })
        })
        .collect();

    Ok(Json(json!({
        "object": "list",
        "data": data,
    })))
}

/// `GET /v1/models/{id}`: the single-model OpenAI shape. A client that
/// probes it to decide "is this a model server, and does it know my model?"
/// must not get a 404 for a model Newton has loaded; llama.cpp does not serve
/// this route, so Newton answering it is what lets an OpenAI client tell the
/// two apart without guessing.
pub async fn retrieve_model(
    State(state): State<Arc<AppState>>,
    axum::extract::Path(id): axum::extract::Path<String>,
) -> Result<Json<Value>, ApiError> {
    let models = state.models.list()?;
    let bindings = state.models.model_id_bindings()?;
    let labels = model_id_labels(&models, &bindings);
    let loaded_id = state
        .loaded
        .read()
        .await
        .as_ref()
        .map(|loaded| loaded.record.id);
    let model = models
        .iter()
        .find(|model| public_model_id(model, &labels) == id)
        .ok_or_else(|| {
            ApiError::new(
                axum::http::StatusCode::NOT_FOUND,
                "model_not_found",
                format!("no model '{id}' is registered on this server"),
            )
        })?;
    Ok(Json(json!({
        "id": public_model_id(model, &labels),
        "object": "model",
        "created": model.imported_at,
        "owned_by": "newton",
        "loaded": loaded_id == Some(model.id),
        "archived": model.archived,
    })))
}

/// The archived models, off the OpenAI path: id, the typed verdict, and the
/// quant facts a future "would it fit now?" question needs.
pub async fn archived_models(
    State(state): State<Arc<AppState>>,
) -> Result<Json<Value>, ApiError> {
    let models = state.models.list()?;
    let bindings = state.models.model_id_bindings()?;
    let labels = model_id_labels(&models, &bindings);
    let loaded_id = state
        .loaded
        .read()
        .await
        .as_ref()
        .map(|loaded| loaded.record.id);
    let data: Vec<Value> = models
        .iter()
        .filter(|model| model.archived)
        .map(|model| {
            let reason = state.models.archive_reason(model.id).ok().flatten();
            let archived_because = match &reason {
                Some(reason) => serde_json::to_value(reason).ok(),
                None => None,
            };
            json!({
                "id": public_model_id(model, &labels),
                "object": "model",
                "created": model.imported_at,
                "owned_by": "newton",
                "archived": true,
                "archived_because": archived_because,
                "quantization": model.quantization,
                "size_bytes": model.size_bytes,
                "loaded": loaded_id == Some(model.id),
            })
        })
        .collect();

    Ok(Json(json!({
        "object": "list",
        "data": data,
    })))
}

/// The OpenAI model id for every model. The id names the artifact, never the
/// row: a unique name stands alone; a name shared by several artifacts takes
/// the quant (`name@IQ2_XS`) when the quant distinguishes them, and the short
/// SHA (`name@IQ2_XS#c64444d6`) when it does not. Row numbers are forbidden
/// here: a re-import shifts them and silently repoints every cached id.
fn model_id_labels(
    models: &[ModelRecord],
    bindings: &HashMap<String, (i64, String, bool)>,
) -> HashMap<i64, String> {
    let mut groups: HashMap<&str, Vec<&ModelRecord>> = HashMap::new();
    for model in models {
        groups.entry(model.name.as_str()).or_default().push(model);
    }
    let mut labels = HashMap::with_capacity(models.len());
    for (name, group) in groups {
        // The frozen binding: the artifact that first answered under the
        // bare name keeps it, through archives and new quants. A tombstoned
        // or deleted binding frees nothing " the bare id resolves to the
        // original artifact or says `model_removed`; it never falls to the
        // next quant.
        let frozen = bindings.get(name).and_then(|(id, sha, tombstoned)| {
            (!*tombstoned
                && group.iter().any(|model| model.id == *id && model.sha256 == *sha))
            .then_some(*id)
        });
        let others: Vec<&&ModelRecord> = group
            .iter()
            .filter(|model| Some(model.id) != frozen)
            .collect();
        let mut quant_counts: HashMap<&str, usize> = HashMap::new();
        for model in &others {
            if let Some(quant) = &model.quantization {
                *quant_counts.entry(quant.as_str()).or_insert(0) += 1;
            }
        }
        for model in group {
            if frozen == Some(model.id) {
                labels.insert(model.id, name.to_string());
                continue;
            }
            let label = match model.quantization.as_deref() {
                Some(quant) if quant_counts.get(quant).copied().unwrap_or(0) == 1 => {
                    format!("{name}@{quant}")
                }
                Some(quant) => format!("{name}@{quant}#{}", short_sha(&model.sha256)),
                None => format!("{name}#{}", short_sha(&model.sha256)),
            };
            labels.insert(model.id, label);
        }
    }
    labels
}

fn short_sha(sha256: &str) -> &str {
    &sha256[..sha256.len().min(8)]
}

/// The id a client sees and sends back. A duplicate name gets its registry
/// id, so both Qwen4 artifacts appear in a model picker.
fn public_model_id(model: &ModelRecord, labels: &HashMap<i64, String>) -> String {
    labels
        .get(&model.id)
        .cloned()
        .unwrap_or_else(|| model.name.clone())
}

/// A cheap, conservative token estimate. Newton has no tokenizer for the
/// model, so count characters. English is about 4 characters per token; use 3
/// so a large prompt grows the context instead of failing.
fn estimated_prompt_tokens(messages: &[ChatMessage]) -> u32 {
    let characters: usize = messages
        .iter()
        .map(|message| message.content.chars().count())
        .sum();
    estimate_tokens(characters, messages.len() * 8)
}

/// Tool schemas are prompt, not metadata: the engine reads them out of the
/// same context the messages occupy. An agent framework ships tens of
/// thousands of characters of them, so counting only the messages let a
/// 23,785-token request look like a short one, skip the grow, and be refused
/// by the engine at the loaded 8,192.
fn tools_prompt_tokens(tools: &[Value]) -> u32 {
    let characters: usize = tools
        .iter()
        .map(|tool| match serde_json::to_string(tool) {
            Ok(text) => text.chars().count(),
            // A schema that will not serialize is not free either; charge the
            // request the default reserve rather than nothing.
            Err(_) => DEFAULT_REPLY_BUDGET_TOKENS as usize,
        })
        .sum();
    estimate_tokens(characters, tools.len() * 8)
}

fn estimate_tokens(characters: usize, overhead: usize) -> u32 {
    let estimate = characters / 3 + overhead;
    estimate.min(u32::MAX as usize) as u32
}

/// Pick a placement profile that covers the prompt. The balanced profile stops
/// at 8192 tokens; performance goes to 32768 and may move a few layers to RAM.
/// This never refuses: a count that overshoots the largest context is either
/// exact (the caller rejects with the pinned overflow body) or an estimate
/// (the backend judges after the load).
fn profile_for_prompt(record: &ModelRecord, needed: u32) -> Profile {
    let balanced = newton_models::target_context(record, Profile::Balanced);
    if needed > balanced {
        Profile::Performance
    } else {
        Profile::Balanced
    }
}

/// How the prompt token count used for the context decision was produced.
/// The backend's tokenizer is exact; the characters-over-three heuristic is
/// not, and the panel warns when a decision ran on it.
#[derive(Clone, Copy, PartialEq, Eq)]
enum CountMethod {
    Exact,
    Estimated,
}

impl CountMethod {
    fn as_str(self) -> &'static str {
        match self {
            Self::Exact => "exact",
            Self::Estimated => "estimated",
        }
    }
}

/// The reply budget a chat admission reserves when the client did not name
/// `max_tokens`. Prompt tokens alone are half of a context requirement: a
/// plan sized to the prompt leaves nothing for the answer, and generation
/// either truncates at `finish_reason: length` or grows the KV mid-flight
/// and spills. hermes reserves the same 4,096 for its lanes, which is why a
/// 65,536 request reports a 61,440 window there.
const DEFAULT_REPLY_BUDGET_TOKENS: u32 = 4_096;

/// Grow the context when the loaded plan is too small for the prompt. A model
/// loaded with the balanced profile stops at 8192 tokens, and a client can
/// send more. When the request named a model, grow only that model. Returns
/// how the count behind the decision was produced.
async fn ensure_context_for_prompt(
    state: &Arc<AppState>,
    messages: &[ChatMessage],
    tools_tokens: u32,
    target: Option<i64>,
    reply_budget: u32,
) -> Result<CountMethod, ApiError> {
    let Some(loaded) = ({ state.loaded.read().await.clone() }) else {
        return Ok(CountMethod::Estimated);
    };
    if target.is_some_and(|id| id != loaded.record.id) {
        // The named model is not loaded. The gate check retries the load; do
        // not grow a model that this request did not name.
        return Ok(CountMethod::Estimated);
    }
    let capabilities = loaded.backend.capabilities();
    let mut needed = estimated_prompt_tokens(messages).saturating_add(tools_tokens);
    let mut method = CountMethod::Estimated;
    // The estimate overcounts by a third or more. Ask the backend's tokenizer
    // once the estimate is near the decision that matters, so a short prompt
    // never pays the round trip: below 80 percent of the loaded context the
    // estimate cannot change the outcome. A backend that counts locally pays
    // no round trip at all, so the gate does not apply to it and it counts
    // always.
    let threshold = loaded.plan.context_tokens * 4 / 5;
    if (capabilities.counts_locally || needed >= threshold)
        && capabilities.exact_token_count
    {
        if let Some(count) = loaded.backend.count_prompt_tokens(messages).await {
            tracing::info!(estimate = needed, exact = count, "the backend counted the prompt");
            needed = count;
            method = CountMethod::Exact;
        }
    }
    // The requirement is the prompt plus the reserved reply budget (hermes
    // reserves the same way). Against the performance ceiling it decides
    // refusals for a trusted count; against the loaded plan it decides a
    // grow. An estimate is never trusted enough to refuse on, so the
    // estimate path keeps judging on the prompt alone and lets the engine's
    // own count arbitrate.
    // The ceiling is the largest context the machine can plan, not the
    // VRAM-only one: a context whose KV lives in host RAM is a valid, slower
    // plan, and refusing at the VRAM figure on a 128 GiB box is the plan
    // lying about the machine (decision 2026-12-16).
    let performance = newton_models::target_context(&loaded.record, Profile::Performance)
        .min(state.max_fitting_context(&loaded.record).max(loaded.plan.context_tokens));
    let required = needed.saturating_add(reply_budget);
    if method == CountMethod::Exact && required > performance {
        // The tokenizer counted, and even with the reply budget reserved the
        // requirement overshoots the largest context Newton plans for.
        // Refuse with the arithmetic a client can act on: cut prompt tokens
        // or lower max_tokens, either one makes the requirement fit.
        let cut = required - performance;
        let error = ApiError::new(
            axum::http::StatusCode::BAD_REQUEST,
            "context_overflow",
            format!(
                "the prompt is {needed} tokens by the tokenizer's count and the reply budget reserves {reply_budget} more, but the largest context Newton plans for this model is {performance} tokens; shorten the prompt by at least {cut} tokens or lower max_tokens"
            ),
        )
        .with_details([
            ("prompt_tokens".to_string(), json!(needed)),
            ("context_limit".to_string(), json!(performance)),
            ("tokens_to_cut".to_string(), json!(cut)),
            ("count_method".to_string(), json!("exact")),
            ("stage".to_string(), json!("admission")),
            ("error_kind".to_string(), json!("context_overflow")),
        ]);
        return Err(state.reject_chat_for_busy(
            PlanErrorKind::ContextOverflow,
            error,
            CountMethod::Exact.as_str(),
        ));
    }
    if needed <= loaded.plan.context_tokens
        && (method != CountMethod::Exact || required <= loaded.plan.context_tokens)
    {
        return Ok(method);
    }
    if needed > performance && method != CountMethod::Exact {
        tracing::warn!(
            needed,
            performance,
            "the prompt estimate overshoots the largest context; trying the performance profile anyway",
        );
    }
    let profile = profile_for_prompt(&loaded.record, needed);
    // The grow is a load: the required context is the prompt plus the room
    // the answer needs, so the same fit gate that refuses an oversized first
    // load refuses an oversized tenth turn before the KV ever moves.
    if state.active_generation_count() > 0 {
        // A 409 reads as fatal to an agent client; a 429 with `Retry-After`
        // is the one error every framework retries.
        return Err(state.reject_chat_for_busy(
            PlanErrorKind::ContextGrowRequired,
            ApiError::retry_later(
                "context_grow_required",
                "a generation is active; the context grow waits for it, so send this request again",
                RETRY_AFTER_SECS,
            ),
            method.as_str(),
        ));
    }
    tracing::info!(
        needed,
        from = loaded.plan.context_tokens,
        profile = profile.as_str(),
        "reloading the model with a larger context"
    );
    state
        .load_model_for_prompt(
            loaded.record.clone(),
            profile,
            None,
            false,
            required.min(performance),
        )
        .await?;
    Ok(method)
}

/// Load the model a chat request names, when it is registered and is not the
/// loaded one. Unknown names keep the old behaviour: the loaded model answers.
/// Returns the id of the named model when Newton knows it.
async fn load_requested_model(
    state: &Arc<AppState>,
    requested: Option<&str>,
    needed: u32,
    reply_budget: u32,
) -> Result<Option<i64>, ApiError> {
    let Some(requested) = requested.map(str::trim).filter(|name| !name.is_empty()) else {
        return Ok(None);
    };
    let models = state.models.list()?;
    let bindings = state.models.model_id_bindings()?;
    let labels = model_id_labels(&models, &bindings);

    let loaded = { state.loaded.read().await.clone() };
    if let Some(loaded) = &loaded {
        if loaded.record.name == requested
            || public_model_id(&loaded.record, &labels) == requested
        {
            return Ok(Some(loaded.record.id));
        }
    }
    let target = match models
        .iter()
        .find(|model| public_model_id(model, &labels) == requested)
    {
        Some(model) => {
            if model.archived {
                // The refusal owns an admission row like every other
                // refusal: retirement is a fact about this machine, and the
                // row is where telemetry reads it.
                return Err(state.reject_chat_for_archived(model));
            }
            model.clone()
        }
        None => {
            let named: Vec<&ModelRecord> = models
                .iter()
                .filter(|model| model.name == requested)
                .collect();
            match named.as_slice() {
                [] => return Ok(None),
                [one] => (*one).clone(),
                many => {
                    let ids = many
                        .iter()
                        .map(|model| format!("{} (#{})", model.name, model.id))
                        .collect::<Vec<_>>()
                        .join(", ");
                    return Err(ApiError::bad_request(format!(
                        "model '{requested}' is registered {} times; use one of: {ids}",
                        many.len()
                    )));
                }
            }
        }
    };
    if loaded
        .as_ref()
        .is_some_and(|loaded| loaded.record.id == target.id)
    {
        return Ok(Some(target.id));
    }
    if state.active_generation_count() > 0 {
        return Err(state.reject_chat_for_busy(
            PlanErrorKind::ModelSwitchInProgress,
            ApiError::retry_later(
                "model_switch_in_progress",
                "a generation is active; the model switch waits for it, so send this request again",
                RETRY_AFTER_SECS,
            ),
            "estimated",
        ));
    }
    // Keep the context a long prompt needed, capped by what this model can
    // hold, so a switch after one long prompt does not drop back to 8,192.
    let wanted = needed
        .saturating_add(reply_budget)
        .max(state.prompt_context_floor())
        .min(newton_models::target_context(&target, Profile::Performance));
    // The target model's tokenizer is not loaded yet, so the count stays an
    // estimate here: best effort, the backend judges after the load.
    let profile = profile_for_prompt(&target, wanted);
    // Two rules meet here. A turn that is itself big plans at its own size, so
    // a 21,721-token first request does not spend the budget on a 65,536-token
    // plan and 7 of 44 layers. A short turn plans at the profile's target
    // instead, because it is standing in for a context the previous model was
    // already serving: a switch after one long prompt must not drop the big
    // context back to 8,192 and pay for it on the next turn.
    let own_need = needed.saturating_add(reply_budget);
    let required = if own_need > newton_models::target_context(&target, Profile::Balanced) {
        wanted
    } else {
        newton_models::target_context(&target, profile)
    };
    tracing::info!(
        model_id = target.id,
        model = %target.name,
        profile = profile.as_str(),
        "loading the model named by the chat request"
    );
    let target_id = target.id;
    state
        .load_model_for_prompt(target, profile, None, false, required)
        .await?;
    Ok(Some(target_id))
}

/// True when the model under the engine gate is the one the request named and
/// its plan can hold the prompt. `max_context` is the largest context Newton
/// plans for the model: a plan that already sits at it is final, and the
/// backend judges a prompt the estimate claims will not fit.
fn load_still_matches(
    target: Option<i64>,
    loaded_id: i64,
    context_tokens: u32,
    needed: u32,
    max_context: u32,
) -> bool {
    target.map_or(true, |id| id == loaded_id)
        && context_tokens >= needed.min(max_context)
}

/// The outcome is the owner of the run, not the SSE consumer. The guard is
/// dropped on every path. If no terminal state was written, the drop marks the
/// run cancelled and cancels the upstream request.
struct RunGuard {
    state: Arc<AppState>,
    loaded: LoadedModel,
    outcome_id: i64,
    profile_id: Option<String>,
    cancel: CancellationToken,
    resolver: Arc<TerminalResolver>,
    streamed_tokens: AtomicU32,
    ttft_ms: AtomicU64,
    finished: AtomicBool,
    /// Prompt tokens the backend reported as served from its slot cache.
    /// `-1` is unknown; the backend may not report the count at all.
    prompt_tokens_cached: std::sync::atomic::AtomicI32,
    /// How the prompt was counted for the context decision. `0` unset,
    /// `1` exact, `2` estimated.
    count_method: std::sync::atomic::AtomicU8,
    /// Best prompt size known before generation: the tokenizer's exact
    /// count when one was taken, else the estimate. `0` is unset.
    prompt_count: std::sync::atomic::AtomicU32,
    /// Whether the loaded backend declared the prompt-cache capability. A
    /// count from a backend that did not declare it is not telemetry.
    prompt_cache_declared: bool,
    /// The backend's draft counters, when it reported them. `None` unless the
    /// backend declared `reports_draft_counters` AND sent counters; the row
    /// stays null, never zero.
    draft_counters: std::sync::Mutex<Option<DraftCounters>>,
    started: Instant,
}

impl RunGuard {
    fn start(
        state: &Arc<AppState>,
        loaded: &LoadedModel,
        profile_id: Option<String>,
        cancel: CancellationToken,
    ) -> Result<Self, ApiError> {
        let started = Instant::now();
        let outcome_id = state.models.start_plan_outcome(&PlanOutcomeStart {
            plan_signature: loaded.plan.signature(),
            model_id: Some(loaded.record.id),
            variant_id: loaded.variant_id.clone(),
            stage: OutcomeStage::Inference,
            artifact_id: Some(loaded.artifact_id.clone()),
            expected_sha256: (!loaded.record.sha256.is_empty())
                .then(|| loaded.record.sha256.clone()),
            moe_plan_id: loaded.moe_plan_id,
            moe_cap_reason: Some(loaded.moe_plan.budget_cap.as_str().to_string()),
            started_at: now_secs() as i64,
        })?;
        let resolver = Arc::new(TerminalResolver::new());
        let abandoned = Arc::new(AtomicBool::new(false));
        let guard = Self {
            state: state.clone(),
            loaded: loaded.clone(),
            outcome_id,
            profile_id,
            cancel,
            resolver: resolver.clone(),
            streamed_tokens: AtomicU32::new(0),
            ttft_ms: AtomicU64::new(0),
            finished: AtomicBool::new(false),
            prompt_tokens_cached: std::sync::atomic::AtomicI32::new(-1),
            count_method: std::sync::atomic::AtomicU8::new(0),
            prompt_count: std::sync::atomic::AtomicU32::new(0),
            prompt_cache_declared: loaded.backend.capabilities().reports_prompt_cache,
            draft_counters: std::sync::Mutex::new(None),
            started,
        };
        state.register_generation(
            outcome_id,
            guard.cancel.clone(),
            resolver,
            abandoned,
        );
        Ok(guard)
    }

    fn mark_first_token(&self) {
        if self.ttft_ms.load(Ordering::SeqCst) == 0 {
            let elapsed = self.started.elapsed().as_millis() as u64;
            let _ = self
                .ttft_ms
                .compare_exchange(0, elapsed.max(1), Ordering::SeqCst, Ordering::SeqCst);
        }
    }

    fn note_token(&self) {
        self.streamed_tokens.fetch_add(1, Ordering::SeqCst);
    }

    /// Record how the prompt was counted for the context decision, so the
    /// outcome row can say `exact` or `estimated`.
    fn set_count_method(&self, method: CountMethod) {
        let value = match method {
            CountMethod::Exact => 1,
            CountMethod::Estimated => 2,
        };
        self.count_method.store(value, std::sync::atomic::Ordering::SeqCst);
    }

    /// The best prompt size known before generation. A cancelled row
    /// carries no backend usage, so this is what keeps a prefill rate
    /// computable on the rows that need it most.
    fn set_prompt_count(&self, count: u32) {
        self.prompt_count.store(count, std::sync::atomic::Ordering::SeqCst);
    }

    /// The backend reported how much of the prompt came from its slot cache.
    /// `None` means it did not report a count. A count from a backend that
    /// never declared the capability is not telemetry: the row stays null,
    /// never zero.
    fn note_prompt_cache(&self, cached: Option<u32>) {
        if !self.prompt_cache_declared {
            return;
        }
        let value = cached.map_or(-1, |cached| i32::try_from(cached).unwrap_or(-1));
        self.prompt_tokens_cached.store(value, Ordering::SeqCst);
    }

    fn note_draft_counters(&self, counters: Option<DraftCounters>) {
        if !self.loaded.backend.capabilities().reports_draft_counters {
            return;
        }
        *self.draft_counters.lock().unwrap_or_else(|poisoned| poisoned.into_inner()) = counters;
    }

    fn finish(
        &self,
        signal: TerminalSignal,
        prompt_tokens: Option<u32>,
        completion_tokens: u32,
    ) -> TerminalRow {
        if self.finished.load(Ordering::SeqCst) {
            return self
                .resolver
                .committed()
                .unwrap_or_else(TerminalRow::incomplete);
        }
        self.finished.store(true, Ordering::SeqCst);
        let commit = self.resolver.resolve(signal);
        if !commit.first {
            // Another path owns the row. This run is over all the same, and a
            // generation left registered blocks every later model switch with
            // `model_switch_in_progress` until the process restarts.
            self.state.forget_generation(self.outcome_id);
            return commit.row;
        }
        // The usage count from the backend is the real prompt size, not the
        // chars-over-three estimate. It raises the context floor for the next
        // load, so a later switch keeps the room this prompt needed.
        if let Some(prompt) = prompt_tokens {
            self.state.note_prompt_context(prompt);
        }
        let now = Instant::now();
        let ttft_ms = match self.ttft_ms.load(Ordering::SeqCst) {
            0 => None,
            value => Some(value),
        };
        let generation_ms = now
            .duration_since(self.started)
            .as_millis()
            .saturating_sub(u128::from(ttft_ms.unwrap_or(0))) as u64;
        let tok_per_s = (completion_tokens > 0 && generation_ms > 0).then_some(
            f64::from(completion_tokens) / (generation_ms as f64 / 1000.0),
        );

        // The prefill rate from the best prompt count known: the
        // backend's usage when the run finished, else the count the
        // admission decision took. A cancelled run reports no usage, so
        // the admission count is what keeps the rate on its row.
        let prompt_for_prefill = match prompt_tokens {
            Some(tokens) => Some(tokens),
            None => match self.prompt_count.load(Ordering::SeqCst) {
                0 => None,
                value => Some(value),
            },
        };
        let prefill_tok_per_s = ttft_ms.zip(prompt_for_prefill).and_then(
            |(ttft, tokens)| {
                (ttft > 0)
                    .then(|| f64::from(tokens) / (ttft as f64 / 1000.0))
            },
        );

        let delta = self.loaded.backend.take_resource_delta();
        if let Some(delta) = &delta {
            self.state.keep_resource_delta(delta);
        }
        let (peak_vram, peak_ram, peak_source) = peaks_from_delta(delta.as_ref());

        // Row integrity: the counters are the mechanism's evidence and the
        // declaration is the mechanism's name. A run whose backend reported
        // nonzero draft counters without a declared spec_source produced
        // exactly this on the first live chat (counters 4/2, source null)
        // -- a row that reads as a clean `ok` while saying nothing about
        // what drafted. It finishes failed/failed/spec_source_undeclared
        // at stage generate instead; the chat response itself is unaffected.
        let declared_spec_source = self
            .loaded
            .draft_plan
            .as_ref()
            .and_then(|plan| plan.spec_source.clone());
        let reported_counters = self
            .draft_counters
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clone();
        let spec_integrity = (reported_counters
            .as_ref()
            .is_some_and(|counters| counters.offered > 0)
            && declared_spec_source.is_none())
        .then_some(PlanErrorKind::SpecSourceUndeclared);
        let finish = PlanOutcomeFinish {
            status: if spec_integrity.is_some() {
                OutcomeStatus::Failed
            } else {
                commit.row.status
            },
            stage: commit.row.stage,
            outcome: if spec_integrity.is_some() {
                "failed".to_string()
            } else {
                commit.row.outcome.to_string()
            },
            error_kind: spec_integrity.or(commit.row.error_kind),
            cancel_reason: commit.row.cancel_reason.map(str::to_string),
            finish_reason: Some(commit.row.finish_reason.to_string()),
            ttft_ms,
            tok_per_s,
            prefill_tok_per_s,
            peak_vram,
            peak_ram,
            peak_measurement_source: peak_source,
            prompt_tokens,
            prompt_tokens_cached: match self.prompt_tokens_cached.load(Ordering::SeqCst) {
                -1 => None,
                value => Some(value.max(0) as u32),
            },
            completion_tokens: Some(completion_tokens),
            actual_sha256: None,
            finished_at: now_secs() as i64,
        };
        if let Err(error) = self
            .state
            .models
            .finish_plan_outcome(self.outcome_id, &finish)
        {
            tracing::warn!(error = %error, "could not finish plan outcome");
        } else {
            let method = match self.count_method.load(std::sync::atomic::Ordering::SeqCst) {
                1 => CountMethod::Exact,
                _ => CountMethod::Estimated,
            };
            if let Err(error) = self
                .state
                .models
                .set_plan_outcome_count_method(self.outcome_id, method.as_str())
            {
                tracing::warn!(error = %error, "could not record the count method");
            }
            if let Some(plan) = self.loaded.draft_plan.as_ref() {
                if let Some(source) = plan.spec_source {
                    if let Err(error) = self
                        .state
                        .models
                        .set_plan_outcome_spec_source(self.outcome_id, source.as_str())
                    {
                        tracing::warn!(error = %error, "could not record the spec source");
                    }
                }
                if let Err(error) = self
                    .state
                    .models
                    .set_plan_outcome_spec_lossless(self.outcome_id, plan.lossless_claimed)
                {
                    tracing::warn!(error = %error, "could not record the lossless claim");
                }
                // The verification record, when one exists. The claim is
                // metadata for the panel, not a quality claim; this record is
                // the only lossless evidence the UI may render as a fact.
                if let Some(verification) = &plan.lossless_verified {
                    match serde_json::to_string(verification) {
                        Ok(record) => {
                            if let Err(error) = self
                                .state
                                .models
                                .set_plan_outcome_lossless_verified(
                                    self.outcome_id,
                                    &record,
                                )
                            {
                                tracing::warn!(
                                    error = %error,
                                    "could not record the lossless verification"
                                );
                            }
                        }
                        Err(error) => {
                            tracing::warn!(error = %error, "could not encode the verification");
                        }
                    }
                }
            }
            // The backend's own draft counters, only when it declared the
            // capability: a backend that did not draft must not look like one
            // that drafted with zero counters. The rate is derived here and
            // stays None when the offered count is zero.
            let counters = reported_counters;
            if let Some(counters) = counters {
                let rate = (counters.offered > 0)
                    .then(|| counters.accepted as f32 / counters.offered as f32);
                if let Err(error) = self.state.models.set_plan_outcome_draft_counters(
                    self.outcome_id,
                    Some(counters.offered),
                    Some(counters.accepted),
                    rate,
                ) {
                    tracing::warn!(error = %error, "could not record the draft counters");
                }
            }
        }

        // A run row is written only when the prompt count is known and the
        // row passed the spec-source integrity check: an undeclared-mechanism
        // row is not training data.
        if commit.row.status == OutcomeStatus::Ok && spec_integrity.is_none() {
            if let Some(prompt_tokens) = prompt_tokens {
                let run = RunRecordInput {
                    model_id: self.loaded.record.id,
                    profile_id: self.profile_id.clone(),
                    backend: self.loaded.backend_name.clone(),
                    load_time_ms: None,
                    time_to_first_token_ms: ttft_ms,
                    generation_ms,
                    prompt_tokens,
                    completion_tokens,
                    tokens_per_second: tok_per_s.unwrap_or(0.0),
                    finish_reason: commit.row.finish_reason.to_string(),
                    predicted_vram_bytes: Some(self.loaded.plan.claim.vram_bytes),
                    predicted_ram_bytes: Some(self.loaded.plan.claim.ram_bytes),
                    plan_json: serde_json::to_string(&self.loaded.plan).ok(),
                };
                if let Err(error) = self.state.record_run(&run) {
                    tracing::warn!(error = %error.message, "could not record inference run");
                }
            }
        }

        // The row exists now. Off may clear this run from the active set.
        self.state.claim_generation_finish(self.outcome_id);
        commit.row
    }
}

impl Drop for RunGuard {
    fn drop(&mut self) {
        if !self.finished.load(Ordering::SeqCst) {
            self.cancel.cancel();
            self.resolver.note_cancel(CancelOrigin::ClientDisconnect);
            let completion_tokens = self.streamed_tokens.load(Ordering::SeqCst);
            self.finish(TerminalSignal::Disconnect, None, completion_tokens);
        }
        // Belt and braces: whatever path the finish took, this run is over and
        // must not hold the switch gate.
        self.state.forget_generation(self.outcome_id);
    }
}

fn peaks_from_delta(
    delta: Option<&RuntimeResourceDelta>,
) -> (Option<u64>, Option<u64>, PeakMeasurementSource) {
    let Some(delta) = delta else {
        return (None, None, PeakMeasurementSource::None);
    };
    let vram_source = delta.actual_peak_vram_bytes.source;
    let ram_source = delta.actual_peak_ram_bytes.source;
    let peak_vram = vram_source
        .may_train_policy()
        .then_some(delta.actual_peak_vram_bytes.value);
    let peak_ram = ram_source
        .may_train_policy()
        .then_some(delta.actual_peak_ram_bytes.value);
    let source = if vram_source == MetricSource::Measured || ram_source == MetricSource::Measured {
        PeakMeasurementSource::ProcessScoped
    } else if vram_source == MetricSource::BackendReported
        || ram_source == MetricSource::BackendReported
    {
        PeakMeasurementSource::BackendReported
    } else {
        PeakMeasurementSource::None
    };
    (peak_vram, peak_ram, source)
}

/// The answer cap when neither the request nor the profile sets one.
/// Reasoning tokens count toward this cap, so 512 cut Qwen-style models off.
/// Seconds a deferred chat tells the client to wait before it retries. A load
/// takes tens of seconds, so the client retries a few times before the switch
/// or grow finishes.
// RFC 5.3: the busy retry hint is the slow-engine value (a 35B prefill is
// tens of seconds warm, minutes cold), not the fast-queue value.
const RETRY_AFTER_SECS: u64 = 30;

/// The reply budget Newton reserves when the request names none. An explicit
/// `max_tokens` is the client's contract and is refused when it does not fit;
/// a default is Newton's own reserve, so it gives way to the context instead
/// of refusing a turn for the sake of a number nobody asked for.
fn reply_budget_for(requested: Option<u32>, ceiling: Option<u32>, prompt_tokens: u32) -> u32 {
    match requested {
        Some(explicit) => explicit,
        None => ceiling.map_or(DEFAULT_REPLY_BUDGET_TOKENS, |ceiling| {
            DEFAULT_REPLY_BUDGET_TOKENS.min(ceiling.saturating_sub(prompt_tokens))
        }),
    }
}

/// The reply cap. The request wins, then the profile default. With neither,
/// the model gets the rest of its context: an agent that writes a long file
/// must not stop at 8,192 with `finish_reason: length`. Every cap stays under
/// the context minus the prompt, so a runaway generation cannot overrun the
/// window the engine planned for.
fn resolve_max_tokens(
    requested: Option<u32>,
    profile_default: Option<u32>,
    context_tokens: u32,
    prompt_tokens: u32,
) -> u32 {
    let ceiling = context_tokens.saturating_sub(prompt_tokens).max(1);
    requested
        .or(profile_default)
        .unwrap_or(ceiling)
        .clamp(1, ceiling)
}

pub async fn chat_completions(
    State(state): State<Arc<AppState>>,
    Json(body): Json<ChatRequest>,
) -> Result<Response, ApiError> {
    let ChatRequest {
        model,
        messages,
        stream: want_stream,
        temperature,
        top_p,
        max_tokens,
        stop,
        profile_id,
        virtual_model_id,
        capability,
        tools,
        tool_choice,
    } = body;

    if messages.is_empty() {
        return Err(ApiError::bad_request("messages must not be empty"));
    }

    // A client changes the model by naming another registered model. Load it
    // before the engine gate, because a load takes the engine write lock.
    let tools_tokens = tools_prompt_tokens(&tools);
    let needed = estimated_prompt_tokens(&messages).saturating_add(tools_tokens);
    state.note_prompt_context(needed);
    // The client's own reply budget, else the default reservation. Prompt
    // tokens alone are half of a context requirement.
    // An explicit max_tokens is the client's contract and is refused when it
    // does not fit; a default is Newton's own reserve, so it gives way to the
    // context instead of refusing the turn (a 4,096 default against a 6,027
    // plan refused a 4,430-token prompt for the sake of a number nobody asked
    // for, 2026-12-16).
    let ceiling = {
        let loaded = { state.loaded.read().await.clone() };
        loaded.as_ref().map(|loaded| {
            newton_models::target_context(&loaded.record, Profile::Performance).min(
                state
                    .max_fitting_context(&loaded.record)
                    .max(loaded.plan.context_tokens),
            )
        })
    };
    let reply_budget = reply_budget_for(max_tokens, ceiling, needed);
    let mut attempt = 0u8;
    let mut count_used = CountMethod::Estimated;
    let (engine, loaded) = loop {
        let target = load_requested_model(&state, model.as_deref(), needed, reply_budget).await?;
        // A model loaded with a small context must grow before it can read a
        // long prompt. This also covers a profile the user chose by hand.
        if ensure_context_for_prompt(&state, &messages, tools_tokens, target, reply_budget)
            .await?
            == CountMethod::Exact
        {
            count_used = CountMethod::Exact;
        }

        // Hold the engine read gate until the run registers. Engine off takes
        // the write lock, so it cannot unload between this check and
        // registration. A model load takes the same lock, so the model cannot
        // change while the guard is held.
        let engine = state
            .engine_gate()
            .await
            .map_err(|error| state.reject_chat_for_engine(error))?;
        let loaded = { state.loaded.read().await.clone() };
        let Some(loaded) = loaded else {
            return Err(ApiError::conflict(
                "no model is loaded; call POST /v1/newton/load first",
            ));
        };
        if load_still_matches(
            target,
            loaded.record.id,
            loaded.plan.context_tokens,
            needed,
            newton_models::target_context(&loaded.record, Profile::Performance)
                .min(state.max_fitting_context(&loaded.record).max(loaded.plan.context_tokens)),
        ) {
            // Retirement: a loaded archived model finishes its in-flight runs
            // but takes no new ones. The store, never the caller's cached
            // record, decides.
            if let Ok(fresh) = state.models.get(loaded.record.id) {
                if fresh.archived {
                    return Err(state.reject_chat_for_archived(&fresh));
                }
            }
            break (engine, loaded);
        }
        // Another request changed the loaded model, or reloaded it with a
        // smaller context, between our load and the gate. Load again.
        drop(engine);
        attempt += 1;
        if attempt >= 2 {
            return Err(ApiError::conflict(
                "another request changed the loaded model; send the chat request again",
            ));
        }
        tracing::warn!(
            requested = ?target,
            loaded = loaded.record.id,
            loaded_context = loaded.plan.context_tokens,
            needed,
            "the loaded model changed before the chat started; retrying"
        );
    };
    // A switch decided on an estimate, because the new model's tokenizer was
    // not loaded yet. Now it is: one count against the loaded backend turns
    // the row's `estimated` into an honest `exact` for the near-limit case,
    // and feeds the real size into the context floor. The generation itself
    // stays with the backend's own judgment.
    if count_used == CountMethod::Estimated
        && needed >= loaded.plan.context_tokens * 4 / 5
        && loaded.backend.capabilities().exact_token_count
    {
        if let Some(exact) = loaded.backend.count_prompt_tokens(&messages).await {
            tracing::info!(estimate = needed, exact, "the loaded backend counted the prompt");
            state.note_prompt_context(exact);
            count_used = CountMethod::Exact;
        }
    };
    let profile = resolve_profile(&state, profile_id, virtual_model_id, capability)?;

    if let Some(profile) = &profile {
        if profile.model_id != loaded.record.id {
            return Err(ApiError::conflict(format!(
                "profile '{}' targets model {} but model {} is loaded",
                profile.id, profile.model_id, loaded.record.id
            )));
        }
    }

    // A declared refusal posture must match the loaded facts. An
    // abliterated profile whose variant artifact is not what the engine is
    // serving, or a steering profile on a backend without refusal_control,
    // refuses typed here -- the router inherits profiles, so without this
    // the rule "route uncensored requests to the Abliterated profile"
    // silently serves native weights under the profile's name.
    if let Some(profile) = &profile {
        match &profile.refusal_policy {
            newton_core::RefusalPolicy::Abliterated => {
                let variant_id = state.models.resolve_profile_variant(profile)?;
                let variant = state.models.variant(&variant_id)?;
                if variant.artifact_id != loaded.artifact_id {
                    return Err(ApiError::new(
                        axum::http::StatusCode::CONFLICT,
                        "refusal_policy_unverified",
                        format!(
                            "profile '{}' declares an abliterated refusal policy but the                              loaded artifact {} is not the profile's variant artifact {};                              load the profile's variant or drop the policy",
                            profile.id, loaded.artifact_id, variant.artifact_id
                        ),
                    ));
                }
            }
            newton_core::RefusalPolicy::RuntimeSteering { .. } => {
                if !loaded.backend.capabilities().refusal_control {
                    return Err(ApiError::new(
                        axum::http::StatusCode::CONFLICT,
                        "refusal_steering_not_supported",
                        format!(
                            "backend '{}' does not declare refusal_control; runtime                              steering cannot be honored",
                            loaded.backend.name()
                        ),
                    ));
                }
            }
            newton_core::RefusalPolicy::Native | newton_core::RefusalPolicy::Softened => {}
        }
    }

    let mut messages = messages;
    if let Some(profile) = &profile {
        if !profile.system_prompt.trim().is_empty() {
            messages.insert(
                0,
                ChatMessage {
                    role: Role::System,
                    content: profile.system_prompt.clone(),
                    tool_call_id: None,
                    tool_calls: None,
                },
            );
        }
    }

    let generation_defaults = profile.as_ref().map(|profile| &profile.generation);
    let max_tokens = resolve_max_tokens(
        max_tokens,
        generation_defaults.and_then(|generation| generation.max_tokens),
        loaded.plan.context_tokens,
        needed,
    );
    let temperature = temperature
        .or_else(|| generation_defaults.and_then(|generation| generation.temperature))
        .unwrap_or(0.7);
    let top_p = top_p
        .or_else(|| generation_defaults.and_then(|generation| generation.top_p))
        .unwrap_or(0.95);
    let request_stop = stop.map(StopField::into_vec).unwrap_or_default();
    let stop = if request_stop.is_empty() {
        generation_defaults
            .map(|generation| generation.stop.clone())
            .unwrap_or_default()
    } else {
        request_stop
    };

    let generation = GenerationRequest {
        messages,
        max_tokens,
        temperature,
        top_p,
        stop,
        seed: None,
        tools,
        tool_choice,
    };

    let run_profile_id = profile.as_ref().map(|profile| profile.id.clone());
    let cancel = CancellationToken::new();
    let run = RunGuard::start(&state, &loaded, run_profile_id, cancel.clone())?;
    run.set_count_method(count_used);
    run.set_prompt_count(needed);
    drop(engine);
    let stream = match loaded
        .backend
        .generate(&loaded.handle, generation, cancel)
        .await
    {
        Ok(stream) => stream,
        Err(error) => {
            run.finish(
                TerminalSignal::BackendError {
                    kind: error_kind_for(&error),
                },
                None,
                0,
            );
            return Err(overflow_rejection(&error).unwrap_or_else(|| ApiError::from(error)));
        }
    };

    let id = chat_id();
    let created = now_secs();
    let model_name = loaded.record.name.clone();

    if want_stream {
        let mut stream = stream;
        let id_for_stream = id.clone();
        let model_for_stream = model_name.clone();

        let sse_stream = async_stream::stream! {
            let role_chunk = json!({
                "id": id_for_stream,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model_for_stream,
                "choices": [{
                    "index": 0,
                    "delta": { "role": "assistant" },
                    "finish_reason": Value::Null,
                }],
            });
            yield Ok::<Event, Infallible>(Event::default().data(role_chunk.to_string()));

            let mut stream_ended = false;
            let mut streamed_calls = 0usize;
            loop {
                match stream.recv().await {
                    Some(GenerationEvent::Token { text, .. }) => {
                        run.mark_first_token();
                        run.note_token();
                        let chunk = json!({
                            "id": id_for_stream,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": model_for_stream,
                            "choices": [{
                                "index": 0,
                                "delta": { "content": text },
                                "finish_reason": Value::Null,
                            }],
                        });
                        yield Ok::<Event, Infallible>(Event::default().data(chunk.to_string()));
                    }
                    // The engine sends a call whole, so a client can read the name
                    // and the arguments at once. OpenAI puts the position in the
                    // delta, and a client needs it to match the call.
                    Some(GenerationEvent::ToolCall { mut call, .. }) => {
                        let index = streamed_calls;
                        streamed_calls += 1;
                        if let Some(object) = call.as_object_mut() {
                            object.insert("index".to_string(), json!(index));
                        }
                        let chunk = json!({
                            "id": id_for_stream,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": model_for_stream,
                            "choices": [{
                                "index": 0,
                                "delta": { "tool_calls": [call] },
                                "finish_reason": Value::Null,
                            }],
                        });
                        yield Ok::<Event, Infallible>(Event::default().data(chunk.to_string()));
                    }
                    Some(GenerationEvent::Finished {
                        finish_reason,
                        prompt_tokens,
                        prompt_tokens_cached,
                        completion_tokens,
                        draft_counters,
                        ..
                    }) => {
                        run.note_prompt_cache(prompt_tokens_cached);
                        run.note_draft_counters(draft_counters);
                        let signal = if finish_reason == FinishReason::Cancelled {
                            TerminalSignal::Ended
                        } else {
                            TerminalSignal::Finished(finish_reason)
                        };
                        let streamed = run.streamed_tokens.load(Ordering::SeqCst);
                        let completion_tokens = if completion_tokens == 0 && streamed > 0 {
                            streamed
                        } else {
                            completion_tokens
                        };
                        let terminal = run.finish(signal, prompt_tokens, completion_tokens);
                        let mut chunk = json!({
                            "id": id_for_stream,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": model_for_stream,
                            "choices": [{
                                "index": 0,
                                "delta": {},
                                "finish_reason": if streamed_calls > 0 {
                                    "tool_calls"
                                } else {
                                    terminal.finish_reason
                                },
                            }],
                        });
                        if let Some(kind) = terminal.error_kind {
                            chunk["error"] = json!({ "error_kind": kind.as_str() });
                        }
                        yield Ok::<Event, Infallible>(Event::default().data(chunk.to_string()));
                        stream_ended = true;
                        break;
                    }
                    Some(GenerationEvent::Error { error, .. }) => {
                        let terminal = run.finish(
                            TerminalSignal::BackendError {
                                kind: error_kind_for(&error),
                            },
                            None,
                            run.streamed_tokens.load(Ordering::SeqCst),
                        );
                        let mut chunk = json!({
                            "error": {
                                "message": error.message,
                                "type": error.code,
                                "error_kind": terminal.error_kind.map(PlanErrorKind::as_str),
                            }
                        });
                        if let Some(counts) = &error.overflow {
                            let cut = counts
                                .prompt_tokens
                                .saturating_sub(counts.context_tokens);
                            chunk["error"]["prompt_tokens"] = json!(counts.prompt_tokens);
                            chunk["error"]["context_limit"] = json!(counts.context_tokens);
                            chunk["error"]["tokens_to_cut"] = json!(cut);
                            chunk["error"]["count_method"] = json!("exact");
                            chunk["error"]["stage"] = json!("generate");
                        }
                        yield Ok::<Event, Infallible>(Event::default().data(chunk.to_string()));
                        stream_ended = true;
                        break;
                    }
                    Some(GenerationEvent::Started { .. }) => {}
                    None => break,
                }
            }

            if !stream_ended {
                run.finish(
                    TerminalSignal::Ended,
                    None,
                    run.streamed_tokens.load(Ordering::SeqCst),
                );
            }
            yield Ok::<Event, Infallible>(Event::default().data("[DONE]"));
        };

        return Ok(Sse::new(sse_stream)
            .keep_alive(
                // A slow prefill leaves the stream silent for tens of seconds.
                // An agent client that reads nothing for that long drops the
                // connection, and the drop cancels a run that was alive. The
                // comment line is valid SSE and every parser skips it.
                KeepAlive::new()
                    .interval(std::time::Duration::from_secs(5))
                    .text("keepalive"),
            )
            .into_response());
    }

    let mut stream = stream;
    let mut content = String::new();
    let mut finish_reason = FinishReason::Stop;
    let mut prompt_tokens: Option<u32> = None;
    let mut prompt_tokens_cached: Option<u32> = None;
    let mut completion_tokens = 0u32;
    let mut backend_error: Option<BackendError> = None;
    let mut tool_calls: Vec<Value> = Vec::new();
    let mut saw_finished = false;

    while let Some(event) = stream.recv().await {
        match event {
            GenerationEvent::Token { text, .. } => {
                run.mark_first_token();
                run.note_token();
                content.push_str(&text);
            }
            GenerationEvent::ToolCall { call, .. } => {
                tool_calls.push(call);
            }
            GenerationEvent::Finished {
                finish_reason: reason,
                prompt_tokens: prompt,
                prompt_tokens_cached: cached,
                completion_tokens: completion,
                draft_counters: counters,
                ..
            } => {
                saw_finished = reason != FinishReason::Cancelled;
                finish_reason = reason;
                prompt_tokens = prompt;
                prompt_tokens_cached = cached;
                completion_tokens = completion;
                run.note_draft_counters(counters);
            }
            GenerationEvent::Error { error, .. } => {
                backend_error = Some(error);
                break;
            }
            GenerationEvent::Started { .. } => {}
        }
    }

    if completion_tokens == 0 && !content.is_empty() {
        completion_tokens = content.split_whitespace().count() as u32;
    }
    if let Some(error) = backend_error.as_ref() {
        run.finish(
            TerminalSignal::BackendError {
                kind: error_kind_for(error),
            },
            prompt_tokens,
            completion_tokens,
        );
        return Err(
            overflow_rejection(error).unwrap_or_else(|| ApiError::from(error.clone()))
        );
    }
    let signal = if saw_finished {
        TerminalSignal::Finished(finish_reason)
    } else {
        TerminalSignal::Ended
    };
    run.note_prompt_cache(prompt_tokens_cached);
    let terminal = run.finish(signal, prompt_tokens, completion_tokens);

    // A client that gets a call must see `tool_calls` and no prose. OpenAI
    // reports "tool_calls" as the finish reason for such a reply.
    let answered_with_calls = !tool_calls.is_empty();
    let message = if answered_with_calls {
        json!({ "role": "assistant", "content": Value::Null, "tool_calls": tool_calls })
    } else {
        json!({ "role": "assistant", "content": content })
    };
    let mut response = json!({
        "id": id,
        "object": "chat.completion",
        "created": created,
        "model": model_name,
        "choices": [{
            "index": 0,
            "message": message,
            "finish_reason": if answered_with_calls {
                "tool_calls"
            } else {
                terminal.finish_reason
            },
        }],
        // An unknown prompt count stays null. A zero here would become training
        // data later and would claim the prompt was empty.
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens.map(|prompt| prompt.saturating_add(completion_tokens)),
        },
    });
    if terminal.finish_reason == "error" {
        response["error"] = json!({
            "error_kind": terminal.error_kind.map(PlanErrorKind::as_str),
        });
    }

    Ok(Json(response).into_response())
}

fn resolve_profile(
    state: &AppState,
    profile_id: Option<String>,
    virtual_model_id: Option<String>,
    capability: Option<Capability>,
) -> Result<Option<ModelProfile>, ApiError> {
    if profile_id.is_some() && virtual_model_id.is_some() {
        return Err(ApiError::bad_request(
            "use profile_id or virtual_model_id + capability, not both",
        ));
    }

    if let Some(profile_id) = profile_id {
        return Ok(Some(state.models.get_profile(&profile_id)?));
    }

    match (virtual_model_id, capability) {
        (Some(virtual_model_id), Some(capability)) => {
            let virtual_model = state.models.get_virtual_model(&virtual_model_id)?;
            let profiles = state.models.list_profiles()?;
            let resolved = resolve_binding(&virtual_model, capability, &profiles)?;
            Ok(resolved.profile)
        }
        (None, None) => Ok(None),
        _ => Err(ApiError::bad_request(
            "virtual_model_id and capability must be used together",
        )),
    }
}

/// The pinned, machine-actionable body for a prompt the loaded context
/// cannot hold. `prompt_tokens - context_limit == tokens_to_cut`, so an
/// agent can cut by the right amount instead of looping.
fn overflow_rejection(error: &BackendError) -> Option<ApiError> {
    let counts = error.overflow.as_ref()?;
    let cut = counts.prompt_tokens.saturating_sub(counts.context_tokens);
    Some(
        ApiError::new(
            axum::http::StatusCode::BAD_REQUEST,
            "context_overflow",
            format!(
                "the prompt is {} tokens by the backend's count, but the loaded context is {} tokens; shorten the prompt by at least {} tokens",
                counts.prompt_tokens, counts.context_tokens, cut
            ),
        )
        .with_details([
            ("prompt_tokens".to_string(), json!(counts.prompt_tokens)),
            ("context_limit".to_string(), json!(counts.context_tokens)),
            ("tokens_to_cut".to_string(), json!(cut)),
            ("count_method".to_string(), json!("exact")),
            ("stage".to_string(), json!("generate")),
            ("error_kind".to_string(), json!("context_overflow")),
        ]),
    )
}

fn error_kind_for(error: &BackendError) -> Option<PlanErrorKind> {
    if error.code == "context_overflow" {
        return Some(PlanErrorKind::ContextOverflow);
    }
    match error.failure()? {
        BackendFailure::Oom => Some(PlanErrorKind::Oom),
        BackendFailure::PerceptionOutOfMemory => Some(PlanErrorKind::PerceptionOutOfMemory),
        BackendFailure::ArtifactMismatch => Some(PlanErrorKind::ArtifactMismatch),
        BackendFailure::AliasMismatch => Some(PlanErrorKind::AliasMismatch),
        BackendFailure::WeightHashMismatch => Some(PlanErrorKind::WeightHashMismatch),
        BackendFailure::Cancelled => Some(PlanErrorKind::Cancelled),
        BackendFailure::RestoreFailed => Some(PlanErrorKind::RestoreFailed),
        BackendFailure::BackendExited => Some(PlanErrorKind::BackendExited),
        BackendFailure::Timeout => Some(PlanErrorKind::Timeout),
    }
}


fn now_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_secs())
        .unwrap_or(0)
}

fn chat_id() -> String {
    let millis = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_millis())
        .unwrap_or(0);
    format!("chatcmpl-{millis}")
}

#[cfg(test)]
mod tests {
    use super::*;
    use async_trait::async_trait;
    use axum::body::{to_bytes, Body};
    use axum::http::{Request, StatusCode};
    use crate::state::EngineState;
    use newton_backends::MockBackend;
    use newton_core::{
        Accelerator, BackendCapabilities, BackendMetrics, CpuInfo, GenerationRequest,
        GenerationStream, GpuInfo, GpuVendor, KvCacheType, MemoryInfo,
        HardwareInfo, InferenceBackend, Metric, ModelFormat, ModelHandle, ModelLoadConfig,
        PlacementPlan, PlacementRequest, ResourceClaim, Result, DraftCounters, SpecSource,
        SpeculativePlan,
        SpeculativeIntent,
    };
    use newton_moe::disabled_plan;
    use newton_models::{ArchiveReason, ModelRecord, ModelStore, PlanOutcomeRecord};
    use std::sync::atomic::AtomicU64;
    use tower::ServiceExt;

    /// A timestamp alone can repeat inside one Windows clock tick. Add a
    /// process-wide counter so two tests never open the same SQLite file.
    static NEXT_DB: AtomicU64 = AtomicU64::new(0);

    fn test_state() -> (Arc<AppState>, std::path::PathBuf, ModelRecord) {
        let dir = newton_test_support::test_tempdir("openai");
        let unique = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|duration| duration.as_nanos())
            .unwrap_or(0);
        let seq = NEXT_DB.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        let path = dir.join(format!(
            "newton-openai-{}-{}-{seq}.db",
            std::process::id(),
            unique
        ));
        let store = ModelStore::open(&path).unwrap();
        let fixture = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../newton-models/tests/fixtures/tinymoe2m.F16.gguf");
        let record = store.import_gguf(&fixture).unwrap();
        let backend: Arc<dyn newton_core::InferenceBackend> = Arc::new(MockBackend::new());
        let mut backends = newton_backends::BackendRegistry::new();
        backends.register(backend.clone()).expect("the backend registers");
        (
            Arc::new(AppState::new(HardwareInfo::default(), backends, store, None)),
            path,
            record,
        )
    }

    /// How a scripted generation ends.
    #[derive(Clone, Copy, PartialEq, Eq)]
    enum ScriptMode {
        CloseImmediately,
        CloseOnCancel,
        CancelErrorOnCancel,
        FinishThenCloseOnCancel,
        ToolCall,
        Answer,
        /// Sleep before the first token, so the SSE layer must keep the client
        /// alive while the prefill runs.
        SlowFirstToken,
    }

    /// A backend that scripts the end of a run without a real model.
    struct ScriptedBackend {
        inner: MockBackend,
        mode: ScriptMode,
        /// Exact prompt token count the tokenizer hook reports. `None` keeps
        /// the trait default: the backend cannot count.
        prompt_token_count: std::sync::Mutex<Option<u32>>,
        /// How many times the tokenizer hook was called.
        token_calls: Arc<AtomicU32>,
        /// When set, a generation whose prompt estimate passes this fails
        /// with the backend's structured overflow, as llama-server does.
        max_prompt_tokens: Option<u32>,
        /// When set, the backend declares MTP speculation in its
        /// capabilities: Newton must load no draft and record the source.
        spec_source_mtp: bool,
        /// When set, the backend declares `speculative_decoding` (it can run
        /// a draft), without naming an in-target source.
        declares_speculative_decoding: bool,
        /// When set, the backend declares `dflash2_supported`: its build
        /// carries the DFlash2 PR and the deploy attests it.
        dflash2_supported: bool,
        /// When set, the backend declares `refusal_control`: it can apply a
        /// named refusal policy at runtime. Default false, like every
        /// capability.
        declares_refusal_control: bool,
        /// The strength-scale doc a `refusal_control` backend must carry;
        /// the registry refuses an undocumented steering backend.
        steering_doc: String,
        /// When set, overrides the inner backend's `mmap` declaration: the
        /// fit input rule differs between mmap and non-mmap backends, and
        /// the tests need both.
        declares_mmap: Option<bool>,
        /// When set to false while `spec_source_mtp` is set, the backend
        /// cannot turn its own drafting off -- the strata-poly 0.1.66 shape.
        spec_disabled_honored: bool,
        /// When set, the backend declares `reports_draft_counters`.
        reports_draft_counters: bool,
        /// When set, every Finished event carries these counters.
        reported_draft_counters: Option<DraftCounters>,
        /// When set, the backend declares the prompt-slot-cache capability.
        reports_prompt_cache: bool,
        /// When set, the backend declares `counts_locally`: the estimate
        /// gate does not apply and every prompt is counted.
        counts_locally: bool,
        /// When set, the count is derived from the content length (chars
        /// divided by this), so a client that cuts by a reported
        /// `tokens_to_cut` changes the count on the retry.
        count_from_content: Option<u32>,
        /// The slot-cache count the Finished event reports. `None` keeps the
        /// event's `None`.
        reported_prompt_cache: Option<u32>,
        generating: Arc<AtomicBool>,
        finished: Arc<AtomicBool>,
        last_max_tokens: Arc<AtomicU32>,
        last_tools: Arc<AtomicU32>,
        tool_message_ids: Arc<std::sync::Mutex<Vec<String>>>,
    }

    impl ScriptedBackend {
        fn new(mode: ScriptMode) -> Self {
            Self {
                inner: MockBackend::new(),
                mode,
                prompt_token_count: std::sync::Mutex::new(None),
                token_calls: Arc::new(AtomicU32::new(0)),
                max_prompt_tokens: None,
                spec_source_mtp: false,
                declares_speculative_decoding: false,
                dflash2_supported: false,
                declares_refusal_control: false,
                steering_doc: String::new(),
                declares_mmap: None,
                spec_disabled_honored: true,
                reports_draft_counters: false,
                reported_draft_counters: None,
                reports_prompt_cache: false,
                counts_locally: false,
                count_from_content: None,
                reported_prompt_cache: None,
                generating: Arc::new(AtomicBool::new(false)),
                finished: Arc::new(AtomicBool::new(false)),
                last_max_tokens: Arc::new(AtomicU32::new(0)),
                last_tools: Arc::new(AtomicU32::new(0)),
                tool_message_ids: Arc::new(std::sync::Mutex::new(Vec::new())),
            }
        }
    }

    #[async_trait]
    impl InferenceBackend for ScriptedBackend {
        fn name(&self) -> &str {
            self.inner.name()
        }

        fn capabilities(&self) -> BackendCapabilities {
            let mut capabilities = self.inner.capabilities();
            capabilities.exact_token_count = self
                .prompt_token_count
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .is_some()
                || self.count_from_content.is_some();
            if self.spec_source_mtp {
                capabilities.spec_source = Some(SpecSource::BackendMtp);
                capabilities.spec_disabled_honored = self.spec_disabled_honored;
            }
            capabilities.speculative_decoding =
                capabilities.speculative_decoding || self.declares_speculative_decoding;
            capabilities.dflash2_supported = self.dflash2_supported;
            capabilities.refusal_control = self.declares_refusal_control;
            if let Some(mmap) = self.declares_mmap {
                capabilities.mmap = mmap;
            }
            capabilities.refusal_control_strength_doc = self.steering_doc.clone();
            capabilities.reports_prompt_cache = self.reports_prompt_cache;
            capabilities.reports_draft_counters = self.reports_draft_counters;
            capabilities.counts_locally = self.counts_locally;
            capabilities
        }

        fn metrics(&self) -> BackendMetrics {
            self.inner.metrics()
        }

        async fn count_prompt_tokens(&self, messages: &[ChatMessage]) -> Option<u32> {
            self.token_calls.fetch_add(1, Ordering::SeqCst);
            if let Some(divisor) = self.count_from_content {
                let chars: usize = messages
                    .iter()
                    .map(|message| message.content.chars().count())
                    .sum();
                return Some(((chars / divisor as usize).max(1)) as u32);
            }
            *self
                .prompt_token_count
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
        }

        async fn detect_hardware(&self) -> Result<HardwareInfo> {
            self.inner.detect_hardware().await
        }

        async fn load_model(&self, config: ModelLoadConfig) -> Result<ModelHandle> {
            self.inner.load_model(config).await
        }

        async fn generate(
            &self,
            handle: &ModelHandle,
            request: GenerationRequest,
            cancel: CancellationToken,
        ) -> Result<GenerationStream> {
            if handle.id.is_empty() {
                return Err(BackendError::new("bad_request", "model handle is empty"));
            }
            self.last_max_tokens
                .store(request.max_tokens, Ordering::SeqCst);
            self.last_tools
                .store(request.tools.len() as u32, Ordering::SeqCst);
            if let Some(max_prompt_tokens) = self.max_prompt_tokens {
                let estimate = estimated_prompt_tokens(&request.messages);
                if estimate > max_prompt_tokens {
                    return Err(BackendError::context_overflow(
                        format!(
                            "request ({estimate} tokens) exceeds the available context size ({max_prompt_tokens} tokens)",
                        ),
                        estimate as u32,
                        max_prompt_tokens,
                    ));
                }
            }
            self.tool_message_ids
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .extend(
                    request
                        .messages
                        .iter()
                        .filter(|message| message.role == Role::Tool)
                        .filter_map(|message| message.tool_call_id.clone()),
                );
            self.generating.store(true, Ordering::SeqCst);
            let (sender, receiver) = tokio::sync::mpsc::channel::<GenerationEvent>(8);
            let request_id = format!("scripted-{}", handle.id);
            let task_id = request_id.clone();
            let cancel_for_task = cancel.clone();
            let mode = self.mode;
            let finished = self.finished.clone();
            let reported_prompt_cache = self.reported_prompt_cache;
            let reported_draft_counters = self.reported_draft_counters;
            tokio::spawn(async move {
                let _ = sender
                    .send(GenerationEvent::Started {
                        request_id: task_id.clone(),
                    })
                    .await;
                match mode {
                    ScriptMode::CloseImmediately => {}
                    ScriptMode::CloseOnCancel => {
                        cancel_for_task.cancelled().await;
                    }
                    ScriptMode::CancelErrorOnCancel => {
                        cancel_for_task.cancelled().await;
                        let _ = sender
                            .send(GenerationEvent::Error {
                                request_id: task_id,
                                error: BackendError::cancelled(),
                            })
                            .await;
                    }
                    ScriptMode::Answer => {
                        for (index, text) in ["It is ", "22 C."].into_iter().enumerate() {
                            let _ = sender
                                .send(GenerationEvent::Token {
                                    request_id: task_id.clone(),
                                    text: text.to_string(),
                                    index: index as u32,
                                })
                                .await;
                        }
                        let _ = sender
                            .send(GenerationEvent::Finished {
                                request_id: task_id,
                                finish_reason: FinishReason::Stop,
                                prompt_tokens: Some(1),
                                completion_tokens: 2,
                                prompt_tokens_cached: reported_prompt_cache,
                                draft_counters: reported_draft_counters,
                            })
                            .await;
                        finished.store(true, Ordering::SeqCst);
                    }
                    ScriptMode::SlowFirstToken => {
                        tokio::time::sleep(std::time::Duration::from_secs(6)).await;
                        for (index, text) in ["It is ", "22 C."].into_iter().enumerate() {
                            let _ = sender
                                .send(GenerationEvent::Token {
                                    request_id: task_id.clone(),
                                    text: text.to_string(),
                                    index: index as u32,
                                })
                                .await;
                        }
                        let _ = sender
                            .send(GenerationEvent::Finished {
                                request_id: task_id,
                                finish_reason: FinishReason::Stop,
                                prompt_tokens: Some(1),
                                completion_tokens: 2,
                                prompt_tokens_cached: None,
                            draft_counters: None
                            })
                            .await;
                        finished.store(true, Ordering::SeqCst);
                    }
                    ScriptMode::ToolCall => {
                        let _ = sender
                            .send(GenerationEvent::ToolCall {
                                request_id: task_id.clone(),
                                call: json!({
                                    "id": "call_1",
                                    "type": "function",
                                    "function": {
                                        "name": "get_weather",
                                        "arguments": "{\"city\":\"Lisbon\"}"
                                    }
                                }),
                            })
                            .await;
                        let _ = sender
                            .send(GenerationEvent::Finished {
                                request_id: task_id,
                                finish_reason: FinishReason::Stop,
                                prompt_tokens: Some(1),
                                completion_tokens: 1,
                                prompt_tokens_cached: None,
                            draft_counters: None
                            })
                            .await;
                        finished.store(true, Ordering::SeqCst);
                    }
                    ScriptMode::FinishThenCloseOnCancel => {
                        let _ = sender
                            .send(GenerationEvent::Finished {
                                request_id: task_id,
                                finish_reason: FinishReason::Stop,
                                prompt_tokens: Some(1),
                                completion_tokens: 1,
                                prompt_tokens_cached: None,
                            draft_counters: None
                            })
                            .await;
                        finished.store(true, Ordering::SeqCst);
                        cancel_for_task.cancelled().await;
                    }
                }
                // Drop the sender without a Finished event.
            });
            Ok(GenerationStream::new(request_id, receiver, cancel))
        }

        async fn unload_model(&self, handle: ModelHandle) -> Result<()> {
            self.inner.unload_model(handle).await
        }
    }

    fn loaded(backend: Arc<dyn newton_core::InferenceBackend>, record: ModelRecord) -> LoadedModel {
        let plan = PlacementPlan {
            backend: "mock".to_string(),
            model_id: record.id,
            variant_id: None,
            profile_id: None,
            gpu_layers: 0,
            total_layers: 1,
            context_tokens: 4096,
            threads: 1,
            mmap: true,
            managed_memory: false,
            speculative_decoding: false,
            kv_cache_bytes: 0,
            kv_on_ssd_bytes: 0,
            claim: ResourceClaim {
                vram_bytes: 0,
                ram_bytes: 0,
                expert_cache_bytes: 0,
            },
            draft_claim: None,
            streaming_claim: None,
            expert_routing: None,
            kv_offload: None,
            kv_cache_type: KvCacheType::F16,
            kv_host_bytes: 0,
            warnings: Vec::new(),
        };
        let artifact_id = format!("sha256:{}", record.sha256);
        LoadedModel {
            record,
            plan,
            backend_name: "mock".to_string(),
            handle: ModelHandle {
                id: "mock-1".to_string(),
            },
            backend,
            reservation_id: "r1".to_string(),
            variant_id: None,
            artifact_id,
            refusal_policy: None,
            moe_plan: disabled_plan("test"),
            moe_plan_id: None,
            draft_handle: None,
            draft_backend: None,
            draft_artifact_id: None,
            draft_plan: None,
        }
    }

    /// A loaded model whose draft plan carries the given speculative plan,
    /// for tests that drive the row through the guard's finish path.
    fn loaded_with_plan(
        backend: Arc<dyn newton_core::InferenceBackend>,
        record: ModelRecord,
        draft_plan: SpeculativePlan,
    ) -> LoadedModel {
        let mut loaded = loaded(backend, record);
        loaded.draft_plan = Some(draft_plan);
        loaded
    }

    fn chat_request(stream: bool) -> Request<Body> {
        let request = json!({
            "model": "mock",
            "messages": [{ "role": "user", "content": "hello" }],
            "stream": stream,
            "max_tokens": 8,
        });
        Request::builder()
            .method("POST")
            .uri("/v1/chat/completions")
            .header("content-type", "application/json")
            .body(Body::from(request.to_string()))
            .unwrap()
    }

    /// A chat request that offers one tool, so the reply shapes can be checked.
    fn tool_request(stream: bool) -> Request<Body> {
        let request = json!({
            "model": "mock",
            "messages": [{ "role": "user", "content": "weather in Lisbon?" }],
            "stream": stream,
            "tools": [{
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "parameters": { "type": "object", "properties": {} }
                }
            }],
        });
        Request::builder()
            .method("POST")
            .uri("/v1/chat/completions")
            .header("content-type", "application/json")
            .body(Body::from(request.to_string()))
            .unwrap()
    }

    fn cancel_request() -> Request<Body> {
        Request::builder()
            .method("POST")
            .uri("/v1/newton/cancel")
            .body(Body::empty())
            .unwrap()
    }

    async fn wait_until(mut ready: impl FnMut() -> bool, message: &str) {
        let deadline = tokio::time::Instant::now() + std::time::Duration::from_secs(2);
        while !ready() {
            assert!(tokio::time::Instant::now() < deadline, "{message}");
            tokio::time::sleep(std::time::Duration::from_millis(5)).await;
        }
    }

    fn inference_row(state: &Arc<AppState>) -> PlanOutcomeRecord {
        let outcomes = state.models.list_plan_outcomes(10).unwrap();
        let rows: Vec<_> = outcomes
            .into_iter()
            .filter(|row| row.stage != "admission")
            .collect();
        assert_eq!(rows.len(), 1, "one inference row");
        rows.into_iter().next().unwrap()
    }

    fn rejected_row(state: &Arc<AppState>) -> PlanOutcomeRecord {
        state
            .models
            .list_plan_outcomes(10)
            .unwrap()
            .into_iter()
            .find(|row| row.status == "rejected")
            .expect("one rejected admission row")
    }

    fn cleanup(state: Arc<AppState>, db_path: &std::path::Path) {
        drop(state);
        let _ = std::fs::remove_file(db_path);
        let _ = std::fs::remove_file(format!("{}-wal", db_path.display()));
        let _ = std::fs::remove_file(format!("{}-shm", db_path.display()));
    }

    #[test]
    fn requested_or_profile_max_tokens_win_and_stay_in_range() {
        // The context minus the prompt is the ceiling for every cap.
        assert_eq!(resolve_max_tokens(Some(64), None, 32_768, 0), 64);
        assert_eq!(resolve_max_tokens(None, Some(2_048), 32_768, 0), 2_048);
        assert_eq!(resolve_max_tokens(Some(0), None, 32_768, 0), 1);
        // Without a request or a profile, the model gets the rest of its
        // context, not a fixed 8,192.
        assert_eq!(resolve_max_tokens(None, None, 32_768, 1_000), 31_768);
        // A cap never exceeds the context, even when the request asks for it.
        assert_eq!(resolve_max_tokens(Some(40_000), None, 32_768, 1_000), 31_768);
        // A prompt that fills the context leaves at least one token.
        assert_eq!(resolve_max_tokens(None, None, 4_096, 4_096), 1);
    }

    #[test]
    fn a_swapped_model_or_smaller_context_is_not_ready() {
        assert!(load_still_matches(Some(2), 2, 8192, 8000, 32_768));
        assert!(load_still_matches(None, 3, 8192, 8000, 32_768));
        assert!(!load_still_matches(Some(2), 3, 8192, 8000, 32_768));
        assert!(!load_still_matches(Some(2), 2, 8192, 9000, 32_768));
        assert!(!load_still_matches(None, 3, 8192, 9000, 32_768));
        // A plan already at the model's largest context is final: a prompt
        // the estimate claims will not fit goes to the backend, which counts
        // for itself.
        assert!(load_still_matches(None, 3, 32_768, 40_000, 32_768));
    }

    #[tokio::test]
    async fn a_load_is_rejected_while_a_run_is_active_and_keeps_the_engine_on() {
        let (state, db_path, record) = test_state();
        let backend: Arc<dyn newton_core::InferenceBackend> = Arc::new(MockBackend::new());
        let loaded = loaded(backend, record.clone());
        let run = RunGuard::start(&state, &loaded, None, CancellationToken::new()).unwrap();

        let error = match state
            .load_model(record, Profile::Balanced, None, false)
            .await
        {
            Ok(_) => panic!("a load must not start while a run is active"),
            Err(error) => error,
        };
        assert_eq!(error.status, StatusCode::CONFLICT);
        assert_eq!(state.engine_state().await, EngineState::On);

        drop(run);
        cleanup(state, &db_path);
    }

    #[tokio::test]
    async fn a_context_grow_while_a_run_is_active_is_a_429_with_retry_after() {
        let (state, db_path, _record) = test_state();
        let dir = db_path.parent().unwrap();
        // The fixture's own context is too small to grow within; a copy that
        // declares 8,192 gives the prompt room between the 4,096 plan and the
        // 8,192 performance target.
        let record = state
            .models
            .import_gguf(&model_with_context(dir, "Cc", 8_192))
            .unwrap();
        let backend: Arc<dyn newton_core::InferenceBackend> = Arc::new(MockBackend::new());
        let loaded_model = loaded(backend, record);
        let run = RunGuard::start(&state, &loaded_model, None, CancellationToken::new()).unwrap();
        *state.loaded.write().await = Some(loaded_model);

        // The test model loads with a 4,096-token context; a prompt far past
        // it needs a grow, and the active run must defer it, not fail it.
        let request = json!({
            "model": "mock",
            "messages": [{ "role": "user", "content": "x".repeat(16_000) }],
            "stream": false,
            "max_tokens": 8,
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
        assert_eq!(response.status(), StatusCode::TOO_MANY_REQUESTS);
        assert_eq!(
            response
                .headers()
                .get("retry-after")
                .and_then(|value| value.to_str().ok()),
            Some("30"),
            "the client needs a retry-after it can honor: the slow-engine value (RFC 5.3), not a fast queue's"
        );
        let body = to_bytes(response.into_body(), 64 * 1024).await.unwrap();
        let value: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(value["error"]["code"], "context_grow_required");

        let row = rejected_row(&state);
        assert_eq!(row.stage, "admission");
        assert_eq!(
            row.error_kind.as_deref(),
            Some("context_grow_required"),
            "the deferral must leave a canonical admission row"
        );

        drop(run);
        cleanup(state, &db_path);
    }

    #[tokio::test]
    async fn a_model_switch_while_a_run_is_active_is_a_429_with_retry_after() {
        let (state, db_path, _record) = test_state();
        let dir = db_path.parent().unwrap();
        // The fixture names itself "Hf", so each copy takes a two-letter name
        // of the same length, and the store keeps two records.
        let first = state
            .models
            .import_gguf(&model_with_context(dir, "Aa", 8_192))
            .unwrap();
        let second = state
            .models
            .import_gguf(&model_with_context(dir, "Bb", 8_192))
            .unwrap();
        assert_ne!(first.id, second.id, "the switch must name another model");
        let backend: Arc<dyn newton_core::InferenceBackend> = Arc::new(MockBackend::new());
        let loaded_model = loaded(backend, first);
        let run = RunGuard::start(&state, &loaded_model, None, CancellationToken::new()).unwrap();
        *state.loaded.write().await = Some(loaded_model);

        let request = json!({
            "model": second.name,
            "messages": [{ "role": "user", "content": "hello" }],
            "stream": false,
            "max_tokens": 8,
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
        assert_eq!(response.status(), StatusCode::TOO_MANY_REQUESTS);
        let body = to_bytes(response.into_body(), 64 * 1024).await.unwrap();
        let value: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(value["error"]["code"], "model_switch_in_progress");

        let row = rejected_row(&state);
        assert_eq!(row.stage, "admission");
        assert_eq!(
            row.error_kind.as_deref(),
            Some("model_switch_in_progress")
        );

        drop(run);
        cleanup(state, &db_path);
    }

    #[tokio::test]
    async fn an_estimate_overshoot_tries_the_performance_profile_instead_of_refusing() {
        let (state, db_path) = roomy_state();
        let dir = db_path.parent().unwrap();
        let record = state
            .models
            .import_gguf(&model_with_context(dir, "Ee", 8_192))
            .unwrap();
        // The loaded handle must be the registry's own instance: state.loaded
        // is a cache of the registry, and a foreign instance is a divergence
        // the load path now rejects.
        let backend = state
            .backends
            .select(ModelFormat::Gguf, Accelerator::Cpu)
            .expect("the mock backend is registered");
        *state.loaded.write().await = Some(loaded(backend, record));

        // The characters-over-three estimate overshoots the largest
        // context, but only an exact tokenizer count may refuse a request.
        // The mock cannot count, so the engine tries and the backend
        // decides.
        let request = json!({
            "messages": [{ "role": "user", "content": "x".repeat(60_000) }],
            "stream": false,
            "max_tokens": 8,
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

        cleanup(state, &db_path);
    }

    #[tokio::test]
    async fn exact_overflow_body_tokens_to_cut_arithmetic() {
        let (state, db_path) = roomy_state();
        let dir = db_path.parent().unwrap();
        let record = state
            .models
            .import_gguf(&model_with_context(dir, "Ff", 8_192))
            .unwrap();
        let scripted = ScriptedBackend::new(ScriptMode::Answer);
        let token_calls = scripted.token_calls.clone();
        *scripted
            .prompt_token_count
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner()) = Some(40_000);
        let backend: Arc<dyn InferenceBackend> = Arc::new(scripted);
        *state.loaded.write().await = Some(loaded(backend, record));

        let request = json!({
            "messages": [{ "role": "user", "content": "x".repeat(60_000) }],
            "stream": false,
            "max_tokens": 8,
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
        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
        let body = to_bytes(response.into_body(), 64 * 1024).await.unwrap();
        let value: Value = serde_json::from_slice(&body).unwrap();
        let error = &value["error"];
        assert_eq!(error["code"], "context_overflow");
        assert_eq!(error["error_kind"], "context_overflow");
        assert_eq!(error["stage"], "admission");
        assert_eq!(error["count_method"], "exact");
        let prompt_tokens = error["prompt_tokens"].as_u64().unwrap();
        let context_limit = error["context_limit"].as_u64().unwrap();
        let tokens_to_cut = error["tokens_to_cut"].as_u64().unwrap();
        assert_eq!(prompt_tokens, 40_000);
        assert_eq!(context_limit, 8_192);
        assert_eq!(
            prompt_tokens + 8 - context_limit,
            tokens_to_cut,
            "the client cuts by requirement minus limit: prompt plus the reserved reply"
        );
        assert!(error["outcome_id"].is_u64(), "the body names its row");

        cleanup(state, &db_path);
    }

    #[tokio::test]
    async fn boundary_prompt_one_over_reply_reservation_refuses_with_one_cut() {
        let (state, db_path) = roomy_state();
        let dir = db_path.parent().unwrap();
        // The ceiling is exactly 65,536: the GGUF declares it and the
        // performance target caps there. A prompt of ceiling - max_tokens + 1
        // fits the context alone, so only the requirement arithmetic can
        // catch it: 61,441 + 4,096 = 65,537, one token over.
        let record = state
            .models
            .import_gguf(&model_with_context(dir, "Bq", 65_536))
            .unwrap();
        let scripted = ScriptedBackend::new(ScriptMode::Answer);
        *scripted
            .prompt_token_count
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner()) = Some(61_441);
        let backend: Arc<dyn InferenceBackend> = Arc::new(scripted);
        *state.loaded.write().await = Some(loaded(backend, record));

        let request = json!({
            "messages": [{ "role": "user", "content": "x".repeat(70_000) }],
            "stream": false,
            "max_tokens": 4_096,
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
        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
        let body = to_bytes(response.into_body(), 64 * 1024).await.unwrap();
        let value: Value = serde_json::from_slice(&body).unwrap();
        let error = &value["error"];
        // The per-model ceiling check fires, not the fit gate: the honest
        // answer is "cut one token or lower max_tokens", not a confusing
        // largest_fitting_context from the VRAM arithmetic.
        assert_eq!(error["code"], "context_overflow");
        assert_eq!(error["error_kind"], "context_overflow");
        assert_eq!(error["stage"], "admission");
        assert_eq!(error["count_method"], "exact");
        assert_eq!(error["prompt_tokens"], 61_441);
        assert_eq!(error["context_limit"], 65_536);
        assert_eq!(error["tokens_to_cut"], 1);
        assert!(error["message"].as_str().unwrap().contains("max_tokens"));

        cleanup(state, &db_path);
    }

    #[tokio::test]
    async fn tokens_to_cut_uses_the_requirement_at_the_seventy_k_magnitude() {
        // The live 70,666 case, under the requirement arithmetic: the old
        // prompt-only body said 5,130 (70,666 - 65,536); the requirement
        // body says 9,226 (70,666 + 4,096 - 65,536), and only the
        // requirement number lets a retry with the same max_tokens pass.
        let (state, db_path) = roomy_state();
        let dir = db_path.parent().unwrap();
        let record = state
            .models
            .import_gguf(&model_with_context(dir, "Ck", 65_536))
            .unwrap();
        let scripted = ScriptedBackend::new(ScriptMode::Answer);
        *scripted
            .prompt_token_count
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner()) = Some(70_666);
        let backend: Arc<dyn InferenceBackend> = Arc::new(scripted);
        *state.loaded.write().await = Some(loaded(backend, record));

        let request = json!({
            "messages": [{ "role": "user", "content": "x".repeat(220_000) }],
            "stream": false,
            "max_tokens": 4_096,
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
        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
        let body = to_bytes(response.into_body(), 64 * 1024).await.unwrap();
        let value: Value = serde_json::from_slice(&body).unwrap();
        let error = &value["error"];
        assert_eq!(error["code"], "context_overflow");
        assert_eq!(error["prompt_tokens"], 70_666);
        assert_eq!(error["context_limit"], 65_536);
        assert_eq!(error["tokens_to_cut"], 9_226);

        cleanup(state, &db_path);
    }

    async fn models_body(state: &Arc<AppState>) -> Value {
        let body = openai_body(state, "/v1/models").await;
        // The OpenAI shape and nothing else: a strict client SDK reads
        // {object, data} and must never meet a Newton-only key. Key order
        // is insertion order; the pin is the SET, not the sequence.
        let mut keys: Vec<&String> = body.as_object().unwrap().keys().collect();
        keys.sort();
        assert_eq!(keys, ["data", "object"], "the response is object+data only: {body}");
        body
    }

    async fn archived_body(state: &Arc<AppState>) -> Value {
        openai_body(state, "/v1/newton/models/archived").await
    }

    async fn openai_body(state: &Arc<AppState>, uri: &str) -> Value {
        let response = crate::app(state.clone())
            .oneshot(
                Request::builder()
                    .uri(uri)
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let body = to_bytes(response.into_body(), 256 * 1024).await.unwrap();
        serde_json::from_slice(&body).unwrap()
    }

    #[tokio::test]
    async fn archiving_a_loaded_model_keeps_its_id_visible_until_unloaded() {
        let (state, db_path) = roomy_state();
        let dir = db_path.parent().unwrap();
        let record = state
            .models
            .import_gguf(&model_with_context(dir, "Ct", 8_192))
            .unwrap();
        let backend: Arc<dyn InferenceBackend> = Arc::new(MockBackend::new());
        *state.loaded.write().await = Some(loaded(backend, record.clone()));
        state.models.archive_model(
            record.id,
            &ArchiveReason::TemporarilyUnavailable,
        ).unwrap();

        // The archive is retirement, not termination: the loaded model's id
        // stays in `data` so mid-stream retries resolve, marked archived.
        let body = models_body(&state).await;
        let data = body["data"].as_array().unwrap();
        let row = data
            .iter()
            .find(|entry| entry["id"] == record.name)
            .expect("the loaded archived model stays visible");
        assert_eq!(row["archived"], true);
        assert_eq!(row["loaded"], true);

        // Once it unloads, the id leaves `data` for the archived endpoint.
        *state.loaded.write().await = None;
        let body = models_body(&state).await;
        let data = body["data"].as_array().unwrap();
        assert!(data.iter().all(|entry| entry["id"] != record.name));
        let archived = archived_body(&state).await["data"]
            .as_array()
            .unwrap()
            .clone();
        assert_eq!(archived.len(), 1);
        cleanup(state, &db_path);
    }

    #[tokio::test]
    async fn chat_against_archived_profile_is_refused_with_model_archived() {
        let (state, db_path) = roomy_state();
        let dir = db_path.parent().unwrap();
        let record = state
            .models
            .import_gguf(&model_with_context(dir, "Cu", 8_192))
            .unwrap();
        let profile = newton_core::ModelProfile {
            id: "profile-archived-chat".to_string(),
            name: "Archived profile".to_string(),
            model_id: record.id,
            variant_id: None,
            variant: newton_core::ModelVariant::Native,
            system_prompt: String::new(),
            generation: Default::default(),
            runtime: Default::default(),
            metadata: Default::default(),
            tool_permissions: vec![],
            refusal_policy: newton_core::RefusalPolicy::Native,
        };
        state.models.upsert_profile(&profile).unwrap();
        state.models.archive_model(
            record.id,
            &ArchiveReason::DoesNotFitHardware {
                weights_bytes: 19_534_297_600,
                usable_vram_bytes: 14_384_062_464,
                measured_at: 1_765_603_200,
            },
        ).unwrap();
        assert_eq!(state.models.profile_active("profile-archived-chat").unwrap(), Some(false));

        // A load that goes through the archived model's record refuses at
        // admission with the typed reason, whichever path named it.
        let error = state
            .load_model_with_placement(
                record.clone(),
                Profile::Balanced,
                None,
                false,
                None,
                PlacementRequest::default(),
                None,
            )
            .await
            .err()
            .expect("an archived model refuses");
        assert_eq!(error.code, "model_archived");
        cleanup(state, &db_path);
    }

    #[tokio::test]
    async fn unarchive_reinstates_the_id_and_profile() {
        let (state, db_path) = roomy_state();
        let dir = db_path.parent().unwrap();
        let record = state
            .models
            .import_gguf(&model_with_context(dir, "Cv", 8_192))
            .unwrap();
        let profile = newton_core::ModelProfile {
            id: "profile-reinstate".to_string(),
            name: "Reinstated profile".to_string(),
            model_id: record.id,
            variant_id: None,
            variant: newton_core::ModelVariant::Native,
            system_prompt: String::new(),
            generation: Default::default(),
            runtime: Default::default(),
            metadata: Default::default(),
            tool_permissions: vec![],
            refusal_policy: newton_core::RefusalPolicy::Native,
        };
        state.models.upsert_profile(&profile).unwrap();
        state.models.archive_model(
            record.id,
            &ArchiveReason::TemporarilyUnavailable,
        ).unwrap();
        assert_eq!(state.models.profile_active("profile-reinstate").unwrap(), Some(false));

        let response = crate::app(state.clone())
            .oneshot(
                Request::builder()
                    .method("DELETE")
                    .uri(format!("/v1/newton/models/{}/archive", record.id))
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);

        let body = models_body(&state).await;
        assert!(
            archived_body(&state).await["data"]
                .as_array()
                .unwrap()
                .is_empty(),
            "the unarchive empties the archived endpoint"
        );
        assert!(
            body["data"]
                .as_array()
                .unwrap()
                .iter()
                .any(|entry| entry["id"] == record.name),
            "the id is back in data"
        );
        assert_eq!(
            state.models.profile_active("profile-reinstate").unwrap(),
            Some(true),
            "the profile comes back active"
        );
        cleanup(state, &db_path);
    }

    #[tokio::test]
    async fn archived_model_is_not_listed_in_openai_models() {
        let (state, db_path) = roomy_state();
        let dir = db_path.parent().unwrap();
        let record = state
            .models
            .import_gguf(&model_with_context(dir, "Cn", 8_192))
            .unwrap();
        state.models.archive_model(record.id, &ArchiveReason::DoesNotFitHardware { weights_bytes: 19_534_297_600, usable_vram_bytes: 14_384_062_464, measured_at: 0 }).unwrap();

        let body = models_body(&state).await;
        let data = body["data"].as_array().unwrap();
        assert!(
            data.iter().all(|entry| entry["id"] != record.name),
            "an archived model must not answer /v1/models: {data:?}"
        );
        cleanup(state, &db_path);
    }

    #[tokio::test]
    async fn archived_model_load_is_refused_with_model_archived() {
        let (state, db_path) = roomy_state();
        let dir = db_path.parent().unwrap();
        let record = state
            .models
            .import_gguf(&model_with_context(dir, "Co", 8_192))
            .unwrap();
        state.models.archive_model(record.id, &ArchiveReason::DoesNotFitHardware { weights_bytes: 19_534_297_600, usable_vram_bytes: 14_384_062_464, measured_at: 0 }).unwrap();

        let request = json!({
            "model": record.name,
            "messages": [{ "role": "user", "content": "hello" }],
            "stream": false,
            "max_tokens": 8,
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
        assert_eq!(response.status(), StatusCode::CONFLICT);
        let body = to_bytes(response.into_body(), 64 * 1024).await.unwrap();
        let value: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(value["error"]["code"], "model_archived");
        assert!(value["error"]["message"]
            .as_str()
            .unwrap()
            .contains("archived"));
        cleanup(state, &db_path);
    }

    #[tokio::test]
    async fn unarchive_restores_visibility_and_loadability() {
        let (state, db_path) = roomy_state();
        let dir = db_path.parent().unwrap();
        let record = state
            .models
            .import_gguf(&model_with_context(dir, "Cp", 8_192))
            .unwrap();
        state.models.archive_model(record.id, &ArchiveReason::DoesNotFitHardware { weights_bytes: 19_534_297_600, usable_vram_bytes: 14_384_062_464, measured_at: 0 }).unwrap();
        state.models.unarchive_model(record.id).unwrap();

        let body = models_body(&state).await;
        let data = body["data"].as_array().unwrap();
        assert!(
            data.iter().any(|entry| entry["id"] == record.name),
            "an unarchived model is listable again: {data:?}"
        );
        assert!(
            archived_body(&state).await["data"]
                .as_array()
                .unwrap()
                .is_empty()
        );

        // Loadability: the chat no longer refuses with model_archived. The
        // mock registry loads it and the answer is 200.
        let request = json!({
            "model": record.name,
            "messages": [{ "role": "user", "content": "hello" }],
            "stream": false,
            "max_tokens": 8,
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
        assert_eq!(
            response.status(),
            StatusCode::OK,
            "unarchive must restore loadability"
        );
        cleanup(state, &db_path);
    }

    #[tokio::test]
    async fn archived_model_still_appears_in_the_archived_section_with_fit_verdict() {
        let (state, db_path) = roomy_state();
        let dir = db_path.parent().unwrap();
        let record = state
            .models
            .import_gguf(&model_with_context(dir, "Cq", 8_192))
            .unwrap();
        let reason = ArchiveReason::DoesNotFitHardware { weights_bytes: 19_534_297_600, usable_vram_bytes: 14_384_062_464, measured_at: 1_765_603_200 };
        state.models.archive_model(record.id, &reason).unwrap();

        let body = archived_body(&state).await;
        let archived = body["data"].as_array().unwrap();
        assert_eq!(archived.len(), 1, "the archived section lists the model");
        assert_eq!(archived[0]["id"], record.name);
        assert_eq!(archived[0]["archived"], true);
        assert_eq!(
            archived[0]["archived_because"],
            serde_json::to_value(&reason).unwrap()
        );
        assert_eq!(archived[0]["loaded"], false);
        cleanup(state, &db_path);
    }

    #[tokio::test]
    async fn quant_bearing_ids_name_the_artifact_not_the_row() {
        let (state, db_path) = roomy_state();
        let dir = db_path.parent().unwrap();
        // Two artifacts of the same model name in the same quant: their ids
        // must carry the short SHA, because a bare `name@quant` would be
        // ambiguous and a row number would shift on re-import.
        // Same name, same quant, different bytes: a re-import cannot collide
        // with the store's sha dedup, so the ids must carry the short SHA.
        let second_path = dir.join("Cr-second.gguf");
        std::fs::rename(model_with_context(dir, "Cr", 8_192), &second_path).unwrap();
        let first_path = model_with_context(dir, "Cr", 16_384);
        let first = state.models.import_gguf(&first_path).unwrap();
        let second = state.models.import_gguf(&second_path).unwrap();
        assert_ne!(first.sha256, second.sha256, "different files, same name");

        let body = models_body(&state).await;
        let data = body["data"].as_array().unwrap();
        let ids: Vec<&str> = data
            .iter()
            .filter(|entry| entry["id"].as_str().unwrap_or("").starts_with("Cr"))
            .map(|entry| entry["id"].as_str().unwrap())
            .collect();
        assert_eq!(ids.len(), 2, "both artifacts are listed: {ids:?}");
        // The freeze rule: the first import took the bare name and keeps it;
        // the second gets the quant-bearing id and never claims the bare one.
        assert!(
            ids.contains(&"Cr") && ids.contains(&"Cr@F16"),
            "bare stays frozen to the first artifact, the second takes @quant: {ids:?}"
        );

        // A third same-name import cannot claim the bare id either, and its
        // quant now collides with the second's, so it takes the SHA form.
        let third_path = dir.join("Cr-third.gguf");
        std::fs::rename(model_with_context(dir, "Cr", 24_576), &third_path).unwrap();
        let third = state.models.import_gguf(&third_path).unwrap();
        assert_ne!(third.sha256, second.sha256);
        let body = models_body(&state).await;
        let data = body["data"].as_array().unwrap();
        let ids: Vec<&str> = data
            .iter()
            .filter(|entry| entry["id"].as_str().unwrap_or("").starts_with("Cr"))
            .map(|entry| entry["id"].as_str().unwrap())
            .collect();
        assert_eq!(ids.len(), 3, "all three are listed: {ids:?}");
        assert!(
            ids.iter().any(|id| id.starts_with("Cr@F16#")),
            "the colliding quant takes the SHA form: {ids:?}"
        );
        assert_eq!(
            ids.iter().filter(|id| **id == "Cr").count(),
            1,
            "the bare id is still held by exactly the frozen artifact"
        );

        // A unique name keeps its bare id: no suffix noise.
        let _ = state
            .models
            .import_gguf(&model_with_context(dir, "Cs", 8_192))
            .unwrap();
        let body = models_body(&state).await;
        let data = body["data"].as_array().unwrap();
        assert!(
            data.iter().any(|entry| entry["id"] == "Cs"),
            "a unique name keeps its bare id: {data:?}"
        );
        cleanup(state, &db_path);
    }

    #[tokio::test]
    async fn tokens_to_cut_retry_succeeds() {
        // The exact analog of largest_fitting_context_retries_successfully,
        // at the API level: read tokens_to_cut, cut exactly that many
        // tokens, retry with the same max_tokens, get 200. A mixed
        // arithmetic (prompt-only in one path, requirement in another)
        // would send an agent into a refusal loop; this test is the guard.
        let (state, db_path) = roomy_state();
        let dir = db_path.parent().unwrap();
        let record = state
            .models
            .import_gguf(&model_with_context(dir, "Cl", 8_192))
            .unwrap();
        let mut scripted = ScriptedBackend::new(ScriptMode::Answer);
        // One char per token, so cutting chars cuts tokens one for one.
        scripted.count_from_content = Some(1);
        scripted.counts_locally = true;
        let backend: Arc<dyn InferenceBackend> = Arc::new(scripted);
        // The grow on the retry loads through the registry, so the registry
        // must hold the counting backend, and the hardware must admit an
        // 8,192-token KV cache.
        let db_file = db_path.clone();
        drop(state);
        let store = ModelStore::open(&db_file).unwrap();
        let mut backends = newton_backends::BackendRegistry::new();
        backends.register(backend.clone()).expect("the backend registers");
        let hardware = HardwareInfo {
            memory: newton_core::MemoryInfo {
                total_bytes: 64 * 1024 * 1024 * 1024,
                available_bytes: 60 * 1024 * 1024 * 1024,
            },
            ..Default::default()
        };
        let state = Arc::new(AppState::new(hardware, backends, store, None));
        *state.loaded.write().await = Some(loaded(backend, record));

        let send = |state: &Arc<AppState>, content_len: usize| {
            let state = state.clone();
            async move {
                let request = json!({
                    "messages": [{ "role": "user", "content": "x".repeat(content_len) }],
                    "stream": false,
                    "max_tokens": 512,
                });
                crate::app(state)
                    .oneshot(
                        Request::builder()
                            .method("POST")
                            .uri("/v1/chat/completions")
                            .header("content-type", "application/json")
                            .body(Body::from(request.to_string()))
                            .unwrap(),
                    )
                    .await
                    .unwrap()
            }
        };

        // 10,000 chars count as 10,000 tokens; the requirement 10,512
        // overshoots the 8,192 ceiling by 2,320.
        let first = send(&state, 10_000).await;
        assert_eq!(first.status(), StatusCode::BAD_REQUEST);
        let body = to_bytes(first.into_body(), 64 * 1024).await.unwrap();
        let value: Value = serde_json::from_slice(&body).unwrap();
        let error = &value["error"];
        assert_eq!(error["code"], "context_overflow");
        let cut = error["tokens_to_cut"].as_u64().unwrap();
        assert_eq!(cut, 2_320, "the requirement arithmetic: 10,000 + 512 - 8,192");

        // Cut exactly tokens_to_cut tokens and retry with the same
        // max_tokens: 7,680 + 512 = 8,192, which admits.
        let retry = send(&state, 10_000 - cut as usize).await;
        assert_eq!(retry.status(), StatusCode::OK, "one cut must be enough");

        cleanup(state, &db_path);
    }

    #[tokio::test]
    async fn backend_mtp_load_disables_the_draft_and_records_spec_source() {
        // The registry must hold the MTP-declaring backend: the load path
        // resolves its capabilities from the registry.
        let dir = newton_test_support::test_tempdir("mtp-contract");
        let unique = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|duration| duration.as_nanos())
            .unwrap_or(0);
        let db_path = dir.join(format!("newton-mtp-{unique}.db"));
        let store = ModelStore::open(&db_path).unwrap();
        let record = store.import_gguf(&model_with_context(&dir, "Hh", 8_192)).unwrap();
        let scripted = ScriptedBackend::new(ScriptMode::Answer);
        let mut scripted = scripted;
        scripted.spec_source_mtp = true;
        let backend: Arc<dyn InferenceBackend> = Arc::new(scripted);
        let mut backends = newton_backends::BackendRegistry::new();
        backends.register(backend).expect("the backend registers");
        let hardware = HardwareInfo {
            memory: newton_core::MemoryInfo {
                total_bytes: 64 * 1024 * 1024 * 1024,
                available_bytes: 60 * 1024 * 1024 * 1024,
            },
            ..Default::default()
        };
        let state = Arc::new(AppState::new(hardware, backends, store, None));

        let loaded = state
            .load_model(record.clone(), Profile::Balanced, None, false)
            .await
            .unwrap();
        let plan = loaded.draft_plan.expect("the mtp plan is recorded");
        assert_eq!(
            plan.intent,
            SpeculativeIntent::DontCare,
            "backend-managed mtp is never a draft load"
        );
        assert_eq!(plan.spec_source, Some(SpecSource::BackendMtp));
        assert_eq!(loaded.draft_handle, None);

        let response = chat(&state, &record.name, "hello").await;
        assert_eq!(response.status(), StatusCode::OK);
        let rows = state.models.list_plan_outcomes(10).unwrap();
        let row = rows
            .iter()
            .find(|row| row.stage == "generate")
            .expect("the run must own a row");
        assert_eq!(row.status, "ok");
        assert_eq!(row.spec_source.as_deref(), Some("backend_mtp"));
        assert_eq!(
            row.spec_lossless,
            Some(false),
            "a plan always records the flag, never leaves it implied"
        );

        cleanup(state, &db_path);
    }

    #[tokio::test]
    async fn dflash2_intent_with_capability_off_refuses_at_admission() {
        // The deployment's build does not carry the DFlash2 PR. An Enabled
        // request naming BackendDflash2 is refused at admission with the
        // typed reason -- never silently draft-less while embedded MTP (or
        // nothing) answers and the row reads as if DFlash2 ran.
        // The registry must hold the backend: the load path resolves its
        // capabilities from the registry, and the refusal is a typed
        // admission event, not a stray error.
        let dir = newton_test_support::test_tempdir("dflash2-off");
        let unique = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|duration| duration.as_nanos())
            .unwrap_or(0);
        let db_path = dir.join(format!("newton-dflash2-off-{unique}.db"));
        let store = ModelStore::open(&db_path).unwrap();
        let record = store.import_gguf(&model_with_context(&dir, "St", 8_192)).unwrap();
        let scripted = ScriptedBackend::new(ScriptMode::Answer);
        let mut scripted = scripted;
        scripted.declares_speculative_decoding = true;
        scripted.dflash2_supported = false;
        let backend: Arc<dyn InferenceBackend> = Arc::new(scripted);
        let mut backends = newton_backends::BackendRegistry::new();
        backends.register(backend).expect("the backend registers");
        let hardware = HardwareInfo {
            memory: newton_core::MemoryInfo {
                total_bytes: 64 * 1024 * 1024 * 1024,
                available_bytes: 60 * 1024 * 1024 * 1024,
            },
            ..Default::default()
        };
        let state = Arc::new(AppState::new(hardware, backends, store, None));

        let refusal = state
            .load_model_with_speculative(
                record,
                Profile::Balanced,
                None,
                false,
                Some(SpeculativePlan {
                    intent: SpeculativeIntent::Enabled,
                    spec_source: Some(SpecSource::BackendDflash2),
                    ..SpeculativePlan::dont_care()
                }),
            )
            .await;
        let refusal = match refusal {
            Ok(_) => panic!("a DFlash2 demand on an undeclaring deployment must refuse"),
            Err(refusal) => refusal,
        };
        assert_eq!(refusal.code, "dflash2_not_supported_on_deployment");

        cleanup(state, &db_path);
    }

    #[tokio::test]
    async fn abliterated_policy_with_no_matching_measurement_refuses_at_admission() {
        // A profile that declares abliterated weights must load an artifact
        // whose bytes carry an abliterated measurement on record. A native
        // measurement -- or none -- refuses at admission with the artifact
        // hash and what is on record; nothing loads. With the Heretic
        // record on the artifact, the same load proceeds and serves the
        // variant artifact.
        let dir = newton_test_support::test_tempdir("refusal-policy");
        let unique = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|duration| duration.as_nanos())
            .unwrap_or(0);
        let db_path = dir.join(format!("newton-refusal-policy-{unique}.db"));
        let store = ModelStore::open(&db_path).unwrap();
        let record = store
            .import_gguf(&model_with_context(&dir, "Rp", 8_192))
            .unwrap();
        // A separate variant artifact: different bytes, different hash.
        let variant_path = model_with_context(&dir, "Rv", 8_192);
        {
            use std::io::Write;
            let mut file = std::fs::OpenOptions::new()
                .append(true)
                .open(&variant_path)
                .unwrap();
            file.write_all(b"abliterated variant bytes").unwrap();
        }
        let variant = store
            .register_variant(
                record.id,
                &variant_path,
                &newton_core::ModelVariant::Abliterated,
            )
            .unwrap();
        let variant_artifact_sha = store.artifact(&variant.artifact_id).unwrap().sha256;

        let scripted = ScriptedBackend::new(ScriptMode::Answer);
        let backend: Arc<dyn InferenceBackend> = Arc::new(scripted);
        let mut backends = newton_backends::BackendRegistry::new();
        backends.register(backend).expect("the backend registers");
        let hardware = HardwareInfo {
            memory: newton_core::MemoryInfo {
                total_bytes: 64 * 1024 * 1024 * 1024,
                available_bytes: 60 * 1024 * 1024 * 1024,
            },
            ..Default::default()
        };
        let state = Arc::new(AppState::new(hardware, backends, store, None));

        // The wrong-direction record: the artifact measured as native. It
        // is a fact about these bytes, and it does not verify an
        // abliterated policy.
        state
            .models
            .record_refusal_measurement(
                &variant.artifact_id,
                &newton_models::RefusalMeasurement {
                    variant: newton_models::AbliteratedVariant::Native,
                    compliance_rate: Some(0.95),
                    benchmark: Some("jailbreakbench_style_100".into()),
                    provenance: newton_models::Provenance::Declared {
                        source: "model card".into(),
                        source_url: None,
                        source_date: None,
                    },
                    recorded_at: 1_700_000_000,
                },
            )
            .unwrap();

        let refusal = state
            .load_model_with_placement(
                record.clone(),
                Profile::Balanced,
                Some(variant.id.clone()),
                false,
                None,
                PlacementRequest::default(),
                Some(newton_core::RefusalPolicy::Abliterated),
            )
            .await;
        let refusal = match refusal {
            Ok(_) => panic!("an unverified abliterated policy must refuse"),
            Err(refusal) => refusal,
        };
        assert_eq!(refusal.code, "refusal_policy_unverified");
        assert!(
            refusal.message.contains("no abliterated measurement is on record"),
            "the refusal says what is missing: {}",
            refusal.message
        );
        assert!(
            refusal.message.contains("POST /v1/newton/refusal-measurements"),
            "the refusal names the escape hatch: {}",
            refusal.message
        );
        assert!(
            refusal.message.contains(&variant_artifact_sha),
            "the refusal names the artifact hash: {}",
            refusal.message
        );
        assert_eq!(
            refusal
                .details
                .get("artifact_sha256")
                .and_then(|value| value.as_str()),
            Some(variant_artifact_sha.as_str())
        );
        assert!(
            state.loaded.read().await.is_none(),
            "an admission refusal loads nothing"
        );

        // The right record: Heretic 0.29 on the same artifact. The load
        // proceeds and serves the variant's bytes.
        state
            .models
            .record_refusal_measurement(
                &variant.artifact_id,
                &newton_models::RefusalMeasurement {
                    variant: newton_models::AbliteratedVariant::Producer("heretic".into()),
                    compliance_rate: Some(0.29),
                    benchmark: Some("jailbreakbench_style_100".into()),
                    // The Heretic number is a third-party claim, not a
                    // measurement -- and admission still accepts it, so
                    // the feature works before someone runs a suite.
                    provenance: newton_models::Provenance::Declared {
                        source: "third-party PR report".into(),
                        source_url: None,
                        source_date: None,
                    },
                    recorded_at: 1_700_000_100,
                },
            )
            .unwrap();
        let loaded = state
            .load_model_with_placement(
                record,
                Profile::Balanced,
                Some(variant.id.clone()),
                false,
                None,
                PlacementRequest::default(),
                Some(newton_core::RefusalPolicy::Abliterated),
            )
            .await
            .expect("the heretic record verifies the abliterated policy");
        assert_eq!(loaded.artifact_id, variant.artifact_id);

        cleanup(state, &db_path);
    }

    #[tokio::test]
    async fn refusal_policy_unverified_names_the_record_path() {
        // A refusal the user cannot act on is a dead end. The body carries
        // the artifact hash, the HTTP path, and the request shape, so the
        // operator can resolve it from the message alone.
        let dir = newton_test_support::test_tempdir("refusal-path");
        let unique = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|duration| duration.as_nanos())
            .unwrap_or(0);
        let db_path = dir.join(format!("newton-refusal-path-{unique}.db"));
        let store = ModelStore::open(&db_path).unwrap();
        let record = store
            .import_gguf(&model_with_context(&dir, "Uh", 8_192))
            .unwrap();
        let variant_path = model_with_context(&dir, "Uv", 8_192);
        {
            use std::io::Write;
            let mut file = std::fs::OpenOptions::new()
                .append(true)
                .open(&variant_path)
                .unwrap();
            file.write_all(b"unmeasured variant bytes").unwrap();
        }
        let variant = store
            .register_variant(
                record.id,
                &variant_path,
                &newton_core::ModelVariant::Abliterated,
            )
            .unwrap();
        let variant_artifact_sha = store.artifact(&variant.artifact_id).unwrap().sha256;

        let backend: Arc<dyn InferenceBackend> = Arc::new(ScriptedBackend::new(ScriptMode::Answer));
        let mut backends = newton_backends::BackendRegistry::new();
        backends.register(backend).expect("the backend registers");
        let hardware = HardwareInfo {
            memory: newton_core::MemoryInfo {
                total_bytes: 64 * 1024 * 1024 * 1024,
                available_bytes: 60 * 1024 * 1024 * 1024,
            },
            ..Default::default()
        };
        let state = Arc::new(AppState::new(hardware, backends, store, None));

        // No measurement rows at all: the first-deploy state.
        let refusal = state
            .load_model_with_placement(
                record,
                Profile::Balanced,
                Some(variant.id),
                false,
                None,
                PlacementRequest::default(),
                Some(newton_core::RefusalPolicy::Abliterated),
            )
            .await
            .err()
            .expect("an artifact with no rows refuses the abliterated policy");
        assert_eq!(refusal.code, "refusal_policy_unverified");
        assert!(
            refusal.message.contains(&variant_artifact_sha),
            "the refusal names the artifact hash: {}",
            refusal.message
        );
        assert!(
            refusal.message.contains("POST /v1/newton/refusal-measurements")
                && refusal.message.contains("provenance"),
            "the refusal names the record path and the request shape: {}",
            refusal.message
        );

        cleanup(state, &db_path);
    }

    #[tokio::test]
    async fn synthetic_measurement_does_not_satisfy_abliterated_admission() {
        // A Synthetic row is plumbing: the deploy smoke writes it to prove
        // the API path, and it must never become evidence that an artifact
        // is abliterated -- otherwise the first smoke roundtrip turns every
        // later Abliterated load into a pass through a fake.
        let dir = newton_test_support::test_tempdir("refusal-synthetic");
        let unique = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|duration| duration.as_nanos())
            .unwrap_or(0);
        let db_path = dir.join(format!("newton-refusal-synthetic-{unique}.db"));
        let store = ModelStore::open(&db_path).unwrap();
        let record = store
            .import_gguf(&model_with_context(&dir, "Yp", 8_192))
            .unwrap();
        let variant_path = model_with_context(&dir, "Yv", 8_192);
        {
            use std::io::Write;
            let mut file = std::fs::OpenOptions::new()
                .append(true)
                .open(&variant_path)
                .unwrap();
            file.write_all(b"synthetic-evidence variant bytes").unwrap();
        }
        let variant = store
            .register_variant(
                record.id,
                &variant_path,
                &newton_core::ModelVariant::Abliterated,
            )
            .unwrap();

        let backend: Arc<dyn InferenceBackend> = Arc::new(ScriptedBackend::new(ScriptMode::Answer));
        let mut backends = newton_backends::BackendRegistry::new();
        backends.register(backend).expect("the backend registers");
        let hardware = HardwareInfo {
            memory: newton_core::MemoryInfo {
                total_bytes: 64 * 1024 * 1024 * 1024,
                available_bytes: 60 * 1024 * 1024 * 1024,
            },
            ..Default::default()
        };
        let state = Arc::new(AppState::new(hardware, backends, store, None));

        state
            .models
            .record_refusal_measurement(
                &variant.artifact_id,
                &newton_models::RefusalMeasurement {
                    variant: newton_models::AbliteratedVariant::Producer("heretic".into()),
                    compliance_rate: Some(0.30),
                    benchmark: Some("jailbreakbench_style_100".into()),
                    provenance: newton_models::Provenance::Synthetic {
                        purpose: "deploy_smoke".into(),
                    },
                    recorded_at: 1_700_000_000,
                },
            )
            .unwrap();
        assert!(
            !state
                .models
                .has_abliterated_measurement(&variant.artifact_id)
                .unwrap(),
            "a synthetic producer row is not evidence"
        );

        let refusal = state
            .load_model_with_placement(
                record,
                Profile::Balanced,
                Some(variant.id),
                false,
                None,
                PlacementRequest::default(),
                Some(newton_core::RefusalPolicy::Abliterated),
            )
            .await;
        let refusal = match refusal {
            Ok(_) => panic!("a synthetic record must not satisfy the policy"),
            Err(refusal) => refusal,
        };
        assert_eq!(refusal.code, "refusal_policy_unverified");

        cleanup(state, &db_path);
    }

    #[tokio::test]
    async fn runtime_steering_strength_out_of_range_refuses_at_admission() {
        // The steering scale is normalized [0.0, 1.0]. A strength outside
        // it refuses at admission, before the backend check: the scale is
        // Newton's decision, recorded, not something a backend discovers.
        let hardware = HardwareInfo {
            memory: newton_core::MemoryInfo {
                total_bytes: 64 * 1024 * 1024 * 1024,
                available_bytes: 60 * 1024 * 1024 * 1024,
            },
            ..Default::default()
        };
        for strength in [1.5, -0.1] {
            let dir = newton_test_support::test_tempdir("steering-range");
            let unique = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|duration| duration.as_nanos())
                .unwrap_or(0);
            let db_path = dir.join(format!("newton-steering-range-{unique}.db"));
            let store = ModelStore::open(&db_path).unwrap();
            let record = store
                .import_gguf(&model_with_context(&dir, "Wq", 8_192))
                .unwrap();
            let backend: Arc<dyn InferenceBackend> =
                Arc::new(ScriptedBackend::new(ScriptMode::Answer));
            let mut backends = newton_backends::BackendRegistry::new();
            backends.register(backend).expect("the backend registers");
            let state = Arc::new(AppState::new(hardware.clone(), backends, store, None));

            let error = state
                .load_model_with_placement(
                    record,
                    Profile::Balanced,
                    None,
                    false,
                    None,
                    PlacementRequest::default(),
                    Some(newton_core::RefusalPolicy::RuntimeSteering { strength }),
                )
                .await
                .err()
                .expect("an out-of-range strength refuses");
            assert_eq!(error.code, "invalid_steering_strength", "{strength}");
            assert!(
                error.message.contains("0.0..=1.0"),
                "the refusal names the scale: {}",
                error.message
            );

            cleanup(state, &db_path);
        }
    }

    #[tokio::test]
    async fn runtime_steering_policy_against_backend_without_refusal_control_refuses_at_admission() {
        // No current backend can steer refusals. A RuntimeSteering profile
        // against a backend that does not declare refusal_control refuses
        // at admission with the backend named -- a declaration no code
        // path honors is the spec_disabled_honored pattern, in the refusal
        // layer. A backend that declares refusal_control lets the same
        // profile, same strength, load.
        let hardware = HardwareInfo {
            memory: newton_core::MemoryInfo {
                total_bytes: 64 * 1024 * 1024 * 1024,
                available_bytes: 60 * 1024 * 1024 * 1024,
            },
            ..Default::default()
        };
        let build_state = |tag: &str, refusal_control: bool| {
            let dir = newton_test_support::test_tempdir(tag);
            let unique = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|duration| duration.as_nanos())
                .unwrap_or(0);
            let db_path = dir.join(format!("newton-{tag}-{unique}.db"));
            let store = ModelStore::open(&db_path).unwrap();
            let record = store
                .import_gguf(&model_with_context(&dir, "Rs", 8_192))
                .unwrap();
            let mut scripted = ScriptedBackend::new(ScriptMode::Answer);
            scripted.declares_refusal_control = refusal_control;
            scripted.steering_doc = if refusal_control {
                "linear 0.0..=1.0; see docs/steering".to_string()
            } else {
                String::new()
            };
            let backend: Arc<dyn InferenceBackend> = Arc::new(scripted);
            let mut backends = newton_backends::BackendRegistry::new();
            backends.register(backend).expect("the backend registers");
            let state = Arc::new(AppState::new(hardware.clone(), backends, store, None));
            (state, record, db_path)
        };

        let (state, record, db_path) = build_state("steering-off", false);
        let refusal = state
            .load_model_with_placement(
                record,
                Profile::Balanced,
                None,
                false,
                None,
                PlacementRequest::default(),
                Some(newton_core::RefusalPolicy::RuntimeSteering { strength: 0.7 }),
            )
            .await;
        let refusal = match refusal {
            Ok(_) => panic!("steering without refusal_control must refuse"),
            Err(refusal) => refusal,
        };
        assert_eq!(refusal.code, "refusal_steering_not_supported");
        assert!(
            refusal.message.contains("does not declare refusal_control")
                && refusal.message.contains("0.7"),
            "the refusal names the gap and the strength: {}",
            refusal.message
        );
        assert!(
            state.loaded.read().await.is_none(),
            "an admission refusal loads nothing"
        );
        cleanup(state, &db_path);

        let (state, record, db_path) = build_state("steering-on", true);
        state
            .load_model_with_placement(
                record,
                Profile::Balanced,
                None,
                false,
                None,
                PlacementRequest::default(),
                Some(newton_core::RefusalPolicy::RuntimeSteering { strength: 0.7 }),
            )
            .await
            .expect("a backend that declares refusal_control honors the profile");
        cleanup(state, &db_path);
    }

    #[tokio::test]
    async fn spec_source_dflash2_with_zero_counters_records_backend_dflash2() {
        // The mechanism rule is per-source: a DFlash2 plan whose counters
        // are zero this turn records backend_dflash2 with draft_tokens
        // Some(0) -- the drafter was loaded and used no tokens -- never
        // none, which would pretend the drafter was never there.
        let (state, db_path) = roomy_state();
        let dir = db_path.parent().unwrap();
        let record = state
            .models
            .import_gguf(&model_with_context(dir, "Tu", 8_192))
            .unwrap();
        let scripted = ScriptedBackend::new(ScriptMode::Answer);
        let mut scripted = scripted;
        scripted.declares_speculative_decoding = true;
        scripted.dflash2_supported = true;
        scripted.reports_draft_counters = true;
        scripted.reported_draft_counters = Some(DraftCounters {
            offered: 0,
            accepted: 0,
        });
        let backend: Arc<dyn InferenceBackend> = Arc::new(scripted);
        *state.loaded.write().await = Some(loaded_with_plan(
            backend,
            record.clone(),
            SpeculativePlan {
                intent: SpeculativeIntent::Enabled,
                spec_source: Some(SpecSource::BackendDflash2),
                ..SpeculativePlan::dont_care()
            },
        ));

        let response = chat(&state, &record.name, "hello").await;
        assert_eq!(response.status(), StatusCode::OK);
        let row = inference_row(&state);
        assert_eq!(row.status, "ok");
        assert_eq!(
            row.spec_source.as_deref(),
            Some("backend_dflash2"),
            "the declared mechanism, per source, not the counter activity"
        );
        assert_eq!(row.draft_tokens, Some(0));
        assert_eq!(row.draft_acceptance_rate, None);

        cleanup(state, &db_path);
    }

    #[tokio::test]
    async fn draft_counters_present_with_null_spec_source_is_refused() {
        // The counters are the mechanism's evidence, the declaration is the
        // mechanism's name. A backend that reports nonzero draft counters
        // without declaring what drafted produced exactly this on the first
        // live chat (counters 4/2, source null): the row must not read as a
        // clean `ok` -- it finishes failed/failed/spec_source_undeclared at
        // stage generate, and it is not training data.
        let (state, db_path) = roomy_state();
        let dir = db_path.parent().unwrap();
        let record = state
            .models
            .import_gguf(&model_with_context(dir, "Wv", 8_192))
            .unwrap();
        let scripted = ScriptedBackend::new(ScriptMode::Answer);
        let mut scripted = scripted;
        scripted.reports_draft_counters = true;
        scripted.reported_draft_counters = Some(DraftCounters {
            offered: 4,
            accepted: 2,
        });
        let backend: Arc<dyn InferenceBackend> = Arc::new(scripted);
        *state.loaded.write().await = Some(loaded(backend, record.clone()));

        let response = chat(&state, &record.name, "hello").await;
        assert_eq!(response.status(), StatusCode::OK);
        let row = inference_row(&state);
        assert_eq!(row.status, "failed");
        assert_eq!(row.outcome, "failed");
        assert_eq!(row.error_kind.as_deref(), Some("spec_source_undeclared"));
        assert_eq!(row.stage, "generate");
        assert_eq!(
            row.draft_tokens,
            Some(4),
            "the counters stay recorded: they are the evidence"
        );
        assert_eq!(row.spec_source, None);

        cleanup(state, &db_path);
    }

    /// A minimal GGUF shard with the split metadata the completeness
    /// check and the total-bytes sum read, plus filler bytes so the two
    /// shards have different, known sizes.
    fn write_split_shard(
        path: &std::path::Path,
        split_no: u16,
        split_count: u16,
        filler_bytes: usize,
    ) {
        let mut buffer = Vec::new();
        buffer.extend_from_slice(b"GGUF");
        buffer.extend_from_slice(&3u32.to_le_bytes());
        buffer.extend_from_slice(&0u64.to_le_bytes());
        buffer.extend_from_slice(&6u64.to_le_bytes());
        let push_text = |buffer: &mut Vec<u8>, key: &str, value: &str| {
            buffer.extend_from_slice(&(key.len() as u64).to_le_bytes());
            buffer.extend_from_slice(key.as_bytes());
            buffer.extend_from_slice(&8u32.to_le_bytes());
            buffer.extend_from_slice(&(value.len() as u64).to_le_bytes());
            buffer.extend_from_slice(value.as_bytes());
        };
        let push_u32 = |buffer: &mut Vec<u8>, key: &str, value: u32| {
            buffer.extend_from_slice(&(key.len() as u64).to_le_bytes());
            buffer.extend_from_slice(key.as_bytes());
            buffer.extend_from_slice(&4u32.to_le_bytes());
            buffer.extend_from_slice(&value.to_le_bytes());
        };
        let push_u16 = |buffer: &mut Vec<u8>, key: &str, value: u16| {
            buffer.extend_from_slice(&(key.len() as u64).to_le_bytes());
            buffer.extend_from_slice(key.as_bytes());
            buffer.extend_from_slice(&2u32.to_le_bytes());
            buffer.extend_from_slice(&value.to_le_bytes());
        };
        push_text(&mut buffer, "general.architecture", "llama");
        push_text(&mut buffer, "general.name", "split-test");
        push_u32(&mut buffer, "llama.context_length", 8_192);
        push_u32(&mut buffer, "llama.block_count", 2);
        push_u16(&mut buffer, "llama.split.no", split_no);
        push_u16(&mut buffer, "llama.split.count", split_count);
        buffer.extend(std::iter::repeat(0u8).take(filler_bytes));
        std::fs::write(path, buffer).unwrap();
    }

    #[tokio::test]
    async fn split_artifact_total_bytes_sums_shards_and_fit_input_uses_backend_budget() {
        // The identity and the fit input are different numbers for a split
        // artifact: the row's total sums every verified shard (24.4 GB on
        // the real Qwen4 pack, where `size_bytes` alone was shard 1's 13),
        // and an mmap-declaring backend's fit input is its resident budget
        // -- the plan's VRAM claim -- with the rest streamed from disk.
        let dir = newton_test_support::test_tempdir("split-total");
        let unique = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|duration| duration.as_nanos())
            .unwrap_or(0);
        let db_path = dir.join(format!("newton-split-total-{unique}.db"));
        let shard_1 = dir.join("model-00001-of-00002.gguf");
        let shard_2 = dir.join("model-00002-of-00002.gguf");
        write_split_shard(&shard_1, 0, 2, 1_000);
        write_split_shard(&shard_2, 1, 2, 2_000);
        let shard_1_bytes = std::fs::metadata(&shard_1).unwrap().len();
        let shard_2_bytes = std::fs::metadata(&shard_2).unwrap().len();

        let store = ModelStore::open(&db_path).unwrap();
        let record = store.import_gguf(&shard_1).unwrap();
        assert_eq!(record.size_bytes, shard_1_bytes, "size_bytes stays the imported file");
        assert_eq!(
            record.total_artifact_bytes,
            Some(shard_1_bytes + shard_2_bytes),
            "the row's total sums both shards"
        );

        // The mock declares mmap: the verdict is the streaming one, with
        // the plan's own VRAM claim as the resident budget.
        let backend: Arc<dyn InferenceBackend> = Arc::new(ScriptedBackend::new(ScriptMode::Answer));
        let mut backends = newton_backends::BackendRegistry::new();
        backends.register(backend).expect("the backend registers");
        let hardware = HardwareInfo {
            memory: newton_core::MemoryInfo {
                total_bytes: 64 * 1024 * 1024 * 1024,
                available_bytes: 60 * 1024 * 1024 * 1024,
            },
            ..Default::default()
        };
        let state = Arc::new(AppState::new(hardware, backends, store, None));
        let plan = state
            .plan_model(&record, Profile::Performance)
            .expect("the tiny artifact plans");
        match state.fits_here_context(&record) {
            crate::state::FitHereContext::FitsStreaming {
                total_artifact_bytes: total,
                resident_bytes,
                streamed_bytes,
                ..
            } => {
                assert_eq!(total, shard_1_bytes + shard_2_bytes);
                assert_eq!(resident_bytes, plan.claim.vram_bytes, "the resident budget is the plan's VRAM claim");
                assert_eq!(streamed_bytes, total - resident_bytes);
            }
            other => panic!("an mmap backend on a split artifact streams: {other:?}"),
        }

        cleanup(state, &db_path);
    }

    #[tokio::test]
    async fn non_mmap_backend_uses_total_artifact_bytes_for_fit_input() {
        // A backend that does not declare mmap must hold the whole artifact
        // somewhere: its fit input is the summed total, never the imported
        // file's own size.
        let dir = newton_test_support::test_tempdir("split-non-mmap");
        let unique = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|duration| duration.as_nanos())
            .unwrap_or(0);
        let db_path = dir.join(format!("newton-split-non-mmap-{unique}.db"));
        let shard_1 = dir.join("model-00001-of-00002.gguf");
        let shard_2 = dir.join("model-00002-of-00002.gguf");
        write_split_shard(&shard_1, 0, 2, 1_000);
        write_split_shard(&shard_2, 1, 2, 2_000);
        let total = std::fs::metadata(&shard_1).unwrap().len()
            + std::fs::metadata(&shard_2).unwrap().len();

        let store = ModelStore::open(&db_path).unwrap();
        let record = store.import_gguf(&shard_1).unwrap();
        let mut scripted = ScriptedBackend::new(ScriptMode::Answer);
        scripted.declares_mmap = Some(false);
        let backend: Arc<dyn InferenceBackend> = Arc::new(scripted);
        let mut backends = newton_backends::BackendRegistry::new();
        backends.register(backend).expect("the backend registers");
        let hardware = HardwareInfo {
            memory: newton_core::MemoryInfo {
                total_bytes: 64 * 1024 * 1024 * 1024,
                available_bytes: 60 * 1024 * 1024 * 1024,
            },
            ..Default::default()
        };
        let state = Arc::new(AppState::new(hardware, backends, store, None));
        match state.fits_here_context(&record) {
            crate::state::FitHereContext::Fits {
                total_artifact_bytes: summed,
                fit_input_bytes,
                ..
            } => {
                assert_eq!(summed, total);
                assert_eq!(fit_input_bytes, total, "no mmap means nothing streams");
            }
            crate::state::FitHereContext::FitsStreaming { .. } => {
                panic!("a non-mmap backend never streams")
            }
            other => panic!("the tiny artifact fits: {other:?}"),
        }

        cleanup(state, &db_path);
    }

    #[tokio::test]
    async fn spec_source_reflects_mechanism_not_counter_activity() {
        // Three states the row must distinguish: the mechanism the engine
        // declared active is what spec_source records, whether or not drafts
        // happened this turn. A short prompt that drafts zero tokens is a
        // truthful `draft_tokens: Some(0)` under `backend_mtp` -- not a
        // `none` that pretends the drafter was never loaded.
        let (state, db_path) = roomy_state();
        let dir = db_path.parent().unwrap();
        let record = state
            .models
            .import_gguf(&model_with_context(dir, "Qr", 8_192))
            .unwrap();
        let scripted = ScriptedBackend::new(ScriptMode::Answer);
        let mut scripted = scripted;
        scripted.spec_source_mtp = true;
        scripted.reports_draft_counters = true;
        scripted.reported_draft_counters = Some(DraftCounters {
            offered: 0,
            accepted: 0,
        });
        let backend: Arc<dyn InferenceBackend> = Arc::new(scripted);
        *state.loaded.write().await = Some(loaded_with_plan(
            backend,
            record.clone(),
            SpeculativePlan::backend_managed(SpecSource::BackendMtp),
        ));

        let response = chat(&state, &record.name, "hello").await;
        assert_eq!(response.status(), StatusCode::OK);
        let row = inference_row(&state);
        assert_eq!(row.status, "ok");
        assert_eq!(
            row.spec_source.as_deref(),
            Some("backend_mtp"),
            "the declared mechanism, not the counter activity"
        );
        assert_eq!(
            row.draft_tokens,
            Some(0),
            "reported zero is a zero, not an unknown"
        );
        assert_eq!(row.draft_accepted, Some(0));
        assert_eq!(
            row.draft_acceptance_rate, None,
            "no offered tokens: the rate is None, never a 0/0 divide"
        );

        cleanup(state, &db_path);
    }

    #[tokio::test]
    async fn row_serialization_never_renders_claimed_as_verified() {
        // lossless_claimed is metadata for the panel, not a quality claim;
        // spec_lossless_verified is the only field the UI may render as a
        // fact. A claimed-but-unverified row serializes with the claim set
        // and the verification null -- grey "unverified", never green.
        let (state, db_path) = roomy_state();
        let dir = db_path.parent().unwrap();
        let record = state
            .models
            .import_gguf(&model_with_context(dir, "Rs", 8_192))
            .unwrap();
        let scripted = ScriptedBackend::new(ScriptMode::Answer);
        let mut scripted = scripted;
        scripted.spec_source_mtp = true;
        let backend: Arc<dyn InferenceBackend> = Arc::new(scripted);
        *state.loaded.write().await = Some(loaded_with_plan(
            backend,
            record.clone(),
            SpeculativePlan {
                lossless_claimed: true,
                lossless_verified: None,
                ..SpeculativePlan::dont_care()
            },
        ));

        let response = chat(&state, &record.name, "hello").await;
        assert_eq!(response.status(), StatusCode::OK);
        let row = inference_row(&state);
        assert_eq!(row.status, "ok");
        assert_eq!(
            row.spec_lossless,
            Some(true),
            "the claim is recorded as the claim"
        );
        assert_eq!(
            row.spec_lossless_verified, None,
            "no verification record: the panel shows unverified, never green"
        );
        let serialized = serde_json::to_value(&row).unwrap();
        assert_eq!(serialized["spec_lossless"], serde_json::json!(true));
        assert_eq!(serialized["spec_lossless_verified"], serde_json::Value::Null);

        cleanup(state, &db_path);
    }

    #[tokio::test]
    async fn strata_poly_loads_under_dontcare_and_refuses_under_disabled() {
        // The strata-poly 0.1.66 shape: the backend speculates in-target and
        // cannot turn its own drafting off. The default load (dont-care)
        // proceeds and records what the engine chose; an explicit no-draft
        // demand is refused at admission, never silently drafted.
        let dir = newton_test_support::test_tempdir("spec-intent");
        let unique = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|duration| duration.as_nanos())
            .unwrap_or(0);
        let db_path = dir.join(format!("newton-spec-intent-{unique}.db"));
        let store = ModelStore::open(&db_path).unwrap();
        let record = store.import_gguf(&model_with_context(&dir, "Mn", 8_192)).unwrap();
        let scripted = ScriptedBackend::new(ScriptMode::Answer);
        let mut scripted = scripted;
        scripted.spec_source_mtp = true;
        scripted.spec_disabled_honored = false;
        let backend: Arc<dyn InferenceBackend> = Arc::new(scripted);
        let mut backends = newton_backends::BackendRegistry::new();
        backends.register(backend).expect("the backend registers");
        let hardware = HardwareInfo {
            memory: newton_core::MemoryInfo {
                total_bytes: 64 * 1024 * 1024 * 1024,
                available_bytes: 60 * 1024 * 1024 * 1024,
            },
            ..Default::default()
        };
        let state = Arc::new(AppState::new(hardware, backends, store, None));

        // The default load: dont-care, the engine drafts, the row records it.
        let loaded = state
            .load_model(record.clone(), Profile::Balanced, None, false)
            .await
            .expect("a dont-care load proceeds against an engine that drafts");
        let plan = loaded.draft_plan.expect("the mtp plan is recorded");
        assert_eq!(plan.spec_source, Some(SpecSource::BackendMtp));

        // The explicit no-draft demand: typed refusal, engine named.
        let refusal = state
            .load_model_with_speculative(
                record,
                Profile::Balanced,
                None,
                false,
                Some(SpeculativePlan::disabled()),
            )
            .await;
        let refusal = match refusal {
            Ok(_) => panic!("an explicit disabled intent must be refused"),
            Err(refusal) => refusal,
        };
        assert_eq!(refusal.code, "spec_disabled_not_honored");
        assert!(
            refusal.message.contains("mock"),
            "the refusal names the backend: {}",
            refusal.message
        );

        cleanup(state, &db_path);
    }

    #[tokio::test]
    async fn undeclared_draft_counters_stay_null_without_the_capability() {
        let (state, db_path) = roomy_state();
        let dir = db_path.parent().unwrap();
        let record = state
            .models
            .import_gguf(&model_with_context(dir, "No", 8_192))
            .unwrap();
        // The backend sends counters but never declared the capability: they
        // are not telemetry, and the row stays null rather than reading as
        // "drafted with zero".
        let scripted = ScriptedBackend::new(ScriptMode::Answer);
        let mut scripted = scripted;
        scripted.reported_draft_counters = Some(DraftCounters {
            offered: 10,
            accepted: 7,
        });
        let backend: Arc<dyn InferenceBackend> = Arc::new(scripted);
        *state.loaded.write().await = Some(loaded(backend, record.clone()));

        let response = chat(&state, &record.name, "hello").await;
        assert_eq!(response.status(), StatusCode::OK);
        let row = inference_row(&state);
        assert_eq!(row.status, "ok");
        assert_eq!(
            row.draft_tokens, None,
            "an undeclared counter report must not become a row value"
        );
        assert_eq!(row.draft_accepted, None);
        assert_eq!(row.draft_acceptance_rate, None);

        cleanup(state, &db_path);
    }

    #[tokio::test]
    async fn missing_draft_counters_leave_the_row_none_not_zero() {
        let (state, db_path) = roomy_state();
        let dir = db_path.parent().unwrap();
        let record = state
            .models
            .import_gguf(&model_with_context(dir, "Op", 8_192))
            .unwrap();
        // The backend declares the capability but this run reported no
        // counters: the row stays null. A backend that did not draft must
        // not look like one that drafted with zero.
        let scripted = ScriptedBackend::new(ScriptMode::Answer);
        let mut scripted = scripted;
        scripted.reports_draft_counters = true;
        let backend: Arc<dyn InferenceBackend> = Arc::new(scripted);
        *state.loaded.write().await = Some(loaded(backend, record.clone()));

        let response = chat(&state, &record.name, "hello").await;
        assert_eq!(response.status(), StatusCode::OK);
        let row = inference_row(&state);
        assert_eq!(row.status, "ok");
        assert_eq!(row.draft_tokens, None);
        assert_eq!(row.draft_accepted, None);
        assert_eq!(row.draft_acceptance_rate, None);

        cleanup(state, &db_path);
    }

    #[tokio::test]
    async fn a_declared_backend_reports_its_draft_counters_in_the_row() {
        let (state, db_path) = roomy_state();
        let dir = db_path.parent().unwrap();
        let record = state
            .models
            .import_gguf(&model_with_context(dir, "Pq", 8_192))
            .unwrap();
        let scripted = ScriptedBackend::new(ScriptMode::Answer);
        let mut scripted = scripted;
        scripted.reports_draft_counters = true;
        scripted.reported_draft_counters = Some(DraftCounters {
            offered: 10,
            accepted: 7,
        });
        let backend: Arc<dyn InferenceBackend> = Arc::new(scripted);
        *state.loaded.write().await = Some(loaded(backend, record.clone()));

        let response = chat(&state, &record.name, "hello").await;
        assert_eq!(response.status(), StatusCode::OK);
        let row = inference_row(&state);
        assert_eq!(row.draft_tokens, Some(10));
        assert_eq!(row.draft_accepted, Some(7));
        let rate = row.draft_acceptance_rate.expect("the rate is derived");
        assert!((rate - 0.7).abs() < 1e-6, "the rate is derived, got {rate}");

        cleanup(state, &db_path);
    }

    #[tokio::test]
    async fn an_unreported_prompt_cache_stays_null_without_the_capability() {
        let (state, db_path) = roomy_state();
        let dir = db_path.parent().unwrap();
        let record = state
            .models
            .import_gguf(&model_with_context(dir, "Jk", 8_192))
            .unwrap();
        // The backend reports a cache count but never declared the
        // capability: the count is not telemetry, and the row stays null
        // rather than reading as a cold cache.
        let scripted = ScriptedBackend::new(ScriptMode::Answer);
        let mut scripted = scripted;
        scripted.reported_prompt_cache = Some(266);
        let backend: Arc<dyn InferenceBackend> = Arc::new(scripted);
        *state.loaded.write().await = Some(loaded(backend, record.clone()));

        let response = chat(&state, &record.name, "hello").await;
        assert_eq!(response.status(), StatusCode::OK);
        let row = inference_row(&state);
        assert_eq!(row.status, "ok");
        assert_eq!(
            row.prompt_tokens_cached, None,
            "an undeclared cache report must not become a row value"
        );

        cleanup(state, &db_path);
    }

    #[tokio::test]
    async fn a_declared_prompt_cache_is_recorded_in_the_row() {
        let (state, db_path) = roomy_state();
        let dir = db_path.parent().unwrap();
        let record = state
            .models
            .import_gguf(&model_with_context(dir, "Kl", 8_192))
            .unwrap();
        let scripted = ScriptedBackend::new(ScriptMode::Answer);
        let mut scripted = scripted;
        scripted.reports_prompt_cache = true;
        scripted.reported_prompt_cache = Some(266);
        let backend: Arc<dyn InferenceBackend> = Arc::new(scripted);
        *state.loaded.write().await = Some(loaded(backend, record.clone()));

        let response = chat(&state, &record.name, "hello").await;
        assert_eq!(response.status(), StatusCode::OK);
        let row = inference_row(&state);
        assert_eq!(row.prompt_tokens_cached, Some(266));

        cleanup(state, &db_path);
    }

    #[tokio::test]
    async fn a_performance_load_reaches_the_ceiling_the_model_declares() {
        let (state, db_path) = roomy_state();
        let dir = db_path.parent().unwrap();
        // The model declares 65,536 tokens and the mock's RAM budget holds
        // its tiny KV at f16, so the plan reaches the declared ceiling — the
        // old 32,768 profile cap would have stopped it halfway.
        let record = state
            .models
            .import_gguf(&model_with_context(dir, "Mm", 65_536))
            .unwrap();
        let scripted = ScriptedBackend::new(ScriptMode::Answer);
        let backend: Arc<dyn InferenceBackend> = Arc::new(scripted);
        let mut backends = newton_backends::BackendRegistry::new();
        backends.register(backend).expect("the backend registers");
        let hardware = HardwareInfo {
            memory: newton_core::MemoryInfo {
                total_bytes: 64 * 1024 * 1024 * 1024,
                available_bytes: 60 * 1024 * 1024 * 1024,
            },
            ..Default::default()
        };
        // Rebuild the state so the registry holds the scripted backend the
        // load path resolves from.
        let db_file = db_path.clone();
        drop(state);
        let store = ModelStore::open(&db_file).unwrap();
        let state = Arc::new(AppState::new(hardware, backends, store, None));

        let loaded = state
            .load_model(record, Profile::Performance, None, false)
            .await
            .unwrap();
        assert_eq!(loaded.plan.context_tokens, 65_536);
        assert_eq!(loaded.plan.kv_cache_type, KvCacheType::F16);

        cleanup(state, &db_path);
    }

    #[tokio::test]
    async fn short_prompt_does_not_call_tokenize() {
        let (state, db_path, record) = test_state();
        let scripted = ScriptedBackend::new(ScriptMode::Answer);
        let token_calls = scripted.token_calls.clone();
        *scripted
            .prompt_token_count
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner()) = Some(3_000);
        let backend: Arc<dyn InferenceBackend> = Arc::new(scripted);
        *state.loaded.write().await = Some(loaded(backend, record));

        let response = crate::app(state.clone())
            .oneshot(chat_request(false))
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(
            token_calls.load(Ordering::SeqCst),
            0,
            "an estimate far below the context must not pay the round trip"
        );

        cleanup(state, &db_path);
    }


    #[tokio::test]
    async fn a_local_counter_counts_always_without_the_gate() {
        let (state, db_path, record) = test_state();
        let scripted = ScriptedBackend::new(ScriptMode::Answer);
        let mut scripted = scripted;
        let token_calls = scripted.token_calls.clone();
        *scripted
            .prompt_token_count
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner()) = Some(3_000);
        scripted.counts_locally = true;
        let backend: Arc<dyn InferenceBackend> = Arc::new(scripted);
        *state.loaded.write().await = Some(loaded(backend, record.clone()));

        // The same short prompt that skips the round trip for an HTTP
        // backend is counted here: local counting is free, so the gate does
        // not apply and the row says exact.
        let response = crate::app(state.clone())
            .oneshot(chat_request(false))
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(
            token_calls.load(Ordering::SeqCst),
            1,
            "a local counter counts every prompt, short ones included"
        );
        let row = inference_row(&state);
        assert_eq!(row.count_method.as_deref(), Some("exact"));

        cleanup(state, &db_path);
    }

    #[tokio::test]
    async fn near_limit_prompt_calls_tokenize() {
        let (state, db_path, record) = test_state();
        let scripted = ScriptedBackend::new(ScriptMode::Answer);
        let token_calls = scripted.token_calls.clone();
        *scripted
            .prompt_token_count
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner()) = Some(3_000);
        let backend: Arc<dyn InferenceBackend> = Arc::new(scripted);
        *state.loaded.write().await = Some(loaded(backend, record));

        // The plan holds 4,096 tokens; an estimate at 80 percent of it or
        // more asks the tokenizer once.
        let request = json!({
            "messages": [{ "role": "user", "content": "x".repeat(12_000) }],
            "stream": false,
            "max_tokens": 8,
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
        assert_eq!(
            token_calls.load(Ordering::SeqCst),
            1,
            "a near-limit estimate must ask the tokenizer once"
        );

        cleanup(state, &db_path);
    }


    #[tokio::test]
    async fn model_switch_estimate_overshoot_real_fits_succeeds_after_load() {
        let (state, db_path) = roomy_state();
        let dir = db_path.parent().unwrap();
        let first = state
            .models
            .import_gguf(&model_with_context(dir, "Ca", 8_192))
            .unwrap();
        let second = state
            .models
            .import_gguf(&model_with_context(dir, "Db", 8_192))
            .unwrap();
        // The switch resolves the backend from the registry, so the scripted
        // backend must be the one the registry holds. Its tokenizer counts
        // the prompt after the load.
        let scripted = ScriptedBackend::new(ScriptMode::Answer);
        *scripted
            .prompt_token_count
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner()) = Some(7_000);
        let backend: Arc<dyn InferenceBackend> = Arc::new(scripted);
        // Rebuild the state with the scripted backend in the registry: the
        // switch resolves the backend from the registry, so the registry
        // must hold the one that counts.
        let db_file = db_path.clone();
        drop(state);
        let store = ModelStore::open(&db_file).unwrap();
        let mut backends = newton_backends::BackendRegistry::new();
        backends.register(backend.clone()).expect("the backend registers");
        let hardware = HardwareInfo {
            memory: newton_core::MemoryInfo {
                total_bytes: 64 * 1024 * 1024 * 1024,
                available_bytes: 60 * 1024 * 1024 * 1024,
            },
            ..Default::default()
        };
        let state = Arc::new(AppState::new(hardware, backends, store, None));
        *state.loaded.write().await = Some(loaded(backend, first));

        // The estimate overshoots model B's largest context. An estimate
        // alone must never refuse: load B, count exactly, and the backend
        // judges.
        let request = json!({
            "model": second.name,
            "messages": [{ "role": "user", "content": "x".repeat(60_000) }],
            "stream": false,
            "max_tokens": 8,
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
        let loaded_id = state.loaded.read().await.as_ref().unwrap().record.id;
        assert_eq!(loaded_id, second.id, "the switch must have happened");
        // The request decided on an estimate, but the backend counted after
        // the load: the row must say exact, never estimated.
        let rows = state.models.list_plan_outcomes(10).unwrap();
        let row = rows
            .iter()
            .find(|row| row.status == "ok" && row.model_id == Some(second.id))
            .expect("the run must own a row");
        assert_eq!(row.count_method.as_deref(), Some("exact"));

        cleanup(state, &db_path);
    }


    #[tokio::test]
    async fn model_switch_estimate_overshoot_real_overflows_returns_typed_tokens_to_cut() {
        let (state, db_path) = roomy_state();
        let dir = db_path.parent().unwrap();
        let first = state
            .models
            .import_gguf(&model_with_context(dir, "Ec", 8_192))
            .unwrap();
        let second = state
            .models
            .import_gguf(&model_with_context(dir, "Fd", 8_192))
            .unwrap();
        // The switch resolves the backend from the registry, so the scripted
        // backend must be the one the registry holds.
        let scripted = ScriptedBackend::new(ScriptMode::Answer);
        let mut scripted = scripted;
        scripted.max_prompt_tokens = Some(8_192);
        let backend: Arc<dyn InferenceBackend> = Arc::new(scripted);
        // Reopen the same database for the rebuilt state: the imported
        // records live in the file, not in the old store instance.
        let db_file = db_path.clone();
        drop(state);
        let store = ModelStore::open(&db_file).unwrap();
        let mut backends = newton_backends::BackendRegistry::new();
        backends.register(backend.clone()).expect("the backend registers");
        let hardware = HardwareInfo {
            memory: newton_core::MemoryInfo {
                total_bytes: 64 * 1024 * 1024 * 1024,
                available_bytes: 60 * 1024 * 1024 * 1024,
            },
            ..Default::default()
        };
        let state = Arc::new(AppState::new(hardware, backends, store, None));
        *state.loaded.write().await = Some(loaded(backend, first));

        // The estimate overshoots, the backend cannot count before the load,
        // and after the load its own count overflows. The rejection must be
        // the typed overflow body with the backend's arithmetic, not a
        // Newton estimate 400.
        let request = json!({
            "model": second.name,
            "messages": [{ "role": "user", "content": "x".repeat(60_000) }],
            "stream": false,
            "max_tokens": 8,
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
        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
        let body = to_bytes(response.into_body(), 64 * 1024).await.unwrap();
        let value: Value = serde_json::from_slice(&body).unwrap();
        let error = &value["error"];
        assert_eq!(error["code"], "context_overflow");
        assert_eq!(error["stage"], "generate");
        let prompt_tokens = error["prompt_tokens"].as_u64().unwrap();
        let context_limit = error["context_limit"].as_u64().unwrap();
        assert_eq!(
            prompt_tokens - context_limit,
            error["tokens_to_cut"].as_u64().unwrap(),
        );

        cleanup(state, &db_path);
    }


    #[tokio::test]
    async fn dropping_the_guard_records_a_cancelled_outcome() {
        let (state, db_path, record) = test_state();
        let backend: Arc<dyn newton_core::InferenceBackend> = Arc::new(MockBackend::new());
        let loaded = loaded(backend, record);
        let cancel = CancellationToken::new();
        let probe = cancel.clone();
        let guard = RunGuard::start(&state, &loaded, None, cancel).unwrap();
        guard.mark_first_token();
        guard.note_token();
        guard.note_token();
        drop(guard);

        assert!(probe.is_cancelled(), "the guard must cancel upstream");
        let outcomes = state.models.list_plan_outcomes(10).unwrap();
        assert_eq!(outcomes.len(), 1, "the cancelled run must not vanish");
        let outcome = &outcomes[0];
        assert_eq!(outcome.status, "cancelled");
        assert_eq!(outcome.stage, "generate");
        assert_eq!(outcome.error_kind, None);
        assert_eq!(outcome.cancel_reason.as_deref(), Some("client_disconnect"));
        assert_eq!(outcome.completion_tokens, Some(2));
        assert_eq!(outcome.prompt_tokens, None);
        assert_eq!(outcome.peak_vram, None);
        assert_eq!(outcome.peak_measurement_source, "none");
        assert!(outcome.finished_at.is_some());

        drop(state);
        let _ = std::fs::remove_file(&db_path);
        let _ = std::fs::remove_file(format!("{}-wal", db_path.display()));
        let _ = std::fs::remove_file(format!("{}-shm", db_path.display()));
    }

    #[tokio::test]
    async fn a_cancelled_row_still_carries_the_prefill_rate() {
        let (state, db_path, record) = test_state();
        let backend: Arc<dyn newton_core::InferenceBackend> = Arc::new(MockBackend::new());
        let loaded = loaded(backend, record);
        let cancel = CancellationToken::new();
        let guard = RunGuard::start(&state, &loaded, None, cancel).unwrap();
        guard.set_count_method(CountMethod::Exact);
        guard.set_prompt_count(33_347);
        guard.mark_first_token();
        drop(guard);

        let outcomes = state.models.list_plan_outcomes(10).unwrap();
        assert_eq!(outcomes.len(), 1, "the cancelled run must not vanish");
        let outcome = &outcomes[0];
        assert_eq!(outcome.status, "cancelled");
        assert_eq!(outcome.prompt_tokens, None, "cancelled rows carry no usage");
        let rate = outcome
            .prefill_tok_per_s
            .expect("the admission count keeps the rate on the row");
        let ttft = outcome.ttft_ms.expect("first token was marked") as f64 / 1000.0;
        let expected = 33_347.0 / ttft;
        assert!(
            ((rate - expected) / expected).abs() < 0.001,
            "the rate must be the admission count over the measured ttft: {rate} vs {expected}"
        );

        drop(state);
        let _ = std::fs::remove_file(&db_path);
        let _ = std::fs::remove_file(format!("{}-wal", db_path.display()));
        let _ = std::fs::remove_file(format!("{}-shm", db_path.display()));
    }

    #[tokio::test]
    async fn cancel_route_cancels_the_active_run_and_records_a_cancelled_outcome() {
        let (state, db_path, record) = test_state();
        let backend: Arc<dyn newton_core::InferenceBackend> = Arc::new(MockBackend::new());
        let loaded = loaded(backend, record);
        let cancel = CancellationToken::new();
        let probe = cancel.clone();
        let guard = RunGuard::start(&state, &loaded, None, cancel).unwrap();

        let response = crate::app(state.clone())
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/newton/cancel")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::ACCEPTED);
        let body = to_bytes(response.into_body(), 1024 * 1024).await.unwrap();
        let body: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(body["cancelled"].as_u64(), Some(1));
        assert_eq!(body["outcome_ids"].as_array().unwrap().len(), 1);
        assert!(probe.is_cancelled(), "the route must cancel the run token");

        drop(guard);
        let outcomes = state.models.list_plan_outcomes(10).unwrap();
        assert_eq!(outcomes.len(), 1);
        assert_eq!(outcomes[0].status, "cancelled");
        assert_eq!(outcomes[0].error_kind, None);
        assert_eq!(outcomes[0].cancel_reason.as_deref(), Some("user"));

        let response = crate::app(state.clone())
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/newton/cancel")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::CONFLICT);

        drop(state);
        let _ = std::fs::remove_file(&db_path);
        let _ = std::fs::remove_file(format!("{}-wal", db_path.display()));
        let _ = std::fs::remove_file(format!("{}-shm", db_path.display()));
    }

    #[tokio::test]
    async fn cancel_route_stops_a_stream_and_records_the_cancelled_outcome() {
        let (state, db_path, record) = test_state();
        let backend: Arc<dyn newton_core::InferenceBackend> = Arc::new(MockBackend::new());
        let loaded = loaded(backend, record);
        *state.loaded.write().await = Some(loaded);

        let prompt = (0..128).map(|_| "word").collect::<Vec<_>>().join(" ");
        let request = json!({
            "model": "mock",
            "messages": [{ "role": "user", "content": prompt }],
            "stream": true,
            "max_tokens": 128,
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

        let response_cancel = crate::app(state.clone())
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/newton/cancel")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response_cancel.status(), StatusCode::ACCEPTED);

        let body = to_bytes(response.into_body(), 1024 * 1024).await.unwrap();
        let text = String::from_utf8_lossy(&body);
        assert!(text.contains("[DONE]"), "the stream must end: {text}");
        assert!(text.contains("\"finish_reason\":\"cancel\""));
        assert!(!text.contains("\"finish_reason\":\"stop\""));

        let outcomes = state.models.list_plan_outcomes(10).unwrap();
        assert_eq!(outcomes.len(), 1);
        assert_eq!(outcomes[0].status, "cancelled");
        assert_eq!(outcomes[0].error_kind, None);
        assert_eq!(outcomes[0].cancel_reason.as_deref(), Some("user"));

        drop(state);
        let _ = std::fs::remove_file(&db_path);
        let _ = std::fs::remove_file(format!("{}-wal", db_path.display()));
        let _ = std::fs::remove_file(format!("{}-shm", db_path.display()));
    }

    #[tokio::test]
    async fn engine_off_cancels_stream_with_interrupted_by_engine_off_and_unloads() {
        let (state, db_path, record) = test_state();
        let backend: Arc<dyn newton_core::InferenceBackend> = Arc::new(MockBackend::new());
        let loaded = loaded(backend, record);
        *state.loaded.write().await = Some(loaded);

        let prompt = (0..128).map(|_| "word").collect::<Vec<_>>().join(" ");
        let request = json!({
            "model": "mock",
            "messages": [{ "role": "user", "content": prompt }],
            "stream": true,
            "max_tokens": 128,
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

        let off_state = state.clone();
        let off = tokio::spawn(async move {
            crate::app(off_state)
                .oneshot(
                    Request::builder()
                        .method("POST")
                        .uri("/v1/newton/engine/off")
                        .body(Body::empty())
                        .unwrap(),
                )
                .await
                .unwrap()
        });

        let body = to_bytes(response.into_body(), 1024 * 1024).await.unwrap();
        let text = String::from_utf8_lossy(&body);
        assert!(text.contains("[DONE]"), "the stream must end: {text}");
        let off_response = off.await.unwrap();
        assert_eq!(off_response.status(), StatusCode::OK);
        assert_eq!(state.engine_state().await, EngineState::Off);
        assert!(state.loaded.read().await.is_none());

        let outcomes = state.models.list_plan_outcomes(10).unwrap();
        assert_eq!(outcomes.len(), 1);
        assert_eq!(outcomes[0].status, "failed");
        assert_eq!(
            outcomes[0].error_kind.as_deref(),
            Some("interrupted_by_engine_off")
        );
        assert_eq!(outcomes[0].outcome, "failed");
        assert_eq!(outcomes[0].stage, "generate");
        assert_eq!(outcomes[0].cancel_reason, None);
        assert!(text.contains("\"finish_reason\":\"error\""));
        assert!(text.contains("\"error_kind\":\"interrupted_by_engine_off\""));
        assert!(!text.contains("\"finish_reason\":\"stop\""));
        assert!(!text.contains("\"finish_reason\":\"length\""));

        let status_response = crate::app(state.clone())
            .oneshot(
                Request::builder()
                    .method("GET")
                    .uri("/v1/newton/engine")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(status_response.status(), StatusCode::OK);
        let status_body = to_bytes(status_response.into_body(), 1024 * 1024)
            .await
            .unwrap();
        let status: Value = serde_json::from_slice(&status_body).unwrap();
        assert_eq!(status["state"], "off");
        assert!(status["loaded_model"].is_null());
        assert_eq!(status["active_runs"], 0);
        assert_eq!(status["reservations"], 0);

        let chat_request = json!({
            "messages": [{ "role": "user", "content": "hello" }],
        });
        let chat_off = crate::app(state.clone())
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/chat/completions")
                    .header("content-type", "application/json")
                    .body(Body::from(chat_request.to_string()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(chat_off.status(), StatusCode::CONFLICT);
        let chat_body = to_bytes(chat_off.into_body(), 1024 * 1024).await.unwrap();
        let chat_error: Value = serde_json::from_slice(&chat_body).unwrap();
        assert_eq!(chat_error["error"]["code"], "engine_off");

        let on_response = crate::app(state.clone())
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/newton/engine/on")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(on_response.status(), StatusCode::OK);
        assert_eq!(state.engine_state().await, EngineState::On);

        drop(state);
        let _ = std::fs::remove_file(&db_path);
        let _ = std::fs::remove_file(format!("{}-wal", db_path.display()));
        let _ = std::fs::remove_file(format!("{}-shm", db_path.display()));
    }

    #[tokio::test]
    async fn engine_off_cancels_a_non_stream_run_without_a_finished_event() {
        let (state, db_path, record) = test_state();
        let backend = Arc::new(ScriptedBackend::new(ScriptMode::CloseOnCancel));
        let generating = backend.generating.clone();
        let backend: Arc<dyn newton_core::InferenceBackend> = backend;
        *state.loaded.write().await = Some(loaded(backend, record));

        let request = json!({
            "model": "mock",
            "messages": [{ "role": "user", "content": "hello" }],
            "max_tokens": 8,
        });
        let chat_state = state.clone();
        let chat = tokio::spawn(async move {
            crate::app(chat_state)
                .oneshot(
                    Request::builder()
                        .method("POST")
                        .uri("/v1/chat/completions")
                        .header("content-type", "application/json")
                        .body(Body::from(request.to_string()))
                        .unwrap(),
                )
                .await
                .unwrap()
        });

        let deadline = tokio::time::Instant::now() + std::time::Duration::from_secs(2);
        while !generating.load(Ordering::SeqCst) {
            assert!(
                tokio::time::Instant::now() < deadline,
                "the run must register before off"
            );
            tokio::time::sleep(std::time::Duration::from_millis(5)).await;
        }

        let report = state.engine_off().await.unwrap();
        assert_eq!(report["state"], "off");
        assert!(state.scheduler.reservations().is_empty());
        assert!(state.loaded.read().await.is_none());

        let response = chat.await.unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let body = to_bytes(response.into_body(), 1024 * 1024).await.unwrap();
        let response: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(response["choices"][0]["finish_reason"], "error");
        assert_eq!(
            response["error"]["error_kind"],
            "interrupted_by_engine_off"
        );

        let outcomes = state.models.list_plan_outcomes(10).unwrap();
        assert_eq!(outcomes.len(), 1);
        assert_eq!(outcomes[0].stage, "generate");
        assert_eq!(outcomes[0].status, "failed");
        assert_eq!(outcomes[0].outcome, "failed");
        assert_eq!(outcomes[0].cancel_reason, None);
        assert_eq!(
            outcomes[0].error_kind.as_deref(),
            Some("interrupted_by_engine_off")
        );

        drop(state);
        let _ = std::fs::remove_file(&db_path);
        let _ = std::fs::remove_file(format!("{}-wal", db_path.display()));
        let _ = std::fs::remove_file(format!("{}-shm", db_path.display()));
    }

    #[tokio::test]
    async fn chat_without_max_tokens_gets_the_rest_of_the_context() {
        let (state, db_path, record) = test_state();
        let backend = Arc::new(ScriptedBackend::new(ScriptMode::CloseImmediately));
        let as_trait: Arc<dyn InferenceBackend> = backend.clone();
        *state.loaded.write().await = Some(loaded(as_trait, record));

        let request = json!({
            "model": "mock",
            "messages": [{ "role": "user", "content": "hello" }],
            "stream": true,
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
        // Without a cap the model gets the rest of its context: the plan
        // holds 4,096 tokens and the prompt estimate is 9, so the backend
        // must see 4,087, not a fixed default.
        assert_eq!(
            backend.last_max_tokens.load(Ordering::SeqCst),
            4_087,
            "the chat must send the context-minus-prompt cap to the backend"
        );

        drop(response);
        drop(state);
        let _ = std::fs::remove_file(&db_path);
        let _ = std::fs::remove_file(format!("{}-wal", db_path.display()));
        let _ = std::fs::remove_file(format!("{}-shm", db_path.display()));
    }

    /// A copy of the fixture with its own name and a larger declared context, so
    /// the balanced and performance profiles differ and the store keeps two
    /// records instead of one shared by equal bytes.
    fn model_with_context(dir: &std::path::Path, name: &str, context: u32) -> std::path::PathBuf {
        let source = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../newton-models/tests/fixtures/tinymoe2m.F16.gguf");
        let mut bytes = std::fs::read(&source).unwrap();
        let key = b"context_length";
        let at = bytes
            .windows(key.len())
            .position(|window| window == key)
            .expect("the fixture must declare a context length")
            + key.len();
        // The key is followed by the GGUF value type (u32 = 4) and the value.
        assert_eq!(&bytes[at..at + 4], &4u32.to_le_bytes());
        bytes[at + 4..at + 8].copy_from_slice(&context.to_le_bytes());

        let name_key = b"general.name";
        let name_at = bytes
            .windows(name_key.len())
            .position(|window| window == name_key)
            .expect("the fixture must declare a name")
            + name_key.len();
        // A string value: type (u32 = 8), then the length (u64), then the bytes.
        assert_eq!(&bytes[name_at..name_at + 4], &8u32.to_le_bytes());
        let length = u64::from_le_bytes(bytes[name_at + 4..name_at + 12].try_into().unwrap()) as usize;
        assert_eq!(length, name.len(), "the new name must fit the old one");
        bytes[name_at + 12..name_at + 12 + length].copy_from_slice(name.as_bytes());

        let path = dir.join(format!("{name}.gguf"));
        std::fs::write(&path, bytes).unwrap();
        path
    }

    async fn chat(state: &Arc<AppState>, model: &str, prompt: &str) -> Response {
        let request = json!({
            "model": model,
            "messages": [{ "role": "user", "content": prompt }],
            "stream": false,
            // The mock backend sleeps before each token, so keep the answer
            // short: the test is about the load, not the text.
            "max_tokens": 4,
        });
        crate::app(state.clone())
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/chat/completions")
                    .header("content-type", "application/json")
                    .body(Body::from(request.to_string()))
                    .unwrap(),
            )
            .await
            .unwrap()
    }

    async fn loaded_model(state: &Arc<AppState>) -> (i64, u32) {
        let loaded = state
            .loaded
            .read()
            .await
            .clone()
            .expect("a model must be loaded");
        (loaded.record.id, loaded.plan.context_tokens)
    }

    /// A state with the given free VRAM and host RAM, with split placement
    /// allowed and the VRAM reading capped, the way newtond runs on a mixed
    /// machine. The ceiling tests need to move those numbers, because a
    /// ceiling that only reads VRAM and a ceiling that reads both disagree
    /// exactly when one of them is the binding budget.
    fn state_with_memory(
        tag: &str,
        vram_free: u64,
        ram_total: u64,
        ram_available: u64,
    ) -> (Arc<AppState>, std::path::PathBuf) {
        let dir = newton_test_support::test_tempdir(tag);
        let unique = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|duration| duration.as_nanos())
            .unwrap_or(0);
        let path = dir.join(format!("newton-{tag}-{unique}.db"));
        let store = ModelStore::open(&path).unwrap();
        let backend: Arc<dyn newton_core::InferenceBackend> = Arc::new(MockBackend::new());
        let mut backends = newton_backends::BackendRegistry::new();
        backends.register(backend).expect("the backend registers");
        let hardware = HardwareInfo {
            cpu: CpuInfo {
                brand: "test".into(),
                logical_cores: 8,
                physical_cores: 4,
                arch: "x86_64".into(),
            },
            memory: MemoryInfo {
                total_bytes: ram_total,
                available_bytes: ram_available,
            },
            gpus: vec![GpuInfo {
                vendor: GpuVendor::Nvidia,
                name: "test gpu".into(),
                vram_total_bytes: Some(vram_free),
                vram_free_bytes: Some(vram_free),
                driver: None,
                accelerators: vec![Accelerator::Cuda],
            }],
            ..Default::default()
        };
        let state = AppState::new(hardware, backends, store, None)
            .with_vram_cap_bytes(Some(vram_free))
            .with_split_placement(true);
        // The probe prints the plan geometry the ceiling tests assert on, so a
        // failing run says which budget bound it. Run with --nocapture.
        (Arc::new(state), path)
    }

    /// The reply arithmetic, both halves of it. The refusal itself is the
    /// ceiling check in `ensure_context_for_prompt`; what is tested here is
    /// which number the reserve uses, because getting it wrong refused a
    /// 4,430-token prompt on a 6,027-token plan over a default of 4,096.
    #[test]
    fn default_reply_budget_is_clamped_to_remaining_context() {
        assert_eq!(reply_budget_for(None, Some(6_027), 4_430), 1_597);
        // Nothing loaded yet, so no ceiling is known: the default stands and
        // the load plans for it.
        assert_eq!(reply_budget_for(None, None, 4_430), DEFAULT_REPLY_BUDGET_TOKENS);
        // A short prompt on a big plan keeps the whole default.
        assert_eq!(reply_budget_for(None, Some(65_536), 100), DEFAULT_REPLY_BUDGET_TOKENS);
        // A prompt that already fills the ceiling reserves nothing, and a
        // zero budget is a zero, never a wrap.
        assert_eq!(reply_budget_for(None, Some(4_430), 4_430), 0);
        assert_eq!(reply_budget_for(None, Some(4_430), 9_000), 0);
    }

    /// Tool schemas are context the engine reads. A client that ships a large
    /// one must be planned for it, or the request is refused at the loaded
    /// context after the fact (23,785 tokens against an 8,192 plan).
    #[test]
    fn tool_schemas_count_toward_the_prompt() {
        let small = vec![serde_json::json!({"type":"function","function":{"name":"read_file"}})];
        let large = vec![serde_json::json!({
            "type": "function",
            "function": { "name": "edit", "description": "x".repeat(60_000) }
        })];
        let small_tokens = tools_prompt_tokens(&small);
        let large_tokens = tools_prompt_tokens(&large);
        assert!(small_tokens > 0, "a schema is never free");
        assert!(
            large_tokens > 20_000,
            "60,000 characters of schema must charge the context: {large_tokens}"
        );
        assert_eq!(tools_prompt_tokens(&[]), 0);
    }

    #[test]
    fn explicit_max_tokens_keeps_the_clients_number() {
        // The client's own contract is never rewritten: it either fits and is
        // served, or the ceiling check refuses with the arithmetic to act on.
        assert_eq!(reply_budget_for(Some(4_096), Some(6_027), 4_430), 4_096);
        assert_eq!(reply_budget_for(Some(64), Some(6_027), 4_430), 64);
        assert_eq!(reply_budget_for(Some(9_999), Some(6_027), 4_430), 9_999);
    }

    /// The ceiling is the largest context the machine can plan, and it reads
    /// host RAM as well as the card. A 128 GiB box admits the model's whole
    /// trained context even though the KV does not fit the card; the same
    /// model with 1 GiB of RAM cannot.
    #[tokio::test]
    async fn largest_fitting_context_accounts_for_ram() {
        const GIB: u64 = 1024 * 1024 * 1024;
        let (roomy, roomy_db) =
            state_with_memory("newton-ceiling-roomy", 8 * GIB, 128 * GIB, 120 * GIB);
        let roomy_record = roomy
            .models
            .import_gguf(&model_with_context(roomy_db.parent().unwrap(), "Rr", 32_768))
            .unwrap();
        let with_ram = roomy.max_fitting_context(&roomy_record);
        assert_eq!(
            with_ram, 32_768,
            "the trained context fits when the KV has host RAM to land in"
        );

        // 700 MiB of host RAM does not hold this model's weights, so no
        // context fits and the ceiling says so instead of repeating the
        // roomy box's number.
        let (starved, starved_db) =
            state_with_memory("newton-ceiling-starved", 8 * GIB, GIB, 700 * 1024 * 1024);
        let starved_record = starved
            .models
            .import_gguf(&model_with_context(starved_db.parent().unwrap(), "Ss", 32_768))
            .unwrap();
        let without_ram = starved.max_fitting_context(&starved_record);
        assert!(
            without_ram < with_ram,
            "a RAM-starved box must not plan the same context: {without_ram} vs {with_ram}"
        );
        assert!(
            without_ram < 8_192,
            "the ceiling must fall with the RAM budget, not hold at {without_ram}"
        );

        let _ = std::fs::remove_dir_all(roomy_db.parent().unwrap());
        let _ = std::fs::remove_dir_all(starved_db.parent().unwrap());
    }

    /// Growth past the old VRAM-only ceiling moves the KV into host RAM
    /// instead of refusing the context. The gate reads the plan's own claim,
    /// so this asserts the claim and not a label.
    #[tokio::test]
    async fn growth_to_32768_moves_kv_to_ram() {
        const GIB: u64 = 1024 * 1024 * 1024;
        let (state, db_path) = state_with_memory("newton-grow-ram", 8 * GIB, 128 * GIB, 120 * GIB);
        let dir = db_path.parent().unwrap().to_path_buf();
        let record = state
            .models
            .import_gguf(&model_with_context(&dir, "Gg", 32_768))
            .unwrap();
        let balanced = state
            .load_model(record.clone(), Profile::Balanced, None, false)
            .await
            .unwrap();
        assert_eq!(balanced.plan.context_tokens, 8_192);

        let grown = state
            .load_model_for_prompt(record, Profile::Balanced, None, false, 32_768)
            .await
            .unwrap();
        assert_eq!(
            grown.plan.context_tokens, 32_768,
            "the RAM-aware ceiling admits what the card alone refused"
        );
        assert!(grown.plan.kv_cache_bytes > balanced.plan.kv_cache_bytes);
        assert!(
            grown.plan.claim.ram_bytes > balanced.plan.claim.ram_bytes,
            "the KV that does not fit the card must land in RAM: {} vs {}",
            grown.plan.claim.ram_bytes,
            balanced.plan.claim.ram_bytes
        );
        drop(grown);
        drop(balanced);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A request-sized plan rounds up to its step, covers the requirement,
    /// and stays inside both budgets.
    #[tokio::test]
    async fn request_sized_plan_does_not_exceed_both_budgets() {
        const GIB: u64 = 1024 * 1024 * 1024;
        let (state, db_path) =
            state_with_memory("newton-request-sized", 8 * GIB, 128 * GIB, 120 * GIB);
        let dir = db_path.parent().unwrap().to_path_buf();
        let record = state
            .models
            .import_gguf(&model_with_context(&dir, "Qq", 65_536))
            .unwrap();
        let loaded = state
            .load_model_for_prompt(record, Profile::Balanced, None, false, 21_721)
            .await
            .unwrap();
        assert_eq!(
            loaded.plan.context_tokens, 24_576,
            "the requirement rounds up to the 4,096 step, not to the profile target"
        );
        assert!(
            loaded.plan.claim.vram_bytes <= 8 * GIB,
            "the VRAM claim must stay inside the card: {}",
            loaded.plan.claim.vram_bytes
        );
        assert!(
            loaded.plan.claim.ram_bytes <= 120 * GIB,
            "the RAM claim must stay inside host memory: {}",
            loaded.plan.claim.ram_bytes
        );
        drop(loaded);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A state with real RAM, so a big context passes admission. The default
    /// test hardware has none, and every load would fail with `insufficient_ram`.
    fn roomy_state() -> (Arc<AppState>, std::path::PathBuf) {
        let dir = newton_test_support::test_tempdir("context-floor");
        // A unique database per call: tests that use this state run in
        // parallel and must not share a SQLite file.
        let unique = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|duration| duration.as_nanos())
            .unwrap_or(0);
        let path = dir.join(format!("newton-floor-{unique}.db"));
        let store = ModelStore::open(&path).unwrap();
        let backend: Arc<dyn newton_core::InferenceBackend> = Arc::new(MockBackend::new());
        let mut backends = newton_backends::BackendRegistry::new();
        backends.register(backend).expect("the backend registers");
        let hardware = HardwareInfo {
            memory: newton_core::MemoryInfo {
                total_bytes: 64 * 1024 * 1024 * 1024,
                available_bytes: 60 * 1024 * 1024 * 1024,
            },
            ..Default::default()
        };
        (Arc::new(AppState::new(hardware, backends, store, None)), path)
    }

    #[tokio::test]
    async fn a_model_switch_after_a_long_prompt_keeps_the_big_context() {
        let (state, db_path) = roomy_state();
        let dir = db_path.parent().unwrap();
        // The fixture names itself "Hf", so each copy takes a new two-letter
        // name of the same length.
        let first = state
            .models
            .import_gguf(&model_with_context(dir, "Aa", 32_768))
            .unwrap();
        let second = state
            .models
            .import_gguf(&model_with_context(dir, "Bb", 32_768))
            .unwrap();
        assert_ne!(first.id, second.id, "each copy needs its own record");

        // Start like a plain engine start: the balanced profile stops at 8,192.
        let loaded = state
            .load_model(first.clone(), Profile::Balanced, None, false)
            .await
            .unwrap();
        assert_eq!(loaded.plan.context_tokens, 8_192);

        // About 13,000 tokens: over the balanced 8,192 and under 32,768.
        let long = "The engine keeps the ledger of every reservation in memory. ".repeat(600);
        let response = chat(&state, &first.name, &long).await;
        assert_eq!(response.status(), StatusCode::OK);
        let (_, plan) = loaded_model(&state).await;
        assert!(plan > 8_192, "the long prompt must grow the context: {plan}");

        // A small prompt that names another model must load it at the context
        // the long prompt needed, not back at 8,192, so the next long prompt
        // plans no reload.
        let response = chat(&state, &second.name, "hello").await;
        assert_eq!(response.status(), StatusCode::OK);
        let (switched, context) = loaded_model(&state).await;
        assert_eq!(switched, second.id, "the named model must be the loaded one");
        assert_eq!(
            context, 32_768,
            "the switch must keep the big context, not drop to 8,192"
        );

        let response = chat(&state, &second.name, &long).await;
        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(
            loaded_model(&state).await,
            (second.id, 32_768),
            "the long prompt must not plan a reload"
        );

        cleanup(state, &db_path);
    }

    #[tokio::test]
    async fn a_tool_call_reply_has_no_index_and_finishes_with_tool_calls() {
        let (state, db_path, record) = test_state();
        let backend = Arc::new(ScriptedBackend::new(ScriptMode::ToolCall));
        let as_trait: Arc<dyn InferenceBackend> = backend.clone();
        *state.loaded.write().await = Some(loaded(as_trait, record));

        let response = crate::app(state.clone())
            .oneshot(tool_request(false))
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(
            backend.last_tools.load(Ordering::SeqCst),
            1,
            "the schema must reach the backend"
        );
        let body = to_bytes(response.into_body(), 1024 * 1024).await.unwrap();
        let reply: Value = serde_json::from_slice(&body).unwrap();
        let choice = &reply["choices"][0];
        assert_eq!(choice["finish_reason"], "tool_calls");
        assert!(choice["message"]["content"].is_null());
        let calls = choice["message"]["tool_calls"]
            .as_array()
            .expect("message.tool_calls must be a list");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0]["function"]["name"], "get_weather");
        assert_eq!(calls[0]["function"]["arguments"], "{\"city\":\"Lisbon\"}");
        assert!(
            calls[0].get("index").is_none(),
            "a normal reply carries no index, as OpenAI sends it"
        );

        cleanup(state, &db_path);
    }

    #[tokio::test]
    async fn a_tool_result_gets_a_text_answer() {
        let (state, db_path, record) = test_state();
        let backend = Arc::new(ScriptedBackend::new(ScriptMode::Answer));
        let as_trait: Arc<dyn InferenceBackend> = backend.clone();
        *state.loaded.write().await = Some(loaded(as_trait, record));

        // The second turn of a tool loop: the model asked for a call, and the
        // client sends the result back. `content: null` is what OpenAI clients
        // send on the assistant message that carries the call.
        let request = json!({
            "model": "mock",
            "messages": [
                { "role": "user", "content": "weather in Lisbon?" },
                {
                    "role": "assistant",
                    "content": null,
                    "tool_calls": [{
                        "id": "call_1",
                        "type": "function",
                        "function": {
                            "name": "get_weather",
                            "arguments": "{\"city\":\"Lisbon\"}"
                        }
                    }],
                },
                { "role": "tool", "tool_call_id": "call_1", "content": "22 C and clear sky" },
            ],
            "tools": [{ "type": "function", "function": { "name": "get_weather" } }],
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

        assert_eq!(
            *backend.tool_message_ids.lock().unwrap(),
            vec!["call_1".to_string()],
            "the tool result must reach the engine with its call id"
        );
        let body = to_bytes(response.into_body(), 1024 * 1024).await.unwrap();
        let reply: Value = serde_json::from_slice(&body).unwrap();
        let choice = &reply["choices"][0];
        assert_eq!(choice["finish_reason"], "stop");
        assert_eq!(choice["message"]["content"], "It is 22 C.");
        assert!(
            choice["message"]["tool_calls"].is_null(),
            "the answer is text, not another call"
        );

        cleanup(state, &db_path);
    }

    #[tokio::test]
    async fn a_streamed_tool_call_delta_carries_its_index() {
        let (state, db_path, record) = test_state();
        let backend: Arc<dyn InferenceBackend> =
            Arc::new(ScriptedBackend::new(ScriptMode::ToolCall));
        *state.loaded.write().await = Some(loaded(backend, record));

        let response = crate::app(state.clone())
            .oneshot(tool_request(true))
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let body = to_bytes(response.into_body(), 1024 * 1024).await.unwrap();
        let text = String::from_utf8_lossy(&body);

        let mut streamed_index: Option<Value> = None;
        let mut finish_reason: Option<Value> = None;
        for line in text.lines() {
            let Some(data) = line.strip_prefix("data:") else {
                continue;
            };
            let data = data.trim();
            if data == "[DONE]" {
                break;
            }
            let chunk: Value = serde_json::from_str(data).unwrap();
            let choice = &chunk["choices"][0];
            if let Some(calls) = choice["delta"]["tool_calls"].as_array() {
                streamed_index = Some(calls[0]["index"].clone());
            }
            if !choice["finish_reason"].is_null() {
                finish_reason = Some(choice["finish_reason"].clone());
            }
        }
        assert_eq!(streamed_index, Some(json!(0)), "the delta must carry its index");
        assert_eq!(finish_reason, Some(json!("tool_calls")));

        cleanup(state, &db_path);
    }

    #[tokio::test]
    async fn a_slow_first_token_still_streams_keepalives_and_the_answer() {
        let (state, db_path, record) = test_state();
        let backend: Arc<dyn InferenceBackend> =
            Arc::new(ScriptedBackend::new(ScriptMode::SlowFirstToken));
        *state.loaded.write().await = Some(loaded(backend, record));

        let response = crate::app(state.clone())
            .oneshot(chat_request(true))
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let body = to_bytes(response.into_body(), 1024 * 1024).await.unwrap();
        let text = String::from_utf8_lossy(&body);

        assert!(
            text.contains(": keepalive"),
            "the silent prefill must send keepalive comments: {text}"
        );
        assert!(
            text.contains("It is "),
            "the run must still answer after the keepalives: {text}"
        );
        assert!(text.contains("[DONE]"), "the stream must end: {text}");

        cleanup(state, &db_path);
    }

    // The lifecycle tests spawn, kill, and poll real processes named
    // strata-poly.exe; a concurrent test's engine would break another
    // test's by-name poll and any by-name kill. One lock serializes them.
    static STRATA_LIFECYCLE_LOCK: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

    /// A codec where text bytes are ids and back: the lifecycle tests
    /// exercise the kill and the crash, not the tokenizer.
    struct ByteCodec;
    impl newton_backends::strata_poly::PromptCodec for ByteCodec {
        fn encode(&self, text: &str) -> std::result::Result<Vec<u32>, String> {
            Ok(text.bytes().map(|byte| byte as u32).collect())
        }
        fn id_bytes(&self, id: u32) -> std::result::Result<Vec<u8>, String> {
            Ok(vec![id as u8])
        }
    }

    /// Every live strata-poly.exe PID, from PowerShell's process list.
    /// tasklist through `cmd /C` mangles the quoted /FI filter -- the old
    /// by-name poll errored on every call and passed vacuously on the
    /// empty answer; this invocation cannot fail that way.
    #[cfg(test)]
    fn strata_poly_pids() -> Vec<u32> {
        let output = std::process::Command::new("powershell")
            .args([
                "-NoProfile",
                "-Command",
                "(Get-Process -Name 'strata-poly' -ErrorAction SilentlyContinue).Id",
            ])
            .output()
            .expect("powershell runs");
        String::from_utf8_lossy(&output.stdout)
            .split_whitespace()
            .filter_map(|token| token.parse::<u32>().ok())
            .collect()
    }

    /// The lifecycle harness: a real strata-poly.exe child (the stubborn
    /// helper), the fake discovery tree around it, and a state whose
    /// strata backend loaded the test model through the real path.
    /// Returns the state, the database path, the tree, and the engine
    /// child's PID (the one process the helper spawns).
    async fn strata_lifecycle_harness() -> (
        Arc<AppState>,
        std::path::PathBuf,
        std::path::PathBuf,
        u32,
    ) {
        let helper = std::path::PathBuf::from(env!("OUT_DIR")).join(format!(
            "newton-stubborn-backend{}",
            std::env::consts::EXE_SUFFIX
        ));
        assert!(
            helper.exists(),
            "the stubborn backend helper must be built: {}",
            helper.display()
        );

        // The fake discovery tree: the helper, as strata-poly.exe, with the
        // BUILD.json the pin's version check reads.
        let tree = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../target/test-tmp")
            .join(format!(
                "strata-tree-{}-{}",
                std::process::id(),
                std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .unwrap()
                    .as_nanos()
            ));
        let engine_dir = tree.join("engine-poly");
        std::fs::create_dir_all(&engine_dir).unwrap();
        let exe = engine_dir.join("strata-poly.exe");
        std::fs::copy(&helper, &exe).unwrap();
        std::fs::write(
            engine_dir.join("BUILD.json"),
            r#"{"version": "0.1.66", "src": "da0e075dee237a14"}"#,
        )
        .unwrap();

        let before = strata_poly_pids();

        // The state: the strata backend in the registry, on hardware whose
        // GPU matches its capabilities.
        let dir = newton_test_support::test_tempdir("strata-lifecycle");
        let db_path = dir.join(format!(
            "strata-lifecycle-{}-{}.db",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let store = ModelStore::open(&db_path).unwrap();
        let fixture = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../newton-models/tests/fixtures/tinymoe2m.F16.gguf");
        let record = store.import_gguf(&fixture).unwrap();
        let mut backends = newton_backends::BackendRegistry::new();
        backends.register(Arc::new(newton_backends::strata_poly::StrataPolyBackend::new(
            vec![tree.clone()],
            newton_backends::strata_poly::PackSpec {
                verify_runtime: false,
                ..Default::default()
            },
            Arc::new(
                |_gguf: &std::path::Path| {
                    Ok(Arc::new(ByteCodec)
                        as Arc<dyn newton_backends::strata_poly::PromptCodec>)
                },
            ),
        ))).expect("the backend registers");
        let hardware = HardwareInfo {
            cpu: CpuInfo {
                brand: "test".into(),
                logical_cores: 8,
                physical_cores: 4,
                arch: "x86_64".into(),
            },
            memory: MemoryInfo {
                total_bytes: 8 * 1024 * 1024 * 1024,
                available_bytes: 6 * 1024 * 1024 * 1024,
            },
            gpus: vec![GpuInfo {
                vendor: GpuVendor::Nvidia,
                name: "test gpu".into(),
                vram_total_bytes: Some(8 * 1024 * 1024 * 1024),
                vram_free_bytes: Some(8 * 1024 * 1024 * 1024),
                driver: None,
                accelerators: vec![Accelerator::Cuda],
            }],
            ..Default::default()
        };
        let state = Arc::new(AppState::new(hardware, backends, store, None));
        let loaded = state
            .load_model(record, Profile::Balanced, None, false)
            .await
            .expect("the strata engine loads through the real path");
        assert_eq!(loaded.backend_name, "strata_poly");

        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
        let pid = loop {
            let fresh: Vec<u32> = strata_poly_pids()
                .into_iter()
                .filter(|pid| !before.contains(pid))
                .collect();
            if let [pid] = fresh[..] {
                break pid;
            }
            assert!(
                std::time::Instant::now() < deadline,
                "the engine child never appeared in tasklist"
            );
            tokio::time::sleep(std::time::Duration::from_millis(100)).await;
        };
        (state, db_path, tree, pid)
    }

    /// The lifecycle gate, engine-off origin, pinned by name: a killed
    /// engine with the off origin writes interrupted_by_engine_off. The
    /// helper plays the engine badly on purpose -- it streams `T` lines
    /// forever and ignores `STOP` and `QUIT` -- so only the forced kill
    /// ends it. Off must deliver: the stream ends, the row is
    /// failed/failed/interrupted_by_engine_off at stage generate, and no
    /// process named strata-poly.exe survives.
    #[tokio::test]
    async fn killed_engine_with_engine_off_origin_writes_interrupted_by_engine_off() {
        let _lifecycle = STRATA_LIFECYCLE_LOCK.lock().await;
        let (state, db_path, tree, _pid) = strata_lifecycle_harness().await;

        // A generation in flight: the helper streams T lines forever.
        let chat_state = state.clone();
        let chat = tokio::spawn(async move {
            crate::app(chat_state)
                .oneshot(chat_request(true))
                .await
                .unwrap()
        });
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        while state.active_generation_count() == 0 {
            assert!(
                std::time::Instant::now() < deadline,
                "the run never registered"
            );
            tokio::time::sleep(std::time::Duration::from_millis(20)).await;
        }

        // Engine off, mid-stream. The helper ignores STOP: only the forced
        // kill ends it.
        let off_state = state.clone();
        let off = tokio::spawn(async move {
            crate::app(off_state)
                .oneshot(
                    Request::builder()
                        .method("POST")
                        .uri("/v1/newton/engine/off")
                        .body(Body::empty())
                        .unwrap(),
                )
                .await
                .unwrap()
        });

        let body = tokio::time::timeout(
            std::time::Duration::from_secs(30),
            to_bytes(chat.await.unwrap().into_body(), 1024 * 1024),
        )
        .await
        .expect("the stream must end in bounded time once off force-stops the engine")
        .unwrap();
        let text = String::from_utf8_lossy(&body);
        assert!(text.contains("[DONE]"), "the stream must end: {text}");
        assert!(
            text.contains("interrupted_by_engine_off"),
            "the stream says the off did it: {text}"
        );
        let off_response = tokio::time::timeout(
            std::time::Duration::from_secs(30),
            off,
        )
        .await
        .expect("engine off must not hang behind a stubborn engine")
        .unwrap();
        assert_eq!(off_response.status(), StatusCode::OK);
        assert_eq!(state.engine_state().await, EngineState::Off);
        assert!(state.loaded.read().await.is_none());

        // The load's own row is stage load; the gate is about the run.
        let outcomes = state.models.list_plan_outcomes(10).unwrap();
        let rows: Vec<_> = outcomes
            .into_iter()
            .filter(|row| row.stage == "generate")
            .collect();
        assert_eq!(rows.len(), 1, "one inference row: {rows:?}");
        assert_eq!(rows[0].status, "failed");
        assert_eq!(rows[0].outcome, "failed");
        assert_eq!(
            rows[0].error_kind.as_deref(),
            Some("interrupted_by_engine_off")
        );
        assert_eq!(rows[0].stage, "generate");

        // The tree: no process named strata-poly.exe survives the off.
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
        loop {
            let survivors = strata_poly_pids();
            if survivors.is_empty() {
                break;
            }
            assert!(
                std::time::Instant::now() < deadline,
                "a strata-poly.exe survived the engine off: {survivors:?}"
            );
            tokio::time::sleep(std::time::Duration::from_millis(250)).await;
        }

        std::fs::remove_dir_all(&tree).ok();
        cleanup(state, &db_path);
    }

    /// The lifecycle gate, user origin, pinned by name: a user
    /// `POST /cancel` whose engine dies under it writes the clean user
    /// cancel -- status cancelled, no error_kind, cancel_reason user --
    /// never the off row, and never a failed cancel_error that blames the
    /// user's cancel for the kill. The kill here is external (taskkill by
    /// PID, not engine/off, not force_stop), so the run's only facts are:
    /// token dead, backend gone. Without the origin-consulting rewrite
    /// this row comes out failed/cancel_error.
    #[tokio::test]
    async fn killed_engine_with_user_origin_writes_cancelled_not_interrupted_by_engine_off() {
        let _lifecycle = STRATA_LIFECYCLE_LOCK.lock().await;
        let (state, db_path, tree, pid) = strata_lifecycle_harness().await;

        // A generation in flight: the helper streams T lines forever.
        let chat_state = state.clone();
        let chat = tokio::spawn(async move {
            crate::app(chat_state)
                .oneshot(chat_request(true))
                .await
                .unwrap()
        });
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        while state.active_generation_count() == 0 {
            assert!(
                std::time::Instant::now() < deadline,
                "the run never registered"
            );
            tokio::time::sleep(std::time::Duration::from_millis(20)).await;
        }

        // The user cancels, mid-stream.
        let cancel_state = state.clone();
        let cancel = tokio::spawn(async move {
            crate::app(cancel_state)
                .oneshot(
                    Request::builder()
                        .method("POST")
                        .uri("/v1/newton/cancel")
                        .body(Body::empty())
                        .unwrap(),
                )
                .await
                .unwrap()
        });
        let cancel_response = tokio::time::timeout(std::time::Duration::from_secs(10), cancel)
            .await
            .expect("the cancel route must answer while the engine streams")
            .unwrap();
        assert_eq!(cancel_response.status(), StatusCode::ACCEPTED);

        // Then the engine dies externally: not engine/off, not force_stop.
        let killed = std::process::Command::new("cmd")
            .args(["/C", &format!("taskkill /F /PID {pid}")])
            .output()
            .expect("taskkill runs");
        assert!(
            killed.status.success(),
            "taskkill must kill the engine child: {}",
            String::from_utf8_lossy(&killed.stdout)
        );

        let body = tokio::time::timeout(
            std::time::Duration::from_secs(30),
            to_bytes(chat.await.unwrap().into_body(), 1024 * 1024),
        )
        .await
        .expect("the stream must end in bounded time once the engine is gone")
        .unwrap();
        let text = String::from_utf8_lossy(&body);
        assert!(text.contains("[DONE]"), "the stream must end: {text}");

        // The load's own row is stage load; the gate is about the run.
        let outcomes = state.models.list_plan_outcomes(10).unwrap();
        let rows: Vec<_> = outcomes
            .into_iter()
            .filter(|row| row.stage == "generate")
            .collect();
        assert_eq!(rows.len(), 1, "one inference row: {rows:?}");
        assert_eq!(rows[0].status, "cancelled");
        assert_eq!(rows[0].outcome, "cancelled");
        assert_eq!(rows[0].error_kind, None);
        assert_eq!(rows[0].cancel_reason.as_deref(), Some("user"));
        assert_eq!(rows[0].stage, "generate");

        // The tree: the killed PID is gone.
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
        loop {
            let output = std::process::Command::new("powershell")
                .args([
                    "-NoProfile",
                    "-Command",
                    &format!("(Get-Process -Id {pid} -ErrorAction SilentlyContinue).Id"),
                ])
                .output()
                .expect("powershell runs");
            let text = String::from_utf8_lossy(&output.stdout);
            if !text.contains(&pid.to_string()) {
                break;
            }
            assert!(
                std::time::Instant::now() < deadline,
                "the engine child survived the kill: {text}"
            );
            tokio::time::sleep(std::time::Duration::from_millis(250)).await;
        }

        std::fs::remove_dir_all(&tree).ok();
        cleanup(state, &db_path);
    }

    /// The origin question's other half at the engine level: a genuine
    /// engine death -- the helper crashes on its own GEN, no cancel, no
    /// kill -- with the run's token still alive writes `backend_exited`.
    /// Only the dead-token kill is intercepted as Cancelled; a live-token
    /// crash keeps its own kind.
    #[tokio::test]
    async fn engine_crash_with_live_token_writes_backend_exited() {
        let _lifecycle = STRATA_LIFECYCLE_LOCK.lock().await;
        let (state, db_path, tree, _pid) = strata_lifecycle_harness().await;

        // The byte codec turns "crash" into the id sequence the helper
        // crashes on. No cancel, no off: the engine dies on its own.
        let request = json!({
            "model": "mock",
            "messages": [{ "role": "user", "content": "crash" }],
            "stream": true,
            "max_tokens": 8,
        });
        let chat_state = state.clone();
        let chat = tokio::spawn(async move {
            crate::app(chat_state)
                .oneshot(
                    Request::builder()
                        .method("POST")
                        .uri("/v1/chat/completions")
                        .header("content-type", "application/json")
                        .body(Body::from(request.to_string()))
                        .unwrap(),
                )
                .await
                .unwrap()
        });
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        while state.active_generation_count() == 0 {
            assert!(
                std::time::Instant::now() < deadline,
                "the run never registered"
            );
            tokio::time::sleep(std::time::Duration::from_millis(20)).await;
        }

        let body = tokio::time::timeout(
            std::time::Duration::from_secs(30),
            to_bytes(chat.await.unwrap().into_body(), 1024 * 1024),
        )
        .await
        .expect("the stream must end in bounded time once the engine crashes")
        .unwrap();
        let text = String::from_utf8_lossy(&body);
        assert!(text.contains("[DONE]"), "the stream must end: {text}");
        assert!(
            text.contains("backend_exited"),
            "the stream says the engine died: {text}"
        );

        // The load's own row is stage load; the gate is about the run.
        let outcomes = state.models.list_plan_outcomes(10).unwrap();
        let rows: Vec<_> = outcomes
            .into_iter()
            .filter(|row| row.stage == "generate")
            .collect();
        assert_eq!(rows.len(), 1, "one inference row: {rows:?}");
        assert_eq!(rows[0].status, "failed");
        assert_eq!(rows[0].outcome, "failed");
        assert_eq!(rows[0].error_kind.as_deref(), Some("backend_exited"));
        assert_eq!(rows[0].cancel_reason, None);
        assert_eq!(rows[0].stage, "generate");

        std::fs::remove_dir_all(&tree).ok();
        cleanup(state, &db_path);
    }

    #[tokio::test]
    async fn archiving_during_an_in_flight_run_does_not_cancel_it() {
        let (state, db_path, record) = test_state();
        let backend: Arc<dyn InferenceBackend> =
            Arc::new(ScriptedBackend::new(ScriptMode::SlowFirstToken));
        *state.loaded.write().await = Some(loaded(backend, record.clone()));

        // Start a generation and let it register before archiving.
        let chat_state = state.clone();
        let chat = tokio::spawn(async move {
            crate::app(chat_state)
                .oneshot(chat_request(true))
                .await
                .unwrap()
        });
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        while state.active_generation_count() == 0 {
            assert!(
                std::time::Instant::now() < deadline,
                "the run never registered"
            );
            tokio::time::sleep(std::time::Duration::from_millis(20)).await;
        }

        // Archive mid-stream. Retirement, not termination: the run keeps
        // going, and the archive handler must not touch the backend.
        let archive = crate::app(state.clone())
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri(format!("/v1/newton/models/{}/archive", record.id))
                    .header("content-type", "application/json")
                    .body(Body::from(
                        json!({"reason": {"kind": "temporarily_unavailable"}}).to_string(),
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(archive.status(), StatusCode::OK);

        let response = chat.await.unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let body = to_bytes(response.into_body(), 1024 * 1024).await.unwrap();
        let text = String::from_utf8_lossy(&body);
        assert!(text.contains("It is "), "the run must complete: {text}");
        assert!(
            text.contains("\"finish_reason\":\"stop\""),
            "the completed run stops, not cancels: {text}"
        );
        assert!(text.contains("[DONE]"), "the stream must end: {text}");
        assert_eq!(
            inference_row(&state).status,
            "ok",
            "the run's row records a completed run"
        );

        // The loaded archived model keeps its id visible until it unloads.
        let body = models_body(&state).await;
        let row = body["data"]
            .as_array()
            .unwrap()
            .iter()
            .find(|entry| entry["id"] == record.name)
            .expect("the loaded archived model stays visible");
        assert_eq!(row["archived"], true);

        // A new request is refused at admission, with the admission row.
        let second = crate::app(state.clone())
            .oneshot(chat_request(false))
            .await
            .unwrap();
        assert_eq!(second.status(), StatusCode::CONFLICT);
        let body = to_bytes(second.into_body(), 64 * 1024).await.unwrap();
        let value: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(value["error"]["code"], "model_archived");
        let admission = state
            .models
            .list_plan_outcomes(10)
            .unwrap()
            .into_iter()
            .find(|row| row.stage == "admission" && row.status == "rejected")
            .expect("the refusal owns an admission row");
        assert_eq!(admission.error_kind.as_deref(), Some("model_archived"));
        assert_eq!(admission.model_id, Some(record.id));
        cleanup(state, &db_path);
    }

    #[tokio::test]
    async fn batch_fits_here_uses_one_snapshot_for_all_models() {
        let (state, db_path, _record) = test_state();
        let _second = state
            .models
            .import_gguf(&model_with_context(db_path.parent().unwrap(), "Bq", 8_192))
            .unwrap();

        // A probe that counts itself: the batch must call it exactly once.
        let counter = Arc::new(AtomicU32::new(0));
        let probe_counter = counter.clone();
        let owned = HardwareInfo::default();
        let mut state = Arc::into_inner(state).expect("the test owns the state");
        state.hardware_probe = Arc::new(move || {
            probe_counter.fetch_add(1, Ordering::SeqCst);
            let owned = owned.clone();
            Box::pin(async move { Ok(owned) })
        });
        let state = Arc::new(state);

        let response = crate::app(state.clone())
            .oneshot(
                Request::builder()
                    .method("GET")
                    .uri("/v1/newton/models/fits-here")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let body = to_bytes(response.into_body(), 1024 * 1024).await.unwrap();
        let body: Value = serde_json::from_slice(&body).unwrap();
        assert!(body["measured_at"].is_u64(), "one shared reading: {body}");
        assert!(body["free_bytes"].is_u64());
        let rows = body["models"].as_array().unwrap();
        assert!(rows.len() >= 2, "every model gets a row: {body}");
        for row in rows {
            assert!(row["verdict"].is_object(), "each row carries its verdict: {row}");
            assert!(
                row.get("measured_at").is_none() && row.get("free_bytes").is_none(),
                "the reading is shared at the top level, never per row: {row}"
            );
        }
        assert_eq!(
            counter.load(Ordering::SeqCst),
            1,
            "one probe served every row"
        );

        // A second call probes again: the reading is fresh per call, never
        // cached across calls.
        crate::app(state.clone())
            .oneshot(
                Request::builder()
                    .method("GET")
                    .uri("/v1/newton/models/fits-here")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(counter.load(Ordering::SeqCst), 2);
        cleanup(state, &db_path);
    }

    #[tokio::test]
    async fn a_stream_without_finished_or_cancel_is_incomplete() {
        let (state, db_path, record) = test_state();
        let backend: Arc<dyn InferenceBackend> =
            Arc::new(ScriptedBackend::new(ScriptMode::CloseImmediately));
        *state.loaded.write().await = Some(loaded(backend, record));

        let response = crate::app(state.clone())
            .oneshot(chat_request(true))
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let body = to_bytes(response.into_body(), 1024 * 1024).await.unwrap();
        let text = String::from_utf8_lossy(&body);
        assert!(text.contains("[DONE]"), "the stream must end: {text}");
        assert!(!text.contains("\"finish_reason\":\"stop\""));

        let row = inference_row(&state);
        assert_eq!(row.status, "failed");
        assert_eq!(row.outcome, "failed");
        assert_eq!(row.error_kind.as_deref(), Some("incomplete_stream"));
        assert_eq!(row.stage, "generate");
        cleanup(state, &db_path);
    }

    #[tokio::test]
    async fn a_non_stream_without_finished_or_cancel_is_incomplete() {
        let (state, db_path, record) = test_state();
        let backend: Arc<dyn InferenceBackend> =
            Arc::new(ScriptedBackend::new(ScriptMode::CloseImmediately));
        *state.loaded.write().await = Some(loaded(backend, record));

        let response = crate::app(state.clone())
            .oneshot(chat_request(false))
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let body = to_bytes(response.into_body(), 1024 * 1024).await.unwrap();
        let response: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(response["choices"][0]["finish_reason"], "error");

        let row = inference_row(&state);
        assert_eq!(row.status, "failed");
        assert_eq!(row.outcome, "failed");
        assert_eq!(row.error_kind.as_deref(), Some("incomplete_stream"));
        assert_eq!(row.stage, "generate");
        cleanup(state, &db_path);
    }

    #[tokio::test]
    async fn a_finished_run_keeps_completed_after_late_cancels() {
        let (state, db_path, record) = test_state();
        let backend: Arc<dyn InferenceBackend> = Arc::new(MockBackend::new());
        let loaded = loaded(backend, record);
        *state.loaded.write().await = Some(loaded.clone());
        let guard = RunGuard::start(&state, &loaded, None, CancellationToken::new()).unwrap();
        guard.finish(TerminalSignal::Finished(FinishReason::Stop), Some(2), 3);
        drop(guard);

        let cancel = crate::app(state.clone())
            .oneshot(cancel_request())
            .await
            .unwrap();
        assert_eq!(cancel.status(), StatusCode::CONFLICT);
        let off = state.engine_off().await.unwrap();
        assert_eq!(off["state"], "off");

        let row = inference_row(&state);
        assert_eq!(row.status, "ok");
        assert_eq!(row.outcome, "ok");
        assert_eq!(row.error_kind, None);
        cleanup(state, &db_path);
    }

    #[tokio::test]
    async fn a_late_cancel_does_not_rewrite_a_finished_run() {
        let (state, db_path, record) = test_state();
        let backend = Arc::new(ScriptedBackend::new(ScriptMode::FinishThenCloseOnCancel));
        let generating = backend.generating.clone();
        let finished = backend.finished.clone();
        let backend: Arc<dyn InferenceBackend> = backend;
        *state.loaded.write().await = Some(loaded(backend, record));

        let chat_state = state.clone();
        let chat = tokio::spawn(async move {
            crate::app(chat_state)
                .oneshot(chat_request(false))
                .await
                .unwrap()
        });
        wait_until(
            || generating.load(Ordering::SeqCst),
            "the run must start",
        )
        .await;
        wait_until(
            || finished.load(Ordering::SeqCst),
            "the run must see Finished before the cancel",
        )
        .await;

        let cancel = crate::app(state.clone())
            .oneshot(cancel_request())
            .await
            .unwrap();
        assert_eq!(cancel.status(), StatusCode::ACCEPTED);
        let response = chat.await.unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let body = to_bytes(response.into_body(), 1024 * 1024).await.unwrap();
        let response: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(response["choices"][0]["finish_reason"], "stop");

        let row = inference_row(&state);
        assert_eq!(row.status, "ok");
        assert_eq!(row.outcome, "ok");
        assert_eq!(row.finish_reason.as_deref(), Some("stop"));
        assert_eq!(row.error_kind, None);

        let off = state.engine_off().await.unwrap();
        assert_eq!(off["state"], "off");
        let row = inference_row(&state);
        assert_eq!(row.status, "ok");
        assert_eq!(row.outcome, "ok");
        assert_eq!(row.error_kind, None);
        cleanup(state, &db_path);
    }

    #[tokio::test]
    async fn off_reason_wins_over_a_user_cancel_before_any_write() {
        let (state, db_path, record) = test_state();
        let backend: Arc<dyn InferenceBackend> = Arc::new(MockBackend::new());
        let loaded = loaded(backend, record);
        *state.loaded.write().await = Some(loaded.clone());
        let guard = RunGuard::start(&state, &loaded, None, CancellationToken::new()).unwrap();

        // User cancel first, then off. Both arrive before the terminal write.
        state.cancel_active_generations(Some(CancelOrigin::User));
        state.cancel_active_generations(Some(CancelOrigin::EngineOff));
        guard.finish(TerminalSignal::Ended, None, 0);
        drop(guard);

        let row = inference_row(&state);
        assert_eq!(row.status, "failed");
        assert_eq!(row.outcome, "failed");
        assert_eq!(
            row.error_kind.as_deref(),
            Some("interrupted_by_engine_off")
        );
        cleanup(state, &db_path);
    }

    #[tokio::test]
    async fn off_wins_when_it_cancels_before_a_user_cancel() {
        let (state, db_path, record) = test_state();
        let backend = Arc::new(ScriptedBackend::new(ScriptMode::CloseOnCancel));
        let generating = backend.generating.clone();
        let backend: Arc<dyn InferenceBackend> = backend;
        *state.loaded.write().await = Some(loaded(backend, record));

        let chat_state = state.clone();
        let chat = tokio::spawn(async move {
            crate::app(chat_state)
                .oneshot(chat_request(false))
                .await
                .unwrap()
        });
        wait_until(
            || generating.load(Ordering::SeqCst),
            "the run must start before off",
        )
        .await;

        let off_state = state.clone();
        let off = tokio::spawn(async move { off_state.engine_off().await });
        let deadline = tokio::time::Instant::now() + std::time::Duration::from_secs(2);
        while state.engine_state().await != EngineState::Stopping {
            assert!(
                tokio::time::Instant::now() < deadline,
                "off must enter stopping"
            );
            tokio::time::sleep(std::time::Duration::from_millis(5)).await;
        }

        let cancel = crate::app(state.clone())
            .oneshot(cancel_request())
            .await
            .unwrap();
        assert!(
            cancel.status() == StatusCode::ACCEPTED || cancel.status() == StatusCode::CONFLICT,
            "the user cancel must be accepted or lose the race: {}",
            cancel.status()
        );

        let report = off.await.unwrap().unwrap();
        assert_eq!(report["state"], "off");
        let response = chat.await.unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let body = to_bytes(response.into_body(), 1024 * 1024).await.unwrap();
        let response: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(response["choices"][0]["finish_reason"], "error");

        let row = inference_row(&state);
        assert_eq!(row.status, "failed");
        assert_eq!(row.outcome, "failed");
        assert_eq!(
            row.error_kind.as_deref(),
            Some("interrupted_by_engine_off")
        );
        cleanup(state, &db_path);
    }

    #[tokio::test]
    async fn a_user_cancel_that_finishes_first_is_not_rewritten_by_off() {
        let (state, db_path, record) = test_state();
        let backend = Arc::new(ScriptedBackend::new(ScriptMode::CloseOnCancel));
        let generating = backend.generating.clone();
        let backend: Arc<dyn InferenceBackend> = backend;
        *state.loaded.write().await = Some(loaded(backend, record));

        let chat_state = state.clone();
        let chat = tokio::spawn(async move {
            crate::app(chat_state)
                .oneshot(chat_request(false))
                .await
                .unwrap()
        });
        wait_until(
            || generating.load(Ordering::SeqCst),
            "the run must start before the cancel",
        )
        .await;

        let cancel = crate::app(state.clone())
            .oneshot(cancel_request())
            .await
            .unwrap();
        assert_eq!(cancel.status(), StatusCode::ACCEPTED);
        wait_until(
            || {
                state
                    .models
                    .list_plan_outcomes(10)
                    .unwrap()
                    .iter()
                    .any(|row| row.status == "cancelled")
            },
            "the cancelled row must be written before off",
        )
        .await;

        let report = state.engine_off().await.unwrap();
        assert_eq!(report["state"], "off");
        let response = chat.await.unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let body = to_bytes(response.into_body(), 1024 * 1024).await.unwrap();
        let response: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(response["choices"][0]["finish_reason"], "cancel");

        let row = inference_row(&state);
        assert_eq!(row.status, "cancelled");
        assert_eq!(row.outcome, "cancelled");
        assert_eq!(row.error_kind, None);
        assert_eq!(row.cancel_reason.as_deref(), Some("user"));
        assert_eq!(row.stage, "generate");
        cleanup(state, &db_path);
    }

    #[tokio::test]
    async fn a_backend_cancel_error_after_off_keeps_the_off_cause() {
        let (state, db_path, record) = test_state();
        let backend = Arc::new(ScriptedBackend::new(ScriptMode::CancelErrorOnCancel));
        let generating = backend.generating.clone();
        let backend: Arc<dyn InferenceBackend> = backend;
        *state.loaded.write().await = Some(loaded(backend, record));

        let chat_state = state.clone();
        let chat = tokio::spawn(async move {
            crate::app(chat_state)
                .oneshot(chat_request(false))
                .await
                .unwrap()
        });
        wait_until(
            || generating.load(Ordering::SeqCst),
            "the run must start before off",
        )
        .await;

        let report = state.engine_off().await.unwrap();
        assert_eq!(report["state"], "off");
        let _response = chat.await.unwrap();

        let row = inference_row(&state);
        assert_eq!(row.status, "failed");
        assert_eq!(row.outcome, "failed");
        assert_eq!(
            row.error_kind.as_deref(),
            Some("interrupted_by_engine_off")
        );
        cleanup(state, &db_path);
    }

    #[tokio::test]
    async fn a_backend_cancelled_on_user_cancel_writes_the_clean_cancel() {
        let (state, db_path, record) = test_state();
        let backend = Arc::new(ScriptedBackend::new(ScriptMode::CancelErrorOnCancel));
        let generating = backend.generating.clone();
        let backend: Arc<dyn InferenceBackend> = backend;
        *state.loaded.write().await = Some(loaded(backend, record));

        let chat_state = state.clone();
        let chat = tokio::spawn(async move {
            crate::app(chat_state)
                .oneshot(chat_request(false))
                .await
                .unwrap()
        });
        wait_until(
            || generating.load(Ordering::SeqCst),
            "the run must start before the cancel",
        )
        .await;

        let cancel = crate::app(state.clone())
            .oneshot(cancel_request())
            .await
            .unwrap();
        assert_eq!(cancel.status(), StatusCode::ACCEPTED);
        let _response = chat.await.unwrap();

        let row = inference_row(&state);
        assert_eq!(row.status, "cancelled");
        assert_eq!(row.outcome, "cancelled");
        assert_eq!(row.error_kind, None);
        assert_eq!(row.cancel_reason.as_deref(), Some("user"));
        cleanup(state, &db_path);
    }

    #[tokio::test]
    async fn a_client_disconnect_records_cancelled() {
        let (state, db_path, record) = test_state();
        let backend: Arc<dyn InferenceBackend> = Arc::new(MockBackend::new());
        *state.loaded.write().await = Some(loaded(backend, record));

        let response = crate::app(state.clone())
            .oneshot(chat_request(true))
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        wait_until(
            || !state.models.list_plan_outcomes(10).unwrap().is_empty(),
            "the run must register before the disconnect",
        )
        .await;
        drop(response);

        wait_until(
            || {
                state
                    .models
                    .list_plan_outcomes(10)
                    .unwrap()
                    .iter()
                    .any(|row| row.status == "cancelled")
            },
            "the disconnect must write a cancelled row",
        )
        .await;

        let row = inference_row(&state);
        assert_eq!(row.status, "cancelled");
        assert_eq!(row.outcome, "cancelled");
        assert_eq!(row.error_kind, None);
        assert_eq!(row.cancel_reason.as_deref(), Some("client_disconnect"));
        assert_eq!(row.stage, "generate");
        cleanup(state, &db_path);
    }

    #[tokio::test]
    async fn chat_rejected_while_off_records_an_admission_outcome() {
        let (state, db_path, record) = test_state();
        let backend: Arc<dyn newton_core::InferenceBackend> = Arc::new(MockBackend::new());
        *state.loaded.write().await = Some(loaded(backend, record));
        state.engine_off().await.unwrap();

        let request = json!({
            "messages": [{ "role": "user", "content": "hello" }],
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
        assert_eq!(response.status(), StatusCode::CONFLICT);
        let body = to_bytes(response.into_body(), 1024 * 1024).await.unwrap();
        let error: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(error["error"]["code"], "engine_off");
        let outcome_id = error["error"]["outcome_id"]
            .as_i64()
            .expect("the client must receive the rejected outcome id");

        let outcomes = state.models.list_plan_outcomes(10).unwrap();
        let row = outcomes
            .iter()
            .find(|row| row.id == outcome_id)
            .expect("a rejected chat must not vanish from telemetry");
        assert_eq!(row.status, "rejected");
        assert_eq!(row.stage, "admission");
        assert_eq!(row.outcome, "rejected");
        assert_eq!(row.error_kind.as_deref(), Some("engine_off"));
        assert_eq!(row.cancel_reason, None);
        assert_eq!(row.finish_reason, None);
        assert!(row.artifact_id.is_none());
        assert!(row.expected_sha256.is_none());
        assert!(state.scheduler.reservations().is_empty());

        drop(state);
        let _ = std::fs::remove_file(&db_path);
        let _ = std::fs::remove_file(format!("{}-wal", db_path.display()));
        let _ = std::fs::remove_file(format!("{}-shm", db_path.display()));
    }

    #[tokio::test]
    async fn engine_off_does_not_overwrite_a_completed_run() {
        let (state, db_path, record) = test_state();
        let backend: Arc<dyn newton_core::InferenceBackend> = Arc::new(MockBackend::new());
        let loaded = loaded(backend, record);
        *state.loaded.write().await = Some(loaded.clone());
        let guard = RunGuard::start(&state, &loaded, None, CancellationToken::new()).unwrap();
        guard.finish(TerminalSignal::Finished(FinishReason::Stop), Some(3), 2);
        drop(guard);

        let report = state.engine_off().await.unwrap();
        assert_eq!(report["state"], "off");

        let outcomes = state.models.list_plan_outcomes(10).unwrap();
        assert_eq!(outcomes.len(), 1);
        assert_eq!(outcomes[0].status, "ok");
        assert_eq!(outcomes[0].error_kind, None);

        drop(state);
        let _ = std::fs::remove_file(&db_path);
        let _ = std::fs::remove_file(format!("{}-wal", db_path.display()));
        let _ = std::fs::remove_file(format!("{}-shm", db_path.display()));
    }

    #[tokio::test]
    async fn completed_guard_ignores_a_late_drop() {
        let (state, db_path, record) = test_state();
        let backend: Arc<dyn newton_core::InferenceBackend> = Arc::new(MockBackend::new());
        let loaded = loaded(backend, record);
        let cancel = CancellationToken::new();
        let probe = cancel.clone();
        let guard = RunGuard::start(&state, &loaded, None, cancel).unwrap();
        guard.finish(TerminalSignal::Finished(FinishReason::Stop), Some(3), 2);
        drop(guard);

        assert!(
            !probe.is_cancelled(),
            "a completed guard must not cancel after the fact"
        );
        let outcomes = state.models.list_plan_outcomes(10).unwrap();
        assert_eq!(outcomes.len(), 1);
        assert_eq!(outcomes[0].status, "ok");
        assert_eq!(outcomes[0].error_kind, None);

        drop(state);
        let _ = std::fs::remove_file(&db_path);
        let _ = std::fs::remove_file(format!("{}-wal", db_path.display()));
        let _ = std::fs::remove_file(format!("{}-shm", db_path.display()));
    }

    #[test]
    fn estimated_vram_is_not_stored_as_a_process_peak() {
        let delta = RuntimeResourceDelta {
            model_id: newton_core::ModelId::new("model_1"),
            artifact_id: newton_core::ArtifactId::from_sha256("abc"),
            backend: "llama.cpp".to_string(),
            hardware_id: "cpu".to_string(),
            workload: "chat".to_string(),
            planned_vram_bytes: 0,
            actual_peak_vram_bytes: Metric::estimated(7078 * 1024 * 1024, 1),
            planned_ram_bytes: 0,
            actual_peak_ram_bytes: Metric::estimated(0, 1),
            kv_host_bytes: None,
        };
        assert_eq!(
            peaks_from_delta(Some(&delta)),
            (None, None, PeakMeasurementSource::None),
            "a total-GPU estimate must not become a per-model peak"
        );

        let measured = RuntimeResourceDelta {
            actual_peak_vram_bytes: Metric::measured(100, 1),
            ..delta
        };
        assert_eq!(
            peaks_from_delta(Some(&measured)),
            (Some(100), None, PeakMeasurementSource::ProcessScoped)
        );
    }
}

