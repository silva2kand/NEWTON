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
    resolve_binding, BackendError, BackendFailure, Capability, ChatMessage, FinishReason,
    GenerationEvent, GenerationRequest, MetricSource, ModelProfile, Role, RuntimeResourceDelta,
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
    let duplicates = duplicate_names(&models);
    let loaded_id = state
        .loaded
        .read()
        .await
        .as_ref()
        .map(|loaded| loaded.record.id);

    let data: Vec<Value> = models
        .iter()
        .map(|model| {
            json!({
                "id": public_model_id(model, &duplicates),
                "object": "model",
                "created": model.imported_at,
                "owned_by": "newton",
                "loaded": loaded_id == Some(model.id),
            })
        })
        .collect();

    Ok(Json(json!({
        "object": "list",
        "data": data,
    })))
}

/// How many models carry each name. Two artifacts of the same model share a
/// name, and an OpenAI model list needs a unique id for each one.
fn duplicate_names(models: &[ModelRecord]) -> HashMap<String, usize> {
    let mut counts = HashMap::new();
    for model in models {
        *counts.entry(model.name.clone()).or_insert(0) += 1;
    }
    counts
}

/// The id a client sees and sends back. A duplicate name gets its registry
/// id, so both Qwen4 artifacts appear in a model picker.
fn public_model_id(model: &ModelRecord, duplicates: &HashMap<String, usize>) -> String {
    if duplicates.get(&model.name).copied().unwrap_or(0) > 1 {
        format!("{} (#{})", model.name, model.id)
    } else {
        model.name.clone()
    }
}

/// A cheap, conservative token estimate. Newton has no tokenizer for the
/// model, so count characters. English is about 4 characters per token; use 3
/// so a large prompt grows the context instead of failing.
fn estimated_prompt_tokens(messages: &[ChatMessage]) -> u32 {
    let characters: usize = messages
        .iter()
        .map(|message| message.content.chars().count())
        .sum();
    let estimate = characters / 3 + messages.len() * 8;
    estimate.min(u32::MAX as usize) as u32
}

/// Pick a placement profile that covers the prompt. The balanced profile stops
/// at 8192 tokens; performance goes to 32768 and may move a few layers to RAM.
fn profile_for_prompt(record: &ModelRecord, needed: u32) -> Result<Profile, ApiError> {
    let balanced = newton_models::target_context(record, Profile::Balanced);
    let performance = newton_models::target_context(record, Profile::Performance);
    if needed > performance {
        return Err(ApiError::bad_request(format!(
            "the prompt is about {needed} tokens, but the largest context Newton plans for this model is {performance} tokens; shorten the prompt"
        )));
    }
    Ok(if needed > balanced {
        Profile::Performance
    } else {
        Profile::Balanced
    })
}

/// Grow the context when the loaded plan is too small for the prompt. A model
/// loaded with the balanced profile stops at 8192 tokens, and a client can
/// send more. When the request named a model, grow only that model.
async fn ensure_context_for_prompt(
    state: &Arc<AppState>,
    messages: &[ChatMessage],
    target: Option<i64>,
) -> Result<(), ApiError> {
    let Some(loaded) = ({ state.loaded.read().await.clone() }) else {
        return Ok(());
    };
    if target.is_some_and(|id| id != loaded.record.id) {
        // The named model is not loaded. The gate check retries the load; do
        // not grow a model that this request did not name.
        return Ok(());
    }
    let needed = estimated_prompt_tokens(messages);
    if needed <= loaded.plan.context_tokens {
        return Ok(());
    }
    let profile = profile_for_prompt(&loaded.record, needed)?;
    if state.active_generation_count() > 0 {
        return Err(ApiError::conflict(
            "a generation is active; wait for it or call POST /v1/newton/cancel before a larger context is loaded",
        ));
    }
    tracing::info!(
        needed,
        from = loaded.plan.context_tokens,
        profile = profile.as_str(),
        "reloading the model with a larger context"
    );
    state
        .load_model(loaded.record.clone(), profile, None, false)
        .await?;
    Ok(())
}

/// Load the model a chat request names, when it is registered and is not the
/// loaded one. Unknown names keep the old behaviour: the loaded model answers.
/// Returns the id of the named model when Newton knows it.
async fn load_requested_model(
    state: &Arc<AppState>,
    requested: Option<&str>,
    needed: u32,
) -> Result<Option<i64>, ApiError> {
    let Some(requested) = requested.map(str::trim).filter(|name| !name.is_empty()) else {
        return Ok(None);
    };
    let models = state.models.list()?;
    let duplicates = duplicate_names(&models);
    let loaded = { state.loaded.read().await.clone() };
    if let Some(loaded) = &loaded {
        if loaded.record.name == requested
            || public_model_id(&loaded.record, &duplicates) == requested
        {
            return Ok(Some(loaded.record.id));
        }
    }
    let target = match models
        .iter()
        .find(|model| public_model_id(model, &duplicates) == requested)
    {
        Some(model) => model.clone(),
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
        return Err(ApiError::conflict(
            "a generation is active; wait for it or call POST /v1/newton/cancel before switching models",
        ));
    }
    let profile = profile_for_prompt(&target, needed)?;
    tracing::info!(
        model_id = target.id,
        model = %target.name,
        profile = profile.as_str(),
        "loading the model named by the chat request"
    );
    let target_id = target.id;
    state.load_model(target, profile, None, false).await?;
    Ok(Some(target_id))
}

/// True when the model under the engine gate is the one the request named and
/// its plan can hold the prompt.
fn load_still_matches(
    target: Option<i64>,
    loaded_id: i64,
    context_tokens: u32,
    needed: u32,
) -> bool {
    target.map_or(true, |id| id == loaded_id) && context_tokens >= needed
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
            return commit.row;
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

        let delta = self.loaded.backend.take_resource_delta();
        if let Some(delta) = &delta {
            self.state.keep_resource_delta(delta);
        }
        let (peak_vram, peak_ram, peak_source) = peaks_from_delta(delta.as_ref());

        let finish = PlanOutcomeFinish {
            status: commit.row.status,
            stage: commit.row.stage,
            outcome: commit.row.outcome.to_string(),
            error_kind: commit.row.error_kind,
            cancel_reason: commit.row.cancel_reason.map(str::to_string),
            finish_reason: Some(commit.row.finish_reason.to_string()),
            ttft_ms,
            tok_per_s,
            peak_vram,
            peak_ram,
            peak_measurement_source: peak_source,
            prompt_tokens,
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
        }

        // A run row is written only when the prompt count is known. An unknown
        // count must not become a training zero.
        if commit.row.status == OutcomeStatus::Ok {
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
        if self.finished.load(Ordering::SeqCst) {
            return;
        }
        self.cancel.cancel();
        self.resolver.note_cancel(CancelOrigin::ClientDisconnect);
        let completion_tokens = self.streamed_tokens.load(Ordering::SeqCst);
        self.finish(TerminalSignal::Disconnect, None, completion_tokens);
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
const DEFAULT_CHAT_MAX_TOKENS: u32 = 8_192;

fn resolve_max_tokens(requested: Option<u32>, profile_default: Option<u32>) -> u32 {
    requested
        .or(profile_default)
        .unwrap_or(DEFAULT_CHAT_MAX_TOKENS)
        .clamp(1, 32_768)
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
    } = body;

    if messages.is_empty() {
        return Err(ApiError::bad_request("messages must not be empty"));
    }

    // A client changes the model by naming another registered model. Load it
    // before the engine gate, because a load takes the engine write lock.
    let needed = estimated_prompt_tokens(&messages);
    let mut attempt = 0u8;
    let (engine, loaded) = loop {
        let target = load_requested_model(&state, model.as_deref(), needed).await?;
        // A model loaded with a small context must grow before it can read a
        // long prompt. This also covers a profile the user chose by hand.
        ensure_context_for_prompt(&state, &messages, target).await?;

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
        if load_still_matches(target, loaded.record.id, loaded.plan.context_tokens, needed) {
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
    let profile = resolve_profile(&state, profile_id, virtual_model_id, capability)?;

    if let Some(profile) = &profile {
        if profile.model_id != loaded.record.id {
            return Err(ApiError::conflict(format!(
                "profile '{}' targets model {} but model {} is loaded",
                profile.id, profile.model_id, loaded.record.id
            )));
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
                },
            );
        }
    }

    let generation_defaults = profile.as_ref().map(|profile| &profile.generation);
    let max_tokens = resolve_max_tokens(
        max_tokens,
        generation_defaults.and_then(|generation| generation.max_tokens),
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
    };

    let run_profile_id = profile.as_ref().map(|profile| profile.id.clone());
    let cancel = CancellationToken::new();
    let run = RunGuard::start(&state, &loaded, run_profile_id, cancel.clone())?;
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
            return Err(ApiError::from(error));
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
                    Some(GenerationEvent::Finished {
                        finish_reason,
                        prompt_tokens,
                        completion_tokens,
                        ..
                    }) => {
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
                                "finish_reason": terminal.finish_reason,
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
                        let chunk = json!({
                            "error": {
                                "message": error.message,
                                "type": error.code,
                                "error_kind": terminal.error_kind.map(PlanErrorKind::as_str),
                            }
                        });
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
            .keep_alive(KeepAlive::default())
            .into_response());
    }

    let mut stream = stream;
    let mut content = String::new();
    let mut finish_reason = FinishReason::Stop;
    let mut prompt_tokens: Option<u32> = None;
    let mut completion_tokens = 0u32;
    let mut backend_error: Option<BackendError> = None;
    let mut saw_finished = false;

    while let Some(event) = stream.recv().await {
        match event {
            GenerationEvent::Token { text, .. } => {
                run.mark_first_token();
                run.note_token();
                content.push_str(&text);
            }
            GenerationEvent::Finished {
                finish_reason: reason,
                prompt_tokens: prompt,
                completion_tokens: completion,
                ..
            } => {
                saw_finished = reason != FinishReason::Cancelled;
                finish_reason = reason;
                prompt_tokens = prompt;
                completion_tokens = completion;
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
        return Err(ApiError::from(error.clone()));
    }
    let signal = if saw_finished {
        TerminalSignal::Finished(finish_reason)
    } else {
        TerminalSignal::Ended
    };
    let terminal = run.finish(signal, prompt_tokens, completion_tokens);

    let mut response = json!({
        "id": id,
        "object": "chat.completion",
        "created": created,
        "model": model_name,
        "choices": [{
            "index": 0,
            "message": {
                "role": "assistant",
                "content": content,
            },
            "finish_reason": terminal.finish_reason,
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

fn error_kind_for(error: &BackendError) -> Option<PlanErrorKind> {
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
        BackendCapabilities, BackendMetrics, GenerationRequest, GenerationStream, HardwareInfo,
        InferenceBackend, Metric, ModelHandle, ModelLoadConfig, PlacementPlan, ResourceClaim,
        Result,
    };
    use newton_moe::disabled_plan;
    use newton_models::{ModelRecord, ModelStore, PlanOutcomeRecord};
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
        backends.register(backend.clone());
        (
            Arc::new(AppState::new(HardwareInfo::default(), backends, store)),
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
    }

    /// A backend that scripts the end of a run without a real model.
    struct ScriptedBackend {
        inner: MockBackend,
        mode: ScriptMode,
        generating: Arc<AtomicBool>,
        finished: Arc<AtomicBool>,
        last_max_tokens: Arc<AtomicU32>,
    }

    impl ScriptedBackend {
        fn new(mode: ScriptMode) -> Self {
            Self {
                inner: MockBackend::new(),
                mode,
                generating: Arc::new(AtomicBool::new(false)),
                finished: Arc::new(AtomicBool::new(false)),
                last_max_tokens: Arc::new(AtomicU32::new(0)),
            }
        }
    }

    #[async_trait]
    impl InferenceBackend for ScriptedBackend {
        fn name(&self) -> &str {
            self.inner.name()
        }

        fn capabilities(&self) -> BackendCapabilities {
            self.inner.capabilities()
        }

        fn metrics(&self) -> BackendMetrics {
            self.inner.metrics()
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
            self.generating.store(true, Ordering::SeqCst);
            let (sender, receiver) = tokio::sync::mpsc::channel::<GenerationEvent>(8);
            let request_id = format!("scripted-{}", handle.id);
            let task_id = request_id.clone();
            let cancel_for_task = cancel.clone();
            let mode = self.mode;
            let finished = self.finished.clone();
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
                    ScriptMode::FinishThenCloseOnCancel => {
                        let _ = sender
                            .send(GenerationEvent::Finished {
                                request_id: task_id,
                                finish_reason: FinishReason::Stop,
                                prompt_tokens: Some(1),
                                completion_tokens: 1,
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

    fn cleanup(state: Arc<AppState>, db_path: &std::path::Path) {
        drop(state);
        let _ = std::fs::remove_file(db_path);
        let _ = std::fs::remove_file(format!("{}-wal", db_path.display()));
        let _ = std::fs::remove_file(format!("{}-shm", db_path.display()));
    }

    #[test]
    fn requested_or_profile_max_tokens_win_and_stay_in_range() {
        assert_eq!(resolve_max_tokens(Some(64), None), 64);
        assert_eq!(resolve_max_tokens(None, Some(2_048)), 2_048);
        assert_eq!(resolve_max_tokens(Some(0), None), 1);
        assert_eq!(resolve_max_tokens(Some(40_000), None), 32_768);
    }

    #[test]
    fn a_swapped_model_or_smaller_context_is_not_ready() {
        assert!(load_still_matches(Some(2), 2, 8192, 8000));
        assert!(load_still_matches(None, 3, 8192, 8000));
        assert!(!load_still_matches(Some(2), 3, 8192, 8000));
        assert!(!load_still_matches(Some(2), 2, 8192, 9000));
        assert!(!load_still_matches(None, 3, 8192, 9000));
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
    async fn chat_without_max_tokens_sends_the_reasoning_safe_default() {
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
        // Qwen4 used about 2,000 completion tokens on a long prompt. The old
        // 512 cap cut it off, so the chat must send a much larger default.
        assert_eq!(
            backend.last_max_tokens.load(Ordering::SeqCst),
            8_192,
            "the chat must send the default cap to the backend"
        );

        drop(response);
        drop(state);
        let _ = std::fs::remove_file(&db_path);
        let _ = std::fs::remove_file(format!("{}-wal", db_path.display()));
        let _ = std::fs::remove_file(format!("{}-shm", db_path.display()));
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
    async fn a_backend_cancel_error_without_off_is_cancel_error() {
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
        assert_eq!(row.status, "failed");
        assert_eq!(row.outcome, "failed");
        assert_eq!(row.error_kind.as_deref(), Some("cancel_error"));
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

