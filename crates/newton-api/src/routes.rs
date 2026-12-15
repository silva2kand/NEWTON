use futures_util::StreamExt;
use std::collections::hash_map::RandomState;
use std::hash::{BuildHasher, Hasher};
use std::io::Write;
use std::process::Stdio;
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Instant;

#[cfg(windows)]
use std::os::windows::process::CommandExt;

use axum::body::Bytes;
use axum::extract::{Path, Query, State};
use axum::http::{HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use newton_core::{
    resolve_binding, Capability, ExpertRoutingPolicy, HardwareInfo, KvOffload, ModelProfile,
    ModelVariant, PlacementPlan, PlacementRequest, RefusalPolicy, ResolvedBinding,
    SpeculativePlan, VirtualModel, PROTOCOL_VERSION,
};
use newton_model_catalog::StoreStatus;
use newton_models::{
    recommend, ArchiveReason, BenchmarkRecord, ModelRecord, MoePlanRecord, PlanOutcomeRecord, Profile,
    Recommendation, RestoreEventRecord, RunRecord, ReregisterOutcome, VariantRecord,
};
use serde::Deserialize;
use serde_json::{json, Value};

use crate::error::ApiError;
use crate::openai;
use crate::state::{AppState, FitHereContext};

pub fn router() -> Router<Arc<AppState>> {
    Router::new()
        .route("/", get(crate::desktop::index))
        .route("/app.js", get(crate::desktop::script))
        .route("/catalog-panel.js", get(crate::desktop::catalog_panel))
        .route("/engine-buttons.js", get(crate::desktop::engine_buttons))
        .route("/model-table.js", get(crate::desktop::model_table))
        .route("/styles.css", get(crate::desktop::styles))
        .route("/health", get(health))
        .route("/v1/models", get(openai::list_models))
        .route("/v1/models/:id", get(openai::retrieve_model))
        .route("/v1/newton/models/archived", get(openai::archived_models))
        .route("/v1/newton/models/id-bindings", get(list_id_bindings))
        .route("/v1/chat/completions", post(openai::chat_completions))
        .route("/v1/newton/cancel", post(cancel_generation))
        .route("/v1/newton/terminal/run", post(terminal_run))
        .route("/v1/newton/engine", get(engine_status))
        .route("/v1/newton/engine/on", post(engine_on))
        .route("/v1/newton/engine/off", post(engine_off))
        .route(
            "/v1/newton/perception/embed",
            post(perception_embed),
        )
        .route("/v1/newton/voice/status", get(voice_status))
        .route("/v1/newton/voice/speak", post(voice_speak))
        .route("/v1/newton/voice/listen", post(voice_listen))
        .route("/v1/newton/voice/stop", post(voice_stop))
        .route("/v1/newton/hardware", get(hardware))
        .route("/props", get(server_props))
        .route("/v1/newton/backends", get(list_backends))
        .route(
            "/v1/newton/models",
            get(list_models).post(import_model),
        )
        .route(
            "/v1/newton/models/downloads",
            get(list_downloads)
                .post(start_download)
                .delete(clear_downloads),
        )
        .route("/v1/newton/hub/search", get(hub_search))
        .route("/v1/newton/hub/files", get(hub_files))
        .route(
            "/v1/newton/models/:id/recommendation",
            get(model_recommendation),
        )
        .route("/v1/newton/models/fits-here", get(batch_fits_here))
        .route("/v1/newton/models/:id/fits-here", get(model_fits_here))
        .route(
            "/v1/newton/models/:id/archive",
            post(archive_model).delete(unarchive_model),
        )
        .route("/v1/newton/catalog", get(list_catalog))
        .route("/v1/newton/catalog/discover", post(discover_catalog))
        .route(
            "/v1/newton/catalog/:id/import",
            post(import_catalog),
        )
        .route(
            "/v1/newton/models/:id/reregister",
            post(reregister_model),
        )
        .route(
            "/v1/newton/models/:id/variants",
            post(register_variant),
        )
        .route("/v1/newton/variants/:id", get(get_variant))
        .route("/v1/newton/load", post(load_model))
        .route("/v1/newton/unload", post(unload_model))
        .route("/v1/newton/scheduler", get(scheduler_status))
        .route("/v1/newton/schedule/preview", post(schedule_preview))
        .route(
            "/v1/newton/profiles",
            get(list_profiles).post(upsert_profile),
        )
        .route(
            "/v1/newton/profiles/:id",
            get(get_profile).delete(delete_profile),
        )
        .route(
            "/v1/newton/virtual-models",
            get(list_virtual_models).post(upsert_virtual_model),
        )
        .route(
            "/v1/newton/virtual-models/:id",
            get(get_virtual_model).delete(delete_virtual_model),
        )
        .route("/v1/newton/resolve", post(resolve_capability))
        .route("/v1/newton/runs", get(list_runs))
        .route("/v1/newton/plan-outcomes", get(list_plan_outcomes))
        .route("/v1/newton/moe/plans", get(list_moe_plans))
        .route("/v1/newton/restore-events", get(list_restore_events))
        .route("/v1/newton/moe/routes", post(record_moe_route))
        .route("/v1/newton/resource-delta", get(resource_delta))
        .route("/v1/newton/benchmarks", get(list_benchmarks))
        .route(
            "/v1/newton/refusal-measurements",
            post(record_refusal_measurement),
        )
        .route(
            "/v1/newton/refusal-measurements/:artifact_id",
            get(list_refusal_measurements),
        )
}

#[derive(Debug, Deserialize)]
struct ImportModelRequest {
    path: String,
}

#[derive(Debug, Deserialize)]
struct LoadModelRequest {
    model_id: i64,
    /// Placement profile for the scheduler estimate.
    #[serde(default)]
    profile: Option<Profile>,
    /// Behaviour profile. Its `variant_id` selects exact artifact bytes.
    #[serde(default)]
    profile_id: Option<String>,
    #[serde(default)]
    strict_verify: bool,
    /// One speculative request. It is not persisted in a profile.
    #[serde(default)]
    speculative: Option<SpeculativePlan>,
    /// Placement switches for this load. Each is checked against the
    /// backend's declared capabilities at admission; a request the backend
    /// cannot honor is rejected, never downgraded.
    #[serde(default)]
    expert_routing: Option<ExpertRoutingPolicy>,
    #[serde(default)]
    kv_offload: Option<KvOffload>,
}

#[derive(Debug, Clone, serde::Serialize)]
struct DownloadState {
    id: String,
    url: String,
    file: String,
    bytes_done: u64,
    bytes_total: Option<u64>,
    status: String,
    error: Option<String>,
    model_id: Option<i64>,
}

static DOWNLOADS: OnceLock<Mutex<Vec<DownloadState>>> = OnceLock::new();

fn downloads() -> &'static Mutex<Vec<DownloadState>> {
    DOWNLOADS.get_or_init(|| Mutex::new(Vec::new()))
}

#[derive(Debug, Deserialize)]
struct DownloadRequest {
    url: String,
    #[serde(default)]
    filename: Option<String>,
}

/// A file name that cannot leave `data/models`.
fn safe_filename(url: &str, requested: Option<&str>) -> Option<String> {
    let from_url = url
        .split(['?', '#'])
        .next()
        .unwrap_or(url)
        .rsplit('/')
        .next()
        .unwrap_or("");
    let raw = requested.filter(|value| !value.trim().is_empty()).unwrap_or(from_url);
    let name: String = raw
        .chars()
        .filter(|character| {
            character.is_ascii_alphanumeric() || matches!(character, '.' | '_' | '-')
        })
        .collect();
    if name.len() < 5 || !name.to_ascii_lowercase().ends_with(".gguf") {
        return None;
    }
    Some(name)
}

async fn list_downloads() -> Json<Value> {
    let items = downloads()
        .lock()
        .map(|list| list.clone())
        .unwrap_or_default();
    Json(json!({ "downloads": items }))
}

async fn clear_downloads() -> Json<Value> {
    let removed = downloads()
        .lock()
        .map(|mut list| {
            let before = list.len();
            list.retain(|entry| entry.status == "running");
            before - list.len()
        })
        .unwrap_or(0);
    Json(json!({ "removed": removed }))
}

async fn start_download(
    State(state): State<Arc<AppState>>,
    Json(body): Json<DownloadRequest>,
) -> Result<Json<Value>, ApiError> {
    let url = body.url.trim().to_string();
    if !url.starts_with("https://") && !url.starts_with("http://") {
        return Err(ApiError::bad_request(
            "url must start with http:// or https://",
        ));
    }
    let filename = safe_filename(&url, body.filename.as_deref())
        .ok_or_else(|| ApiError::bad_request("the file name must end in .gguf"))?;
    let dir = std::path::PathBuf::from("data").join("models");
    std::fs::create_dir_all(&dir).map_err(|error| {
        ApiError::bad_request(format!("cannot create data/models: {error}"))
    })?;
    let path = dir.join(&filename);
    if path.exists() {
        return Err(ApiError::conflict(format!(
            "{filename} already exists in data/models"
        )));
    }
    let id = format!(
        "dl-{}",
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|value| value.as_millis())
            .unwrap_or(0)
    );
    downloads().lock().map_err(|_| ApiError::conflict("download list is busy"))?.push(
        DownloadState {
            id: id.clone(),
            url: url.clone(),
            file: path.display().to_string(),
            bytes_done: 0,
            bytes_total: None,
            status: "running".into(),
            error: None,
            model_id: None,
        },
    );
    tokio::spawn(run_download(state, id.clone(), url, path));
    Ok(Json(json!({ "id": id, "file": filename })))
}

async fn run_download(state: Arc<AppState>, id: String, url: String, path: std::path::PathBuf) {
    let result = download_file(&id, &url, &path).await;
    let Ok(mut list) = downloads().lock() else {
        return;
    };
    let Some(entry) = list.iter_mut().find(|entry| entry.id == id) else {
        return;
    };
    match result {
        Ok(()) => match state.models.import_gguf(&path) {
            Ok(record) => {
                entry.status = "done".into();
                entry.model_id = Some(record.id);
                if let Some(total) = entry.bytes_total {
                    entry.bytes_done = total;
                }
            }
            Err(error) => {
                entry.status = "failed".into();
                entry.error = Some(format!("downloaded, but the import failed: {error}"));
            }
        },
        Err(error) => {
            entry.status = "failed".into();
            entry.error = Some(error);
            let _ = std::fs::remove_file(&path);
        }
    }
}

async fn download_file(id: &str, url: &str, path: &std::path::Path) -> Result<(), String> {
    use tokio::io::AsyncWriteExt;

    let client = reqwest::Client::builder()
        .user_agent("newton/0.1")
        .redirect(reqwest::redirect::Policy::limited(5))
        .build()
        .map_err(|error| error.to_string())?;
    let response = client
        .get(url)
        .send()
        .await
        .map_err(|error| format!("request failed: {error}"))?;
    if !response.status().is_success() {
        return Err(format!("HTTP {}", response.status()));
    }
    let total = response.content_length();
    if let Ok(mut list) = downloads().lock() {
        if let Some(entry) = list.iter_mut().find(|entry| entry.id == id) {
            entry.bytes_total = total;
        }
    }
    let part = path.with_extension("gguf.part");
    let mut file = tokio::fs::File::create(&part)
        .await
        .map_err(|error| format!("cannot write {}: {error}", part.display()))?;
    let mut stream = Box::pin(response.bytes_stream());
    let mut done = 0u64;
    while let Some(chunk) = stream.next().await {
        let chunk = chunk.map_err(|error| format!("download failed: {error}"))?;
        file.write_all(&chunk)
            .await
            .map_err(|error| format!("write failed: {error}"))?;
        done += chunk.len() as u64;
        if let Ok(mut list) = downloads().lock() {
            if let Some(entry) = list.iter_mut().find(|entry| entry.id == id) {
                entry.bytes_done = done;
            }
        }
    }
    file.flush()
        .await
        .map_err(|error| format!("flush failed: {error}"))?;
    drop(file);
    tokio::fs::rename(&part, path)
        .await
        .map_err(|error| format!("cannot finish {}: {error}", path.display()))?;
    Ok(())
}

#[derive(Debug, Deserialize)]
struct TerminalRunRequest {
    command: String,
    #[serde(default)]
    cwd: Option<String>,
    #[serde(default)]
    timeout_ms: Option<u64>,
}

#[derive(Debug, Deserialize)]
struct MoeRouteRequest {
    model_id: i64,
    #[serde(default)]
    variant_id: Option<String>,
    /// Zero-based index among the MoE layers.
    layer: u32,
    experts: Vec<u32>,
}

#[derive(Debug, Deserialize)]
struct RegisterVariantRequest {
    path: String,
    variant: ModelVariant,
}

#[derive(Debug, Deserialize)]
struct ReregisterModelRequest {
    #[serde(default)]
    path: Option<String>,
    #[serde(default)]
    confirm: bool,
    #[serde(default)]
    migrate_profiles: bool,
}

#[derive(Debug, Deserialize)]
struct RecommendationQuery {
    #[serde(default)]
    profile: Option<Profile>,
}

#[derive(Debug, Deserialize)]
struct SchedulePreviewRequest {
    model_id: i64,
    #[serde(default)]
    profile: Option<Profile>,
}

#[derive(Debug, Deserialize)]
struct ResolveRequest {
    virtual_model_id: String,
    capability: Capability,
}

async fn resource_delta(State(state): State<Arc<AppState>>) -> Json<Value> {
    Json(state.resource_delta().await)
}

async fn cancel_generation(
    State(state): State<Arc<AppState>>,
) -> Result<(StatusCode, Json<Value>), ApiError> {
    let outcome_ids = state.cancel_active_generations(Some(crate::terminal::CancelOrigin::User));
    if outcome_ids.is_empty() {
        return Err(ApiError::new(
            StatusCode::CONFLICT,
            "no_active_generation",
            "no generation is active",
        ));
    }
    Ok((
        StatusCode::ACCEPTED,
        Json(json!({
            "status": "cancelling",
            "cancelled": outcome_ids.len(),
            "outcome_ids": outcome_ids,
        })),
    ))
}

/// One random token per engine process. It is handed to the app as an HttpOnly
/// cookie, so a page from another origin can neither read it nor send it.
static TERMINAL_TOKEN: OnceLock<String> = OnceLock::new();

pub(crate) fn terminal_token() -> &'static str {
    TERMINAL_TOKEN.get_or_init(|| {
        let mut token = String::with_capacity(64);
        for _ in 0..4 {
            let mut hasher = RandomState::new().build_hasher();
            hasher.write_u32(std::process::id());
            hasher.write_u128(
                std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .map(|value| value.as_nanos())
                    .unwrap_or(0),
            );
            token.push_str(&format!("{:016x}", hasher.finish()));
        }
        token
    })
}

fn terminal_locked(message: &str) -> ApiError {
    ApiError::new(StatusCode::FORBIDDEN, "terminal_locked", message)
}

fn cookie_value<'a>(header: &'a str, name: &str) -> Option<&'a str> {
    header.split(';').find_map(|pair| {
        let (key, value) = pair.trim().split_once('=')?;
        (key == name).then_some(value)
    })
}

/// The terminal is for the Newton page only.
///
/// Three checks, each of which a web page from another origin fails:
/// * the Host header must be a loopback name (stops DNS rebinding),
/// * an Origin, when present, must be exactly this engine's own origin,
/// * the HttpOnly, SameSite=Strict session cookie must match this process.
fn terminal_guard(headers: &HeaderMap) -> Result<(), ApiError> {
    let host = headers
        .get(axum::http::header::HOST)
        .and_then(|value| value.to_str().ok())
        .unwrap_or("");
    let host_name = host
        .rsplit_once(':')
        .map(|(name, _port)| name)
        .unwrap_or(host)
        .trim_matches(|character| character == '[' || character == ']');
    if !matches!(host_name, "127.0.0.1" | "localhost" | "::1") {
        return Err(terminal_locked("the terminal accepts only this computer"));
    }
    if let Some(origin) = headers
        .get(axum::http::header::ORIGIN)
        .and_then(|value| value.to_str().ok())
    {
        if origin != format!("http://{host}") {
            return Err(terminal_locked("the terminal accepts only the Newton page"));
        }
    }
    if let Some(site) = headers
        .get("sec-fetch-site")
        .and_then(|value| value.to_str().ok())
    {
        if site != "same-origin" && site != "none" {
            return Err(terminal_locked("a page from another site cannot run commands"));
        }
    }
    let cookies = headers
        .get(axum::http::header::COOKIE)
        .and_then(|value| value.to_str().ok())
        .unwrap_or("");
    match cookie_value(cookies, "newton_terminal") {
        Some(value) if value == terminal_token() => Ok(()),
        _ => Err(terminal_locked("reload Newton to start a terminal session")),
    }
}

/// Run one shell command on this computer for the app's Terminal tab.
///
/// Only the Newton page can call it: it needs the process cookie that `/`
/// sets, and its Origin and Host must both be this engine. Other local clients
/// (curl, SDKs) are rejected on purpose, because a browser page can reach
/// loopback too. The output is capped and the command is killed after the
/// timeout; nothing is streamed and no environment is changed for other runs.
async fn terminal_run(
    headers: HeaderMap,
    Json(body): Json<TerminalRunRequest>,
) -> Result<Json<Value>, ApiError> {
    const OUTPUT_CAP: usize = 64 * 1024;
    terminal_guard(&headers)?;
    let command = body.command.trim().to_string();
    if command.is_empty() {
        return Err(ApiError::bad_request("command is empty"));
    }
    let dir = match body
        .cwd
        .as_deref()
        .map(str::trim)
        .filter(|value| !value.is_empty())
    {
        Some(value) => std::path::PathBuf::from(value),
        None => std::env::current_dir().map_err(|error| {
            ApiError::bad_request(format!("cannot read the working directory: {error}"))
        })?,
    };
    if !dir.is_dir() {
        return Err(ApiError::bad_request(format!(
            "cwd is not a directory: {}",
            dir.display()
        )));
    }
    let wait_ms = body.timeout_ms.unwrap_or(30_000).clamp(1_000, 120_000);
    let started = Instant::now();

    #[cfg(windows)]
    let mut builder = {
        let mut builder = tokio::process::Command::new("cmd.exe");
        builder.args(["/d", "/s", "/c", &command]);
        builder
    };
    #[cfg(not(windows))]
    let mut builder = {
        let mut builder = tokio::process::Command::new("sh");
        builder.args(["-lc", &command]);
        builder
    };
    builder
        .current_dir(&dir)
        .stdin(Stdio::null())
        .kill_on_drop(true);

    match tokio::time::timeout(
        std::time::Duration::from_millis(wait_ms),
        builder.output(),
    )
    .await
    {
        Ok(Ok(output)) => {
            let mut text = String::from_utf8_lossy(&output.stdout).to_string();
            let stderr = String::from_utf8_lossy(&output.stderr).to_string();
            if !stderr.is_empty() {
                if !text.is_empty() && !text.ends_with('\n') {
                    text.push('\n');
                }
                text.push_str(&stderr);
            }
            let mut truncated = false;
            if text.len() > OUTPUT_CAP {
                let mut cut = OUTPUT_CAP;
                while cut > 0 && !text.is_char_boundary(cut) {
                    cut -= 1;
                }
                text.truncate(cut);
                truncated = true;
            }
            Ok(Json(json!({
                "ok": output.status.success(),
                "exit_code": output.status.code(),
                "output": text,
                "truncated": truncated,
                "timed_out": false,
                "cwd": dir.display().to_string(),
                "duration_ms": started.elapsed().as_millis() as u64,
            })))
        }
        Ok(Err(error)) => Err(ApiError::bad_request(format!(
            "cannot run the command: {error}"
        ))),
        Err(_) => Ok(Json(json!({
            "ok": false,
            "exit_code": null,
            "output": format!("Command stopped after {wait_ms} ms."),
            "truncated": false,
            "timed_out": true,
            "cwd": dir.display().to_string(),
            "duration_ms": started.elapsed().as_millis() as u64,
        }))),
    }
}

async fn engine_status(State(state): State<Arc<AppState>>) -> Json<Value> {
    Json(state.engine_status().await)
}

async fn engine_on(
    State(state): State<Arc<AppState>>,
) -> Result<Json<Value>, ApiError> {
    Ok(Json(state.engine_on().await?))
}

async fn engine_off(
    State(state): State<Arc<AppState>>,
) -> Result<Json<Value>, ApiError> {
    Ok(Json(state.engine_off().await?))
}

#[derive(Debug, Deserialize)]
struct PerceptionEmbedRequest {
    model: String,
    tensor: Vec<f32>,
    shape: Option<Vec<usize>>,
    channel_positions: Option<Vec<Vec<f32>>>,
}

async fn perception_embed(
    State(state): State<Arc<AppState>>,
    Json(request): Json<PerceptionEmbedRequest>,
) -> Result<Json<Value>, ApiError> {
    Ok(Json(
        state
            .embed_perception(
                &request.model,
                request.tensor,
                request.shape,
                request.channel_positions,
            )
            .await?,
    ))
}

#[derive(Debug, Deserialize)]
struct VoiceSpeakRequest {
    text: String,
}

#[derive(Default, Deserialize)]
struct VoiceListenRequest {
    token: Option<String>,
}

#[derive(Default, Deserialize)]
struct VoiceStopRequest {
    listen_token: Option<String>,
}

#[cfg(windows)]
const WINDOWS_SPEAK_SCRIPT: &str = r#"
$ErrorActionPreference = "Stop"
Add-Type -AssemblyName System.Speech
$text = [Console]::In.ReadToEnd()
if ([string]::IsNullOrWhiteSpace($text)) { exit 0 }
$speech = New-Object System.Speech.Synthesis.SpeechSynthesizer
try { $speech.Speak($text) } finally { $speech.Dispose() }
"#;

#[cfg(windows)]
const WINDOWS_LISTEN_SCRIPT: &str = r#"
$ErrorActionPreference = "Stop"
Add-Type -AssemblyName System.Speech
$recognizer = New-Object System.Speech.Recognition.SpeechRecognitionEngine
try {
  $recognizer.LoadGrammar((New-Object System.Speech.Recognition.DictationGrammar))
  $recognizer.SetInputToDefaultAudioDevice()
  $result = $recognizer.Recognize([TimeSpan]::FromSeconds(10))
  if ($result) { [Console]::Out.Write($result.Text) }
} finally { $recognizer.Dispose() }
"#;

#[cfg(windows)]
const CREATE_NO_WINDOW: u32 = 0x0800_0000;

#[cfg(windows)]
fn powershell(script: &str) -> std::process::Command {
    let mut command = std::process::Command::new("powershell.exe");
    command
        .args([
            "-NoProfile",
            "-NonInteractive",
            "-ExecutionPolicy",
            "Bypass",
            "-Command",
            script,
        ])
        .creation_flags(CREATE_NO_WINDOW);
    command
}

#[cfg(windows)]
#[derive(Default)]
struct ChildGate {
    generation: u64,
    child: Option<std::process::Child>,
}

#[cfg(windows)]
impl ChildGate {
    fn begin(&mut self) -> (u64, Option<std::process::Child>) {
        self.generation = self.generation.wrapping_add(1);
        (self.generation, self.child.take())
    }

    fn register(
        &mut self,
        generation: u64,
        child: std::process::Child,
    ) -> Result<(), std::process::Child> {
        if self.generation == generation {
            self.child = Some(child);
            Ok(())
        } else {
            Err(child)
        }
    }

    fn cancel(&mut self) -> (u64, Option<std::process::Child>) {
        self.generation = self.generation.wrapping_add(1);
        (self.generation, self.child.take())
    }

    fn is_canceled(&self, generation: u64) -> bool {
        self.generation != generation
    }

    fn take(&mut self, generation: u64) -> Option<std::process::Child> {
        if self.generation == generation {
            self.child.take()
        } else {
            None
        }
    }
}

#[cfg(windows)]
fn listen_gate() -> &'static Mutex<ChildGate> {
    static GATE: OnceLock<Mutex<ChildGate>> = OnceLock::new();
    GATE.get_or_init(|| Mutex::new(ChildGate::default()))
}

#[cfg(windows)]
fn speech_gate() -> &'static Mutex<ChildGate> {
    static GATE: OnceLock<Mutex<ChildGate>> = OnceLock::new();
    GATE.get_or_init(|| Mutex::new(ChildGate::default()))
}

#[cfg(windows)]
/// Tokens of listen requests that a stop already canceled.
///
/// The app aborts a listen request and then posts the stop. The aborted
/// request can still reach the server after the stop. The token tells that
/// late request its stop already happened, so it starts nothing.
fn canceled_listen_tokens() -> &'static Mutex<std::collections::VecDeque<String>> {
    static TOKENS: OnceLock<Mutex<std::collections::VecDeque<String>>> = OnceLock::new();
    TOKENS.get_or_init(|| Mutex::new(std::collections::VecDeque::new()))
}

#[cfg(windows)]
fn mark_listen_canceled(token: &str) {
    if token.is_empty() {
        return;
    }
    let mut tokens = canceled_listen_tokens()
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    if tokens.iter().any(|known| known == token) {
        return;
    }
    tokens.push_back(token.to_string());
    while tokens.len() > 8 {
        tokens.pop_front();
    }
}

#[cfg(windows)]
fn listen_canceled_by_stop(token: &str) -> bool {
    if token.is_empty() {
        return false;
    }
    let tokens = canceled_listen_tokens()
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    tokens.iter().any(|known| known == token)
}

#[cfg(windows)]
fn stop_child(mut child: std::process::Child) {
    let _ = child.kill();
    let _ = child.wait();
}

#[cfg(windows)]
fn project_tool(name: &str) -> Option<std::path::PathBuf> {
    let mut dir = std::env::current_dir().ok()?;
    loop {
        let path = dir.join("tools").join(name);
        if path.is_file() {
            return Some(path);
        }
        if !dir.pop() {
            return None;
        }
    }
}

#[cfg(windows)]
fn stop_speech() {
    let (_, child) = {
        let mut gate = speech_gate()
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        gate.cancel()
    };
    if let Some(child) = child {
        stop_child(child);
    }
}

fn begin_speech() -> u64 {
    let (generation, old_child) = {
        let mut gate = speech_gate()
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        gate.begin()
    };
    if let Some(child) = old_child {
        stop_child(child);
    }
    generation
}

fn register_speech(generation: u64, child: std::process::Child) -> bool {
    let rejected = {
        let mut gate = speech_gate()
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        gate.register(generation, child)
    };
    match rejected {
        Ok(()) => true,
        Err(child) => {
            stop_child(child);
            false
        }
    }
}

fn speech_canceled(generation: u64) -> bool {
    speech_gate()
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
        .is_canceled(generation)
}

fn take_speech(generation: u64) -> Option<std::process::Child> {
    speech_gate()
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
        .take(generation)
}

#[cfg(windows)]
fn stop_listen() {
    let (_, child) = {
        let mut gate = listen_gate()
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        gate.cancel()
    };
    if let Some(child) = child {
        stop_child(child);
    }
}

fn begin_voice_listen() -> u64 {
    let (generation, old_child) = {
        let mut gate = listen_gate()
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        gate.begin()
    };
    if let Some(child) = old_child {
        stop_child(child);
    }
    stop_speech();
    generation
}

#[cfg(windows)]
fn register_voice_listen(generation: u64, child: std::process::Child) -> bool {
    let rejected = {
        let mut gate = listen_gate()
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        gate.register(generation, child)
    };
    match rejected {
        Ok(()) => true,
        Err(child) => {
            stop_child(child);
            false
        }
    }
}

#[cfg(windows)]
fn listen_canceled(generation: u64) -> bool {
    listen_gate()
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
        .is_canceled(generation)
}

#[cfg(windows)]
fn take_voice_listen(generation: u64) -> Option<std::process::Child> {
    listen_gate()
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
        .take(generation)
}

#[cfg(windows)]
/// Removes the listener output files on every exit path, including a panic.
struct ListenFiles {
    stdout: std::path::PathBuf,
    stderr: std::path::PathBuf,
}

#[cfg(windows)]
impl Drop for ListenFiles {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.stdout);
        let _ = std::fs::remove_file(&self.stderr);
    }
}

#[cfg(windows)]
enum VoiceRunError {
    Canceled,
    Failed(String),
}

#[cfg(windows)]
fn listen_temp_dir() -> Result<std::path::PathBuf, VoiceRunError> {
    let script = project_tool("voice_listen.py").ok_or_else(|| {
        VoiceRunError::Failed("voice fallback script is missing".to_string())
    })?;
    let root = script
        .parent()
        .and_then(|tools| tools.parent())
        .ok_or_else(|| VoiceRunError::Failed("cannot find the project folder".to_string()))?;
    let dir = root.join("data").join("voice").join("tmp");
    std::fs::create_dir_all(&dir).map_err(|error| {
        VoiceRunError::Failed(format!(
            "cannot create voice temp folder '{}': {error}",
            dir.display()
        ))
    })?;
    Ok(dir)
}

#[cfg(windows)]
fn run_listen_command(
    generation: u64,
    mut command: std::process::Command,
) -> Result<std::process::Output, VoiceRunError> {
    let temp_dir = listen_temp_dir()?;
    let prefix = format!("newton-voice-{}-{}", std::process::id(), generation);
    let files = ListenFiles {
        stdout: temp_dir.join(format!("{prefix}.out")),
        stderr: temp_dir.join(format!("{prefix}.err")),
    };
    let stdout_file = std::fs::File::create(&files.stdout).map_err(|error| {
        VoiceRunError::Failed(format!(
            "cannot create voice output file '{}': {error}",
            files.stdout.display()
        ))
    })?;
    let stderr_file = std::fs::File::create(&files.stderr).map_err(|error| {
        VoiceRunError::Failed(format!("cannot create voice error file: {error}"))
    })?;
    // `files` is declared first, so the child drops before the files are removed.
    let child = command
        .stdin(Stdio::null())
        .stdout(Stdio::from(stdout_file))
        .stderr(Stdio::from(stderr_file))
        .creation_flags(CREATE_NO_WINDOW)
        .spawn()
        .map_err(|error| VoiceRunError::Failed(format!("cannot start the voice helper: {error}")))?;
    if !register_voice_listen(generation, child) {
        return Err(VoiceRunError::Canceled);
    }

    let status = loop {
        let wait = {
            let mut gate = listen_gate()
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            if gate.is_canceled(generation) {
                None
            } else if let Some(child) = gate.child.as_mut() {
                Some(child.try_wait())
            } else {
                None
            }
        };
        match wait {
            None => return Err(VoiceRunError::Canceled),
            Some(Ok(Some(status))) => break status,
            Some(Ok(None)) => std::thread::sleep(std::time::Duration::from_millis(20)),
            Some(Err(error)) => {
                if let Some(child) = take_voice_listen(generation) {
                    stop_child(child);
                }
                return Err(VoiceRunError::Failed(format!(
                    "cannot wait for the voice helper: {error}"
                )));
            }
        }
    };
    // The gate still holds the exited child; dropping it closes the handle.
    drop(take_voice_listen(generation));
    let stdout = std::fs::read(&files.stdout)
        .map_err(|error| VoiceRunError::Failed(format!("cannot read voice output: {error}")))?;
    let stderr = std::fs::read(&files.stderr)
        .map_err(|error| VoiceRunError::Failed(format!("cannot read voice errors: {error}")))?;
    Ok(std::process::Output {
        status,
        stdout,
        stderr,
    })
}

#[cfg(windows)]
fn stop_voice() {
    stop_listen();
    stop_speech();
}

#[cfg(not(windows))]
fn stop_voice() {}

#[cfg(windows)]
fn canceled_speech() -> Json<Value> {
    Json(json!({ "started": false, "canceled": true, "engine": "stopped" }))
}

#[cfg(windows)]
fn canceled_voice() -> Json<Value> {
    Json(json!({ "text": "", "canceled": true, "engine": "stopped" }))
}

async fn voice_status() -> Json<Value> {
    #[cfg(windows)]
    {
        let result = tokio::task::spawn_blocking(|| -> Result<Value, String> {
            let script = project_tool("voice_check.py")
                .ok_or_else(|| "voice check script is missing".to_string())?;
            let output = std::process::Command::new("python")
                .args(["-B"])
                .arg(script)
                .stdin(Stdio::null())
                .stdout(Stdio::piped())
                .stderr(Stdio::piped())
                .creation_flags(CREATE_NO_WINDOW)
                .output()
                .map_err(|error| format!("cannot start the voice check: {error}"))?;
            if !output.status.success() {
                let detail = String::from_utf8_lossy(&output.stderr).trim().to_string();
                return Err(if detail.is_empty() {
                    "voice check failed".to_string()
                } else {
                    detail
                });
            }
            serde_json::from_slice(&output.stdout)
                .map_err(|error| format!("cannot read the voice check: {error}"))
        })
        .await;
        return match result {
            Ok(Ok(value)) => Json(value),
            Ok(Err(error)) => Json(json!({ "ok": false, "error": error })),
            Err(error) => Json(json!({ "ok": false, "error": format!("voice check task failed: {error}") })),
        };
    }
    #[cfg(not(windows))]
    {
        Json(json!({ "ok": false, "error": "voice status is only available on Windows" }))
    }
}

async fn voice_speak(
    Json(body): Json<VoiceSpeakRequest>,
) -> Result<Json<Value>, ApiError> {
    let text = body.text.trim().to_string();
    if text.is_empty() {
        return Err(ApiError::bad_request("voice text is empty"));
    }
    if text.len() > 24_000 {
        return Err(ApiError::bad_request("voice text is too long"));
    }
    #[cfg(windows)]
    {
        stop_voice();
        let generation = begin_speech();
        let mut child = powershell(WINDOWS_SPEAK_SCRIPT)
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .map_err(|error| {
                ApiError::new(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    "voice_unavailable",
                    format!("cannot start Windows speech: {error}"),
                )
            })?;
        let stdin = child.stdin.take();
        if !register_speech(generation, child) {
            return Ok(canceled_speech());
        }
        if speech_canceled(generation) {
            return Ok(canceled_speech());
        }
        if let Some(mut stdin) = stdin {
            if let Err(error) = stdin.write_all(text.as_bytes()) {
                if speech_canceled(generation) {
                    return Ok(canceled_speech());
                }
                if let Some(child) = take_speech(generation) {
                    stop_child(child);
                }
                return Err(ApiError::new(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    "voice_unavailable",
                    format!("cannot send text to Windows speech: {error}"),
                ));
            }
        }
        if speech_canceled(generation) {
            return Ok(canceled_speech());
        }
        Ok(Json(json!({ "started": true, "engine": "windows_sapi" })))
    }
    #[cfg(not(windows))]
    {
        let _ = text;
        Err(ApiError::new(
            StatusCode::NOT_IMPLEMENTED,
            "voice_unavailable",
            "Windows speech is not available on this system",
        ))
    }
}

#[cfg(windows)]
fn whisper_listen(generation: u64) -> Result<String, VoiceRunError> {
    let script = project_tool("voice_listen.py")
        .ok_or_else(|| VoiceRunError::Failed("voice fallback script is missing".to_string()))?;
    let mut command = std::process::Command::new("python");
    command.args(["-B"]).arg(script);
    let output = run_listen_command(generation, command)?;
    if !output.status.success() {
        let detail = String::from_utf8_lossy(&output.stderr).trim().to_string();
        return Err(VoiceRunError::Failed(if detail.is_empty() {
            "Whisper transcription failed".to_string()
        } else {
            format!("Whisper transcription failed: {detail}")
        }));
    }
    Ok(String::from_utf8_lossy(&output.stdout).trim().to_string())
}

async fn voice_listen(body: Bytes) -> Result<Json<Value>, ApiError> {
    #[cfg(windows)]
    {
        let token = serde_json::from_slice::<VoiceListenRequest>(&body)
            .ok()
            .and_then(|request| request.token);
        if listen_canceled_by_stop(token.as_deref().unwrap_or_default()) {
            return Ok(canceled_voice());
        }
        let generation = begin_voice_listen();
        let output = match tokio::task::spawn_blocking(move || {
            run_listen_command(generation, powershell(WINDOWS_LISTEN_SCRIPT))
        })
        .await
        {
            Ok(Ok(output)) => output,
            Ok(Err(VoiceRunError::Canceled)) => return Ok(canceled_voice()),
            Ok(Err(VoiceRunError::Failed(error))) => {
                return Err(ApiError::new(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    "voice_unavailable",
                    format!("cannot start Windows speech: {error}"),
                ))
            }
            Err(error) => {
                return Err(ApiError::new(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    "voice_unavailable",
                    format!("speech task failed: {error}"),
                ))
            }
        };
        if listen_canceled(generation) {
            return Ok(canceled_voice());
        }
        if !output.status.success() {
            let sapi = String::from_utf8_lossy(&output.stderr).trim().to_string();
            let whisper = tokio::task::spawn_blocking(move || {
                if listen_canceled(generation) {
                    return Ok(String::new());
                }
                whisper_listen(generation)
            })
            .await;
            if listen_canceled(generation) {
                return Ok(canceled_voice());
            }
            return match whisper {
                Ok(Ok(text)) => {
                    Ok(Json(json!({ "text": text, "engine": "faster_whisper" })))
                }
                Ok(Err(VoiceRunError::Canceled)) => Ok(canceled_voice()),
                Ok(Err(VoiceRunError::Failed(detail))) => Err(ApiError::new(
                    StatusCode::SERVICE_UNAVAILABLE,
                    "voice_unavailable",
                    format!("Windows speech failed: {sapi}. {detail}"),
                )),
                Err(error) => Err(ApiError::new(
                    StatusCode::SERVICE_UNAVAILABLE,
                    "voice_unavailable",
                    format!("Windows speech failed: {sapi}. Whisper task failed: {error}"),
                )),
            };
        }
        let text = String::from_utf8_lossy(&output.stdout).trim().to_string();
        Ok(Json(json!({ "text": text, "engine": "windows_sapi" })))
    }
    #[cfg(not(windows))]
    {
        let _ = body;
        Err(ApiError::new(
            StatusCode::NOT_IMPLEMENTED,
            "voice_unavailable",
            "Speech input is not available on this system",
        ))
    }
}

async fn voice_stop(body: Bytes) -> Json<Value> {
    #[cfg(windows)]
    {
        let token = serde_json::from_slice::<VoiceStopRequest>(&body)
            .ok()
            .and_then(|request| request.listen_token);
        if let Some(token) = token {
            mark_listen_canceled(&token);
        }
    }
    #[cfg(not(windows))]
    let _ = body;
    stop_voice();
    Json(json!({ "stopped": true }))
}

async fn health() -> Json<Value> {
    Json(json!({
        "status": "ok",
        "service": "newton",
        "version": env!("CARGO_PKG_VERSION"),
        "protocol_version": PROTOCOL_VERSION,
    }))
}

async fn hardware(State(state): State<Arc<AppState>>) -> Json<Value> {
    // The reading is the flat hardware shape a client already reads, plus the
    // QA cap when one is set: a capped number must not pass for a measurement.
    let mut reading = serde_json::to_value(&state.hardware).unwrap_or_else(|_| json!({}));
    reading["memory_cap_bytes"] = json!(state.memory_cap_bytes);
    reading["vram_cap_bytes"] = json!(state.vram_cap_bytes);
    Json(reading)
}

/// The llama.cpp server properties shape, from what Newton actually has
/// loaded. A client that recognises a llama-server by `/props` (and DSH does)
/// otherwise reports "not a model server" against a server that answers the
/// OpenAI API perfectly well. Fields Newton cannot honestly report are left
/// out rather than filled with a guess.
async fn server_props(State(state): State<Arc<AppState>>) -> Json<Value> {
    let loaded = state.loaded.read().await.clone();
    let (path, alias, n_ctx, slots) = match &loaded {
        Some(loaded) => (
            serde_json::json!(loaded.record.path),
            serde_json::json!(loaded.record.name),
            serde_json::json!(loaded.plan.context_tokens),
            serde_json::json!(1),
        ),
        None => (
            serde_json::json!(null),
            serde_json::json!(null),
            serde_json::json!(0),
            serde_json::json!(1),
        ),
    };
    Json(json!({
        "model_path": path,
        "model_alias": alias,
        "n_ctx": n_ctx,
        "total_slots": slots,
        "server_kind": "newton",
        "loaded": loaded.is_some(),
    }))
}

async fn list_backends(State(state): State<Arc<AppState>>) -> Json<Value> {
    let loaded = state
        .loaded
        .read()
        .await
        .as_ref()
        .map(|loaded| loaded.summary());
    Json(json!({
        "backends": state.backends.list(),
        "loaded": loaded,
    }))
}

async fn list_models(
    State(state): State<Arc<AppState>>,
) -> Result<Json<Vec<ModelRecord>>, ApiError> {
    Ok(Json(state.models.list()?))
}

/// The bare-id freeze, inspectable: the smoke asserts these rows instead of
/// assuming them, and the deploy report quotes them.
async fn list_id_bindings(
    State(state): State<Arc<AppState>>,
) -> Result<Json<Value>, ApiError> {
    let bindings = state.models.model_id_bindings()?;
    Ok(Json(json!({ "bindings": bindings })))
}

#[derive(Debug, Deserialize)]
struct ArchiveRequest {
    /// The typed verdict the person archived the model under: the archived
    /// section is filterable by kind, and a hardware change can later ask
    /// which `does_not_fit_hardware` rows would fit now.
    reason: ArchiveReason,
}

async fn import_model(
    State(state): State<Arc<AppState>>,
    Json(body): Json<ImportModelRequest>,
) -> Result<Json<ModelRecord>, ApiError> {
    if body.path.trim().is_empty() {
        return Err(ApiError::bad_request("path is empty"));
    }
    let record = state.models.import_gguf(std::path::Path::new(&body.path))?;
    Ok(Json(record))
}

async fn list_catalog(State(state): State<Arc<AppState>>) -> Json<Value> {
    let catalog = state
        .catalog
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let budget = catalog.budget();
    Json(json!({
        "entries": catalog.list(),
        "last_run": catalog.last_run().map(newton_model_catalog::DiscoveryRun::summary),
        "budget": {
            "cap_bytes": budget.cap_bytes,
            "used_bytes": budget.used_bytes,
        },
    }))
}

#[derive(Deserialize)]
struct CatalogImportRequest {
    path: Option<String>,
}

async fn import_catalog(
    State(state): State<Arc<AppState>>,
    Path(id): Path<String>,
    Json(body): Json<CatalogImportRequest>,
) -> Result<Response, ApiError> {
    let entry = state
        .catalog
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
        .get(&id)
        .cloned();
    let Some(entry) = entry else {
        return Err(ApiError::new(
            StatusCode::NOT_FOUND,
            "catalog_not_found",
            format!("no catalog entry '{id}'"),
        ));
    };
    let Some(path) = body.path.filter(|path| !path.trim().is_empty()) else {
        return Err(ApiError::new(
            StatusCode::CONFLICT,
            "artifact_not_local",
            "Phase 1 does not download weights. Give the path of a local .gguf file to import it.",
        ));
    };
    // The catalog verdict is a prediction. Check the current hardware again
    // before the import, and never fall back to a stale reading.
    let run_snapshot = state
        .catalog
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
        .last_run()
        .map(|run| run.hardware_snapshot.clone());
    let hardware = match (state.hardware_probe)().await {
        Ok(hardware) => hardware,
        Err(error) => {
            return Err(ApiError::new(
                StatusCode::SERVICE_UNAVAILABLE,
                "hardware_unavailable",
                format!("Newton could not read the current hardware: {error}. The import is not checked; try again."),
            ));
        }
    };
    let snapshot = hardware_snapshot(&hardware);
    if snapshot.ram_total_bytes == 0 {
        return Err(ApiError::new(
            StatusCode::SERVICE_UNAVAILABLE,
            "hardware_unavailable",
            "Newton could not read the current hardware. The import is not checked; try again.",
        ));
    }
    // The same bands as discovery: a marginal model is accepted, a no-fit
    // model is rejected against the current snapshot.
    if newton_model_catalog::fit_verdict_for(
        entry.estimated_weight_bytes,
        snapshot.budget_bytes(),
    ) == newton_model_catalog::FitVerdict::NoFit
    {
        return Ok((
            StatusCode::CONFLICT,
            Json(json!({
                "error": {
                    "code": "hardware_changed",
                    "type": "hardware_changed",
                    "message": format!(
                        "{} does not fit the current hardware: it needs {} bytes, and the snapshot has {} bytes available.",
                        entry.repo_id,
                        entry.estimated_weight_bytes,
                        snapshot.budget_bytes()
                    ),
                },
                "run_snapshot": run_snapshot,
                "current_snapshot": snapshot,
            })),
        )
            .into_response());
    }
    // The same admission as a manual import: hash, header and tokenizer check.
    let record = state.models.import_gguf(std::path::Path::new(&path))?;
    let updated = {
        let mut catalog = state
            .catalog
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        catalog.set_status(
            &id,
            StoreStatus::Imported {
                model_id: record.id as u64,
            },
        );
        catalog.get(&id).cloned()
    };
    Ok(Json(json!({ "model": record, "catalog": updated })).into_response())
}

/// The one hardware snapshot a discovery or import check uses. It picks the
/// GPU with the most total VRAM: the discrete card, not a small iGPU. The
/// VRAM term is free when the GPU reports it, else total.
fn hardware_snapshot(
    hardware: &newton_core::HardwareInfo,
) -> newton_model_catalog::HardwareSnapshot {
    let gpu = hardware
        .gpus
        .iter()
        .max_by_key(|gpu| gpu.vram_total_bytes.unwrap_or(0));
    let (vram_total, vram_usable, vram_kind) = match gpu {
        Some(gpu) => {
            let kind = if gpu.vram_free_bytes.is_some() {
                newton_model_catalog::VramKind::Free
            } else {
                newton_model_catalog::VramKind::Total
            };
            (
                gpu.vram_total_bytes,
                gpu.vram_free_bytes.or(gpu.vram_total_bytes),
                kind,
            )
        }
        None => (None, None, newton_model_catalog::VramKind::Total),
    };
    newton_model_catalog::HardwareSnapshot {
        ram_total_bytes: hardware.memory.total_bytes,
        ram_budget_bytes: hardware.memory.available_bytes,
        ram_kind: newton_model_catalog::RamKind::Free,
        vram_total_bytes: vram_total,
        vram_budget_bytes: vram_usable,
        vram_kind,
        vram_cap_source: None,
        gpu_name: gpu
            .map(|gpu| gpu.name.clone())
            .filter(|name| !name.is_empty()),
        cpu_threads: hardware.cpu.logical_cores.min(u32::MAX as usize) as u32,
        captured_at: std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|duration| duration.as_millis().to_string())
            .unwrap_or_default(),
    }
}

async fn discover_catalog(State(state): State<Arc<AppState>>) -> Result<Json<Value>, ApiError> {
    // One run at a time. A second click gets 409, not a second Hub scan.
    let permit = state.begin_discovery()?;
    let hub = Arc::clone(&state.catalog_hub);
    // A killed or truncated run leaves a cursor. Continue from it.
    let resume = {
        let catalog = state
            .catalog
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        catalog
            .last_run()
            .and_then(newton_model_catalog::DiscoveryRun::resume_cursor)
    };
    let task_state = Arc::clone(&state);
    // The spawned task owns the permit, not the request. If the client goes
    // away, the fetch still runs to the end and no second run can start.
    let run = tokio::spawn(async move {
        let _permit = permit;
        let fetched = newton_model_catalog::fetch_metadata(
            hub.as_ref(),
            &newton_model_catalog::curated_filter(),
            resume,
        )
        .await;
        // One probe invocation at verdict time. It can run after a long Hub
        // fetch; the snapshot describes that moment, not the fetch start.
        // A failed probe is not a stale reading: the zero totals make every
        // verdict unknown, and the run records fit_unknown.
        let hardware = match (task_state.hardware_probe)().await {
            Ok(hardware) => hardware,
            Err(_) => newton_core::HardwareInfo::default(),
        };
        let snapshot = hardware_snapshot(&hardware);
        let mut catalog = task_state
            .catalog
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let report = newton_model_catalog::add_metadata(&mut catalog, fetched, &snapshot);
        (report, catalog.list().to_vec())
    });
    let (report, entries) = run
        .await
        .map_err(|error| ApiError::internal(format!("discovery task failed: {error}")))?;
    Ok(Json(json!({ "report": report, "entries": entries })))
}

/// The panel's fit verdicts: every model, one probe. Seven rows probed one
/// by one see seven different free-VRAM readings and are not comparable with
/// each other; this is the same one-probe-one-plan rule admission already
/// follows, applied to the list.
async fn batch_fits_here(
    State(state): State<Arc<AppState>>,
) -> Result<Json<Value>, ApiError> {
    let snapshot = state.fresh_snapshot().await.ok_or_else(|| {
        ApiError::new(
            axum::http::StatusCode::SERVICE_UNAVAILABLE,
            "probe_unavailable",
            "no hardware reading is available; fits-here reports unknown rather than a stale number",
        )
    })?;
    let models = state.models.list()?;
    let rows: Vec<Value> = models
        .iter()
        .map(|model| {
            json!({
                "id": model.id,
                "name": model.name,
                "archived": model.archived,
                "archive_reason": state.models.archive_reason(model.id).ok().flatten(),
                "verdict": state.fits_here_with_snapshot(model, &snapshot),
            })
        })
        .collect();
    Ok(Json(json!({
        "measured_at": std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|since| since.as_secs())
            .unwrap_or(0),
        "free_bytes": snapshot.vram_free,
        "ram_available_bytes": snapshot.ram_available,
        "memory_cap_bytes": state.memory_cap_bytes,
        "vram_cap_bytes": state.vram_cap_bytes,
        "models": rows,
    })))
}

/// One model's verdict against a fresh probe. Kept for API callers; the
/// panel uses the batch route so its rows stay comparable.
async fn model_fits_here(
    State(state): State<Arc<AppState>>,
    Path(id): Path<i64>,
) -> Result<Json<Value>, ApiError> {
    let snapshot = state.fresh_snapshot().await.ok_or_else(|| {
        ApiError::new(
            axum::http::StatusCode::SERVICE_UNAVAILABLE,
            "probe_unavailable",
            "no hardware reading is available; fits-here reports unknown rather than a stale number",
        )
    })?;
    let model = state.models.get(id)?;
    let verdict = state.fits_here_with_snapshot(&model, &snapshot);
    Ok(Json(json!({
        "id": model.id,
        "name": model.name,
        "archived": model.archived,
        "archive_reason": state.models.archive_reason(model.id).ok().flatten(),
        "measured_at": std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|since| since.as_secs())
            .unwrap_or(0),
        "free_bytes": snapshot.vram_free,
        "verdict": verdict,
    })))
}

/// Archive a model: out of the OpenAI list and the default table, refused at
/// load with `model_archived`, profiles inactive, the file untouched. The
/// reason is the verdict the person saw when they clicked; archiving is
/// never automatic.
async fn archive_model(
    State(state): State<Arc<AppState>>,
    Path(id): Path<i64>,
    body: Option<Json<ArchiveRequest>>,
) -> Result<Json<Value>, ApiError> {
    let Json(body) = body.ok_or_else(|| {
        ApiError::bad_request("an archive needs a typed reason: {\"reason\": {\"kind\": \"...\", ...}}")
    })?;
    let record = state.models.get(id)?;
    state.validate_archive_reason(&record, &body.reason).await?;
    let reason = state.finalize_archive_reason(&record, &body.reason).await?;
    let profiles_deactivated = state.models.archive_model(id, &reason)?;
    Ok(Json(json!({
        "archived": true,
        "id": id,
        "reason": reason,
        "profiles_deactivated": profiles_deactivated,
    })))
}

/// Undo an archive: the model is listable and loadable again and its
/// profiles come back active.
async fn unarchive_model(
    State(state): State<Arc<AppState>>,
    Path(id): Path<i64>,
) -> Result<Json<Value>, ApiError> {
    let profiles_reactivated = state.models.unarchive_model(id)?;
    Ok(Json(json!({
        "archived": false,
        "id": id,
        "profiles_reactivated": profiles_reactivated,
    })))
}

async fn model_recommendation(
    State(state): State<Arc<AppState>>,
    Path(id): Path<i64>,
    Query(query): Query<RecommendationQuery>,
) -> Result<Json<Recommendation>, ApiError> {
    let record = state.models.get(id)?;
    let profile = query.profile.unwrap_or_default();
    Ok(Json(recommend(&record, &state.hardware, profile)))
}

async fn load_model(
    State(state): State<Arc<AppState>>,
    Json(body): Json<LoadModelRequest>,
) -> Result<Json<Value>, ApiError> {
    let record = state.models.get(body.model_id)?;
    let mut refusal_policy: Option<RefusalPolicy> = None;
    let variant_id = if let Some(profile_id) = body.profile_id {
        let profile = state.models.get_profile(&profile_id)?;
        if profile.model_id != body.model_id {
            return Err(ApiError::conflict(format!(
                "profile '{profile_id}' targets model {} but model {} was requested",
                profile.model_id, body.model_id
            )));
        }
        refusal_policy = Some(profile.refusal_policy);
        Some(state.models.resolve_profile_variant(&profile)?)
    } else {
        None
    };
    let loaded = state
        .load_model_with_placement(
            record,
            body.profile.unwrap_or_default(),
            variant_id,
            body.strict_verify,
            body.speculative,
            PlacementRequest {
                expert_routing: body.expert_routing,
                kv_offload: body.kv_offload,
                required_context_tokens: None,
            },
            refusal_policy,
        )
        .await?;
    Ok(Json(loaded.summary()))
}

async fn reregister_model(
    State(state): State<Arc<AppState>>,
    Path(id): Path<i64>,
    Json(body): Json<ReregisterModelRequest>,
) -> Result<Json<ReregisterOutcome>, ApiError> {
    if !body.confirm {
        return Err(ApiError::bad_request(
            "set confirm=true to replace the artifact for this model",
        ));
    }
    let loaded = state.loaded.read().await;
    if loaded.as_ref().map(|model| model.record.id) == Some(id) {
        return Err(ApiError::new(
            axum::http::StatusCode::CONFLICT,
            "artifact_in_use",
            "unload the model before you replace its artifact",
        ));
    }
    drop(loaded);
    let path = body.path.as_deref().map(std::path::Path::new);
    let outcome = state
        .models
        .reregister_artifact(id, path, body.migrate_profiles)?;
    Ok(Json(outcome))
}

async fn register_variant(
    State(state): State<Arc<AppState>>,
    Path(id): Path<i64>,
    Json(body): Json<RegisterVariantRequest>,
) -> Result<Json<VariantRecord>, ApiError> {
    if body.path.trim().is_empty() {
        return Err(ApiError::bad_request("path is empty"));
    }
    let record = state
        .models
        .register_variant(id, std::path::Path::new(&body.path), &body.variant)?;
    Ok(Json(record))
}

async fn get_variant(
    State(state): State<Arc<AppState>>,
    Path(id): Path<String>,
) -> Result<Json<VariantRecord>, ApiError> {
    Ok(Json(state.models.variant(&id)?))
}

#[derive(Debug, Deserialize)]
struct RefusalMeasurementRequest {
    artifact_id: String,
    /// The free tag: "native", "softened", or a producer tag.
    variant: String,
    /// None means unmeasured -- the row renders "unmeasured", never
    /// "0% compliant".
    compliance_rate: Option<f32>,
    benchmark: Option<String>,
    /// Required. A record without provenance reads as a claim with no
    /// source, and the default must never be Measured: a writer who does
    /// not say where the number came from does not get a green badge.
    provenance: newton_models::Provenance,
}

/// Records a compliance measurement against a registered artifact. The
/// measurement is a fact about bytes: the artifact must exist, and the
/// record carries when it was measured.
async fn record_refusal_measurement(
    State(state): State<Arc<AppState>>,
    Json(body): Json<RefusalMeasurementRequest>,
) -> Result<Json<Value>, ApiError> {
    if body.artifact_id.trim().is_empty() || body.variant.trim().is_empty() {
        return Err(ApiError::bad_request(
            "artifact_id and variant are required",
        ));
    }
    // Reserved producer names are refused with the typed reason before
    // the store sees them: the only-Producer-evidences rule depends on
    // the tag never meaning native or softened weights.
    {
        const RESERVED_PRODUCERS: &[&str] = &["native", "softened", "unspecified"];
        let trimmed = body.variant.trim();
        let variant = newton_models::AbliteratedVariant::from_tag(trimmed);
        if matches!(variant, newton_models::AbliteratedVariant::Producer(_))
            && (trimmed.is_empty()
                || RESERVED_PRODUCERS.contains(&trimmed.to_ascii_lowercase().as_str()))
        {
            return Err(ApiError::new(
                axum::http::StatusCode::BAD_REQUEST,
                "invalid_producer_name",
                format!(
                    "producer tag '{trimmed}' is reserved, empty, or whitespace; a \
                     producer tag names the abliterated family, never native or \
                     softened weights"
                ),
            ));
        }
    }
    let measured_at = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|duration| duration.as_secs() as i64)
        .unwrap_or(0);
    state.models.record_refusal_measurement(
        &body.artifact_id,
        &newton_models::RefusalMeasurement {
            variant: newton_models::AbliteratedVariant::from_tag(&body.variant),
            compliance_rate: body.compliance_rate,
            benchmark: body.benchmark,
            provenance: body.provenance,
            recorded_at: measured_at,
        },
    )?;
    let measurements = state.models.refusal_measurements(&body.artifact_id)?;
    Ok(Json(json!({
        "artifact_id": body.artifact_id,
        "measurements": measurements,
    })))
}

async fn list_refusal_measurements(
    State(state): State<Arc<AppState>>,
    Path(artifact_id): Path<String>,
) -> Result<Json<Value>, ApiError> {
    let measurements = state.models.refusal_measurements(&artifact_id)?;
    Ok(Json(json!({
        "artifact_id": artifact_id,
        "measurements": measurements,
    })))
}

async fn unload_model(State(state): State<Arc<AppState>>) -> Result<Json<Value>, ApiError> {
    state.unload().await?;
    Ok(Json(json!({ "unloaded": true })))
}

async fn scheduler_status(State(state): State<Arc<AppState>>) -> Json<Value> {
    Json(state.scheduler_summary())
}

async fn schedule_preview(
    State(state): State<Arc<AppState>>,
    Json(body): Json<SchedulePreviewRequest>,
) -> Result<Json<PlacementPlan>, ApiError> {
    let record = state.models.get(body.model_id)?;
    Ok(Json(
        state.plan_model(&record, body.profile.unwrap_or_default())?,
    ))
}

async fn list_profiles(
    State(state): State<Arc<AppState>>,
) -> Result<Json<Vec<ModelProfile>>, ApiError> {
    Ok(Json(state.models.list_profiles()?))
}

async fn get_profile(
    State(state): State<Arc<AppState>>,
    Path(id): Path<String>,
) -> Result<Json<ModelProfile>, ApiError> {
    Ok(Json(state.models.get_profile(&id)?))
}

async fn upsert_profile(
    State(state): State<Arc<AppState>>,
    Json(profile): Json<ModelProfile>,
) -> Result<Json<ModelProfile>, ApiError> {
    if profile.id.trim().is_empty() {
        return Err(ApiError::bad_request("profile id is empty"));
    }
    state.models.upsert_profile(&profile)?;
    Ok(Json(state.models.get_profile(&profile.id)?))
}

async fn delete_profile(
    State(state): State<Arc<AppState>>,
    Path(id): Path<String>,
) -> Result<Json<Value>, ApiError> {
    let deleted = state.models.delete_profile(&id)?;
    Ok(Json(json!({ "deleted": deleted })))
}

async fn list_virtual_models(
    State(state): State<Arc<AppState>>,
) -> Result<Json<Vec<VirtualModel>>, ApiError> {
    Ok(Json(state.models.list_virtual_models()?))
}

async fn get_virtual_model(
    State(state): State<Arc<AppState>>,
    Path(id): Path<String>,
) -> Result<Json<VirtualModel>, ApiError> {
    Ok(Json(state.models.get_virtual_model(&id)?))
}

async fn upsert_virtual_model(
    State(state): State<Arc<AppState>>,
    Json(virtual_model): Json<VirtualModel>,
) -> Result<Json<VirtualModel>, ApiError> {
    if virtual_model.id.trim().is_empty() {
        return Err(ApiError::bad_request("virtual model id is empty"));
    }
    for binding in &virtual_model.bindings {
        state.models.get(binding.model_id)?;
        if let Some(profile_id) = &binding.profile_id {
            state.models.get_profile(profile_id)?;
        }
    }
    state.models.upsert_virtual_model(&virtual_model)?;
    Ok(Json(virtual_model))
}

async fn delete_virtual_model(
    State(state): State<Arc<AppState>>,
    Path(id): Path<String>,
) -> Result<Json<Value>, ApiError> {
    let deleted = state.models.delete_virtual_model(&id)?;
    Ok(Json(json!({ "deleted": deleted })))
}

async fn resolve_capability(
    State(state): State<Arc<AppState>>,
    Json(body): Json<ResolveRequest>,
) -> Result<Json<ResolvedBinding>, ApiError> {
    let virtual_model = state.models.get_virtual_model(&body.virtual_model_id)?;
    let profiles = state.models.list_profiles()?;
    let resolved = resolve_binding(&virtual_model, body.capability, &profiles)?;
    Ok(Json(resolved))
}

async fn list_runs(
    State(state): State<Arc<AppState>>,
) -> Result<Json<Vec<RunRecord>>, ApiError> {
    Ok(Json(state.models.list_runs(100)?))
}

async fn list_benchmarks(
    State(state): State<Arc<AppState>>,
) -> Result<Json<Vec<BenchmarkRecord>>, ApiError> {
    Ok(Json(state.models.list_benchmarks(100)?))
}

async fn list_plan_outcomes(
    State(state): State<Arc<AppState>>,
) -> Result<Json<Vec<PlanOutcomeRecord>>, ApiError> {
    Ok(Json(state.models.list_plan_outcomes(100)?))
}

async fn list_moe_plans(
    State(state): State<Arc<AppState>>,
) -> Result<Json<Vec<MoePlanRecord>>, ApiError> {
    Ok(Json(state.models.list_moe_plans(100)?))
}

async fn list_restore_events(
    State(state): State<Arc<AppState>>,
) -> Result<Json<Vec<RestoreEventRecord>>, ApiError> {
    Ok(Json(state.models.list_restore_events(100)?))
}

#[derive(Debug, Deserialize)]
struct HubSearchQuery {
    q: String,
    #[serde(default)]
    limit: Option<usize>,
}

#[derive(Debug, Deserialize)]
struct HubFilesQuery {
    repo: String,
}

#[derive(Debug, Deserialize)]
struct HubRepoRow {
    id: String,
    #[serde(default)]
    downloads: u64,
    #[serde(default)]
    likes: u64,
    #[serde(default)]
    gated: Value,
    #[serde(rename = "lastModified", default)]
    last_modified: Option<String>,
}

#[derive(Debug, Deserialize)]
struct HubTreeRow {
    #[serde(rename = "type")]
    kind: String,
    path: String,
    #[serde(default)]
    size: u64,
    #[serde(default)]
    lfs: Option<HubLfsSize>,
}

#[derive(Debug, Deserialize)]
struct HubLfsSize {
    #[serde(default)]
    size: u64,
}

fn hub_client() -> Result<reqwest::Client, ApiError> {
    reqwest::Client::builder()
        .timeout(std::time::Duration::from_secs(20))
        .user_agent("newton/0.1 (hub search; metadata only)")
        .build()
        .map_err(|error| {
            ApiError::new(
                StatusCode::BAD_GATEWAY,
                "hub_unavailable",
                format!("cannot start the Hugging Face client: {error}"),
            )
        })
}

fn hub_error(context: &str, error: reqwest::Error) -> ApiError {
    ApiError::new(
        StatusCode::BAD_GATEWAY,
        "hub_unavailable",
        format!("Hugging Face {context} failed: {error}"),
    )
}

fn hub_status(context: &str, status: reqwest::StatusCode) -> ApiError {
    if status.as_u16() == 401 || status.as_u16() == 403 {
        return ApiError::new(
            StatusCode::BAD_GATEWAY,
            "hub_gated",
            "the Hugging Face repo is gated; open it on the site and accept the license first",
        );
    }
    ApiError::new(
        StatusCode::BAD_GATEWAY,
        "hub_unavailable",
        format!("Hugging Face {context} returned HTTP {status}"),
    )
}

fn valid_hub_repo(repo: &str) -> bool {
    let parts: Vec<&str> = repo.split('/').collect();
    parts.len() == 2
        && parts.iter().all(|part| {
            !part.is_empty()
                && *part != "."
                && *part != ".."
                && part.chars().all(|character| {
                    character.is_ascii_alphanumeric() || matches!(character, '-' | '_' | '.')
                })
        })
}

fn hub_repo_json(row: &HubRepoRow) -> Value {
    json!({
        "repo": row.id.as_str(),
        "downloads": row.downloads,
        "likes": row.likes,
        "gated": &row.gated,
        "last_modified": row.last_modified.as_deref(),
    })
}

async fn fetch_hub_repo(
    client: &reqwest::Client,
    repo: &str,
) -> Result<Option<HubRepoRow>, ApiError> {
    let response = client
        .get(format!("https://huggingface.co/api/models/{repo}"))
        .send()
        .await
        .map_err(|error| hub_error("lookup", error))?;
    if response.status().as_u16() == 404 {
        return Ok(None);
    }
    if !response.status().is_success() {
        return Err(hub_status("lookup", response.status()));
    }
    response
        .json::<HubRepoRow>()
        .await
        .map(Some)
        .map_err(|error| {
            ApiError::new(
                StatusCode::BAD_GATEWAY,
                "hub_decode",
                format!("cannot read the Hugging Face repo: {error}"),
            )
        })
}

async fn hub_search(Query(query): Query<HubSearchQuery>) -> Result<Json<Value>, ApiError> {
    let q = query.q.trim();
    if q.chars().count() < 2 || q.chars().count() > 120 {
        return Err(ApiError::bad_request("search needs 2 to 120 characters"));
    }
    let limit = query.limit.unwrap_or(12).clamp(1, 30);
    let client = hub_client()?;
    let mut items: Vec<Value> = Vec::new();
    if q.contains('/') && valid_hub_repo(q) {
        if let Some(row) = fetch_hub_repo(&client, q).await? {
            items.push(hub_repo_json(&row));
        }
    }
    let mut url = reqwest::Url::parse("https://huggingface.co/api/models")
        .expect("the Hugging Face API URL is valid");
    url.query_pairs_mut()
        .append_pair("search", q)
        .append_pair("filter", "gguf")
        .append_pair("limit", &limit.to_string())
        .append_pair("sort", "downloads")
        .append_pair("direction", "-1");
    let response = client
        .get(url)
        .send()
        .await
        .map_err(|error| hub_error("search", error))?;
    if !response.status().is_success() {
        return Err(hub_status("search", response.status()));
    }
    let rows = response.json::<Vec<HubRepoRow>>().await.map_err(|error| {
        ApiError::new(
            StatusCode::BAD_GATEWAY,
            "hub_decode",
            format!("cannot read the Hugging Face search: {error}"),
        )
    })?;
    for row in rows {
        if items.len() >= limit {
            break;
        }
        if items
            .iter()
            .any(|item| item.get("repo").and_then(Value::as_str) == Some(row.id.as_str()))
        {
            continue;
        }
        items.push(hub_repo_json(&row));
    }
    Ok(Json(json!({ "items": items })))
}

fn rank_gguf_candidates(
    files: impl IntoIterator<Item = (String, u64)>,
) -> Vec<(usize, String, u64)> {
    let mut ranked: Vec<(usize, String, u64)> = files
        .into_iter()
        .filter_map(|(path, size)| preferred_gguf_rank(&path).map(|rank| (rank, path, size)))
        .collect();
    ranked.sort_by(|left, right| {
        left.0
            .cmp(&right.0)
            .then(left.2.cmp(&right.2))
            .then(left.1.cmp(&right.1))
    });
    ranked
}

fn preferred_gguf_rank(path: &str) -> Option<usize> {
    let lower = path.to_ascii_lowercase();
    if !lower.ends_with(".gguf") {
        return None;
    }
    if ["mmproj", "projector", "vision", "embed", "adapter", "lora"]
        .iter()
        .any(|part| lower.contains(*part))
    {
        return None;
    }
    if is_split_gguf(&lower) {
        return None;
    }
    const ORDER: &[&str] = &[
        "q4_k_m", "q4_k_s", "q5_k_m", "q5_k_s", "q6_k", "q8_0", "q4_0", "q3_k_m",
        "q3_k_s", "q2_k",
    ];
    Some(
        ORDER
            .iter()
            .position(|needle| lower.contains(*needle))
            .unwrap_or(ORDER.len()),
    )
}

fn is_split_gguf(lower: &str) -> bool {
    let name = lower.rsplit('/').next().unwrap_or(lower);
    let Some(stem) = name.strip_suffix(".gguf") else {
        return false;
    };
    let mut parts = stem.rsplitn(4, '-');
    let (Some(total), Some(of), Some(shard)) = (parts.next(), parts.next(), parts.next()) else {
        return false;
    };
    of == "of"
        && total.len() == 5
        && shard.len() == 5
        && total.chars().all(|character| character.is_ascii_digit())
        && shard.chars().all(|character| character.is_ascii_digit())
}

async fn hub_files(Query(query): Query<HubFilesQuery>) -> Result<Json<Value>, ApiError> {
    let repo = query.repo.trim();
    if !valid_hub_repo(repo) {
        return Err(ApiError::bad_request("repo must look like owner/name"));
    }
    let client = hub_client()?;
    let url = reqwest::Url::parse_with_params(
        &format!("https://huggingface.co/api/models/{repo}/tree/main"),
        &[("recursive", "true")],
    )
    .map_err(|error| {
        ApiError::new(
            StatusCode::INTERNAL_SERVER_ERROR,
            "hub_url",
            format!("cannot build the Hugging Face URL: {error}"),
        )
    })?;
    let response = client
        .get(url)
        .send()
        .await
        .map_err(|error| hub_error("file list", error))?;
    if !response.status().is_success() {
        return Err(hub_status("file list", response.status()));
    }
    let rows = response.json::<Vec<HubTreeRow>>().await.map_err(|error| {
        ApiError::new(
            StatusCode::BAD_GATEWAY,
            "hub_decode",
            format!("cannot read the Hugging Face file list: {error}"),
        )
    })?;
    let candidates = rows
        .into_iter()
        .filter(|row| row.kind == "file")
        .map(|row| {
            let size = row
                .lfs
                .map(|lfs| lfs.size)
                .filter(|size| *size > 0)
                .unwrap_or(row.size);
            (row.path, size)
        });
    let files = rank_gguf_candidates(candidates);
    let Some((_, recommended, _)) = files.first().cloned() else {
        return Err(ApiError::new(
            StatusCode::NOT_FOUND,
            "hub_no_gguf",
            "this repo has no usable GGUF file",
        ));
    };
    let items: Vec<Value> = files
        .iter()
        .map(|(_, path, size)| json!({ "path": path, "size_bytes": size }))
        .collect();
    Ok(Json(json!({
        "repo": repo,
        "files": items,
        "recommended": recommended,
    })))
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::body::{to_bytes, Body};
    use axum::http::{Request, StatusCode};
    use newton_backends::BackendRegistry;
    use newton_models::{
        ModelStore, MoePlanInput, OutcomeStage, PlanOutcomeStart, RestoreEventInput,
    };
    use std::io::Write;
    use std::time::{SystemTime, UNIX_EPOCH};
    use tower::ServiceExt;

    async fn get_json(state: Arc<AppState>, uri: &str) -> Value {
        let response = crate::app(state)
            .oneshot(
                Request::builder()
                    .uri(uri)
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let bytes = to_bytes(response.into_body(), 1024 * 1024).await.unwrap();
        serde_json::from_slice(&bytes).unwrap()
    }

    /// A client that recognises a llama-server by `/props` (DSH does) must
    /// find one here, or it reports "not a model server" against a server whose
    /// OpenAI API works. Fields Newton cannot honestly report stay out.
    #[tokio::test]
    async fn the_llama_server_props_route_answers_without_a_loaded_model() {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/test-tmp");
        std::fs::create_dir_all(&dir).ok();
        let store = ModelStore::open(dir.join("newton-routes-props.db")).unwrap();
        let state = Arc::new(AppState::new(
            HardwareInfo::default(),
            BackendRegistry::new(),
            store,
            None,
        ));

        let props = get_json(state.clone(), "/props").await;
        assert_eq!(props["loaded"], false);
        assert!(props["model_path"].is_null());
        assert_eq!(props["total_slots"].as_u64(), Some(1));
        assert_eq!(props["server_kind"], "newton");

        // An OpenAI client that checks one model gets the OpenAI answer, not a
        // 404 for a name Newton simply does not have.
        let missing = crate::app(state)
            .oneshot(
                Request::builder()
                    .uri("/v1/models/not-a-model")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(missing.status(), StatusCode::NOT_FOUND);
        let bytes = to_bytes(missing.into_body(), 1024 * 1024).await.unwrap();
        let body: Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(body["error"]["code"], "model_not_found");
    }

    /// A capped reading must not pass for a measurement. newtond applies the
    /// QA cap to what it plans against, and the hardware route says so, or a
    /// catalog page would render "256 MiB of 136.6 GB, this model is too
    /// large" as if the machine were full.
    #[tokio::test]
    async fn the_hardware_route_reports_the_free_memory_cap() {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/test-tmp");
        std::fs::create_dir_all(&dir).ok();
        let path = dir.join("newton-routes-cap.db");
        let build = |cap: Option<u64>| {
            let store = ModelStore::open(&path).unwrap();
            Arc::new(
                AppState::new(HardwareInfo::default(), BackendRegistry::new(), store, None)
                    .with_memory_cap_bytes(cap),
            )
        };

        let capped = get_json(build(Some(268_435_456)), "/v1/newton/hardware").await;
        assert_eq!(capped["memory_cap_bytes"].as_u64(), Some(268_435_456));
        assert!(
            capped["memory"]["total_bytes"].is_u64(),
            "the flat reading a client already reads stays flat: {capped}"
        );

        let real = get_json(build(None), "/v1/newton/hardware").await;
        assert!(
            real["memory_cap_bytes"].is_null(),
            "an uncapped reading says so: {real}"
        );
    }

    #[tokio::test]
    async fn variant_id_is_serialized_by_all_telemetry_endpoints() {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/test-tmp");
        std::fs::create_dir_all(&dir).unwrap();
        let unique = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let fixture = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../newton-models/tests/fixtures/tinymoe2m.F16.gguf");
        let variant_path = dir.join(format!("newton-routes-variant-{unique}.gguf"));
        std::fs::copy(&fixture, &variant_path).unwrap();
        std::fs::OpenOptions::new()
            .append(true)
            .open(&variant_path)
            .unwrap()
            .write_all(b"variant")
            .unwrap();
        let db_path = dir.join(format!("newton-routes-variant-{unique}.db"));

        let store = ModelStore::open(&db_path).unwrap();
        let record = store.import_gguf(&fixture).unwrap();
        let variant = store
            .register_variant(record.id, &variant_path, &ModelVariant::Abliterated)
            .unwrap();
        let artifact = variant.artifact.as_ref().unwrap();
        let variant_outcome = store
            .start_plan_outcome(&PlanOutcomeStart {
                plan_signature: "mock:model1:ctx4096".into(),
                model_id: Some(record.id),
                variant_id: Some(variant.id.clone()),
                stage: OutcomeStage::Verification,
                artifact_id: Some(artifact.id.clone()),
                expected_sha256: Some(artifact.sha256.clone()),
                moe_plan_id: None,
                moe_cap_reason: None,
                started_at: 100,
            })
            .unwrap();
        let model_only_outcome = store
            .start_plan_outcome(&PlanOutcomeStart {
                plan_signature: "legacy:model1:ctx4096".into(),
                model_id: Some(record.id),
                variant_id: None,
                stage: OutcomeStage::Verification,
                artifact_id: None,
                expected_sha256: None,
                moe_plan_id: None,
                moe_cap_reason: None,
                started_at: 101,
            })
            .unwrap();
        store
            .record_moe_plan(&MoePlanInput {
                model_id: record.id,
                variant_id: Some(variant.id.clone()),
                artifact_id: artifact.id.clone(),
                backend: "mock".into(),
                mode: "disabled".into(),
                approved_vram_bytes: 0,
                budget_vram_bytes: 0,
                budget_ram_bytes: 0,
                cap: "backend_unsupported".into(),
                sent_to_backend: false,
                enforcement: "none".into(),
                ledger_expert_cache_bytes: 0,
                reasons: vec!["test".into()],
            })
            .unwrap();
        store
            .record_restore_event(&RestoreEventInput {
                old_artifact_id: artifact.id.clone(),
                model_id: record.id,
                variant_id: Some(variant.id.clone()),
                expected_sha256: artifact.sha256.clone(),
                actual_sha256: None,
                ledger_state: "empty".into(),
                reason: "test".into(),
            })
            .unwrap();

        let state = Arc::new(AppState::new(
            HardwareInfo::default(),
            BackendRegistry::new(),
            store,
            None,
        ));

        let outcomes = get_json(state.clone(), "/v1/newton/plan-outcomes").await;
        let variant_json = outcomes
            .as_array()
            .unwrap()
            .iter()
            .find(|outcome| outcome["id"].as_i64() == Some(variant_outcome))
            .unwrap();
        assert_eq!(variant_json["model_id"].as_i64(), Some(record.id));
        assert_eq!(
            variant_json["variant_id"].as_str(),
            Some(variant.id.as_str())
        );
        assert_eq!(
            variant_json["artifact_id"].as_str(),
            Some(artifact.id.as_str())
        );

        let model_only_json = outcomes
            .as_array()
            .unwrap()
            .iter()
            .find(|outcome| outcome["id"].as_i64() == Some(model_only_outcome))
            .unwrap();
        assert_eq!(model_only_json["model_id"].as_i64(), Some(record.id));
        assert!(
            model_only_json.get("variant_id").is_some(),
            "the field must be present for old readers"
        );
        assert!(
            model_only_json["variant_id"].is_null(),
            "a model-only row serializes a null variant, not an omitted field"
        );

        let plans = get_json(state.clone(), "/v1/newton/moe/plans").await;
        assert_eq!(plans[0]["model_id"].as_i64(), Some(record.id));
        assert_eq!(plans[0]["variant_id"].as_str(), Some(variant.id.as_str()));
        assert_eq!(plans[0]["artifact_id"].as_str(), Some(artifact.id.as_str()));

        let events = get_json(state.clone(), "/v1/newton/restore-events").await;
        assert_eq!(events[0]["model_id"].as_i64(), Some(record.id));
        assert_eq!(events[0]["variant_id"].as_str(), Some(variant.id.as_str()));

        drop(state);
        let _ = std::fs::remove_file(variant_path);
        let _ = std::fs::remove_file(&db_path);
        let _ = std::fs::remove_file(format!("{}-wal", db_path.display()));
        let _ = std::fs::remove_file(format!("{}-shm", db_path.display()));
    }

    #[tokio::test]
    async fn load_rejects_old_abliterated_profile_without_variant() {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/test-tmp");
        std::fs::create_dir_all(&dir).unwrap();
        let unique = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let fixture = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../newton-models/tests/fixtures/tinymoe2m.F16.gguf");
        let variant_path = dir.join(format!("newton-routes-legacy-variant-{unique}.gguf"));
        std::fs::copy(&fixture, &variant_path).unwrap();
        std::fs::OpenOptions::new()
            .append(true)
            .open(&variant_path)
            .unwrap()
            .write_all(b"legacy variant")
            .unwrap();
        let db_path = dir.join(format!("newton-routes-legacy-{unique}.db"));

        let store = ModelStore::open(&db_path).unwrap();
        let record = store.import_gguf(&fixture).unwrap();
        let variant = store
            .register_variant(record.id, &variant_path, &ModelVariant::Abliterated)
            .unwrap();
        let profile = ModelProfile {
            id: "legacy-abliterated".into(),
            name: "Legacy Abliterated".into(),
            model_id: record.id,
            variant_id: Some(variant.id.clone()),
            variant: ModelVariant::Abliterated,
            system_prompt: String::new(),
            generation: Default::default(),
            runtime: Default::default(),
            metadata: Default::default(),
            tool_permissions: Vec::new(),
            refusal_policy: RefusalPolicy::Abliterated,
        };
        store.upsert_profile(&profile).unwrap();
        let connection = rusqlite::Connection::open(&db_path).unwrap();
        connection
            .execute(
                "UPDATE profiles SET variant_id = NULL WHERE id = ?1",
                rusqlite::params![profile.id.as_str()],
            )
            .unwrap();
        drop(connection);

        let state = Arc::new(AppState::new(
            HardwareInfo::default(),
            BackendRegistry::new(),
            store,
            None,
        ));
        let response = crate::app(state)
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/newton/load")
                    .header("content-type", "application/json")
                    .body(Body::from(
                        json!({
                            "model_id": record.id,
                            "profile_id": "legacy-abliterated"
                        })
                        .to_string(),
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
        let bytes = to_bytes(response.into_body(), 1024 * 1024).await.unwrap();
        let body = String::from_utf8_lossy(&bytes);
        assert!(
            body.contains("must name a registered variant"),
            "unexpected body: {body}"
        );

        let _ = std::fs::remove_file(&variant_path);
        let _ = std::fs::remove_file(&db_path);
        let _ = std::fs::remove_file(format!("{}-wal", db_path.display()));
        let _ = std::fs::remove_file(format!("{}-shm", db_path.display()));
    }

    #[cfg(windows)]
    fn spawn_test_child() -> std::process::Child {
        std::process::Command::new("powershell.exe")
            .args(["-NoProfile", "-Command", "Start-Sleep -Seconds 30"])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .unwrap()
    }

    #[cfg(windows)]
    fn voice_gate_lock() -> std::sync::MutexGuard<'static, ()> {
        static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
        LOCK.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    #[cfg(windows)]
    fn listen_temp_files() -> Vec<String> {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data/voice/tmp");
        let entries = match std::fs::read_dir(dir) {
            Ok(entries) => entries,
            Err(_) => return Vec::new(),
        };
        let mut names: Vec<String> = entries
            .map(|entry| entry.unwrap().file_name().to_string_lossy().into_owned())
            .collect();
        names.sort();
        names
    }

    #[cfg(windows)]
    #[test]
    fn listener_stop_takes_the_child_and_removes_temp_files() {
        let _serial = voice_gate_lock();
        stop_voice();
        let generation = begin_voice_listen();
        let before = listen_temp_files();

        let stopper = std::thread::spawn(|| {
            std::thread::sleep(std::time::Duration::from_millis(300));
            stop_listen();
        });
        let result = run_listen_command(generation, powershell("Start-Sleep -Seconds 30"));
        stopper.join().unwrap();

        assert!(matches!(result, Err(VoiceRunError::Canceled)));
        {
            let gate = listen_gate()
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            assert!(gate.child.is_none(), "the stop must take the child handle");
            assert!(gate.is_canceled(generation), "the stop must cancel the run");
        }
        assert_eq!(listen_temp_files(), before, "temp files must be removed");
    }

    #[cfg(windows)]
    #[tokio::test]
    async fn late_listen_after_stop_returns_canceled_without_starting() {
        let _serial = voice_gate_lock();
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/test-tmp");
        std::fs::create_dir_all(&dir).unwrap();
        let unique = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let db_path = dir.join(format!("newton-routes-late-listen-{unique}.db"));
        let store = ModelStore::open(&db_path).unwrap();
        let state = Arc::new(AppState::new(
            HardwareInfo::default(),
            BackendRegistry::new(),
            store,
            None,
        ));

        // The stop carries the token of a listen the app already aborted.
        let stopped = crate::app(state.clone())
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/newton/voice/stop")
                    .header("content-type", "application/json")
                    .body(Body::from(
                        json!({ "listen_token": "late-listen-token" }).to_string(),
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(stopped.status(), StatusCode::OK);

        let generation_before = {
            let gate = listen_gate()
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            gate.generation
        };
        // The same listen request reaches the server after the stop.
        let late = crate::app(state)
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/newton/voice/listen")
                    .header("content-type", "application/json")
                    .body(Body::from(
                        json!({ "token": "late-listen-token" }).to_string(),
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(late.status(), StatusCode::OK);
        let bytes = to_bytes(late.into_body(), 1024 * 1024).await.unwrap();
        let body: Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(body["canceled"], true, "unexpected body: {body}");
        assert_eq!(body["engine"], "stopped");
        assert_eq!(body["text"], "");

        let generation_after = {
            let gate = listen_gate()
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            gate.generation
        };
        assert_eq!(
            generation_after, generation_before,
            "a late listen must not start the recorder"
        );

        let _ = std::fs::remove_file(&db_path);
        let _ = std::fs::remove_file(format!("{}-wal", db_path.display()));
        let _ = std::fs::remove_file(format!("{}-shm", db_path.display()));
    }

    #[cfg(windows)]
    #[test]
    fn speech_stop_during_startup_rejects_late_process() {
        let mut state = ChildGate::default();
        let (generation, old_child) = state.begin();
        assert!(old_child.is_none());

        // Stop arrives before the new speech process is registered.
        let (_, stopped_child) = state.cancel();
        assert!(stopped_child.is_none());
        assert!(state.is_canceled(generation));

        let late = state.register(generation, spawn_test_child());
        assert!(late.is_err());
        if let Err(mut child) = late {
            let _ = child.kill();
            let _ = child.wait();
        }
    }

    #[tokio::test]
    async fn voice_routes_report_status_validate_text_and_stop() {
        #[cfg(windows)]
        let _serial = voice_gate_lock();
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/test-tmp");
        std::fs::create_dir_all(&dir).unwrap();
        let unique = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let db_path = dir.join(format!("newton-routes-voice-{unique}.db"));
        let store = ModelStore::open(&db_path).unwrap();
        let state = Arc::new(AppState::new(
            HardwareInfo::default(),
            BackendRegistry::new(),
            store,
            None,
        ));

        let response = crate::app(state.clone())
            .oneshot(
                Request::builder()
                    .uri("/v1/newton/voice/status")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let bytes = to_bytes(response.into_body(), 1024 * 1024).await.unwrap();
        let status: Value = serde_json::from_slice(&bytes).unwrap();
        assert!(status.get("ok").is_some(), "unexpected status: {status}");
        if cfg!(windows) {
            assert!(
                status.get("packages").is_some() || status.get("error").is_some(),
                "status must explain the fallback: {status}"
            );
            if status.get("packages").is_some() {
                assert!(
                    status.get("import_errors").is_some(),
                    "status must include import errors: {status}"
                );
            }
        }

        let response = crate::app(state.clone())
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/newton/voice/speak")
                    .header("content-type", "application/json")
                    .body(Body::from(json!({ "text": "   " }).to_string()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::BAD_REQUEST);

        let response = crate::app(state)
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/newton/voice/stop")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let bytes = to_bytes(response.into_body(), 1024 * 1024).await.unwrap();
        let body: Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(body["stopped"], true);

        let _ = std::fs::remove_file(&db_path);
        let _ = std::fs::remove_file(format!("{}-wal", db_path.display()));
        let _ = std::fs::remove_file(format!("{}-shm", db_path.display()));
    }
}

async fn record_moe_route(
    State(state): State<Arc<AppState>>,
    Json(body): Json<MoeRouteRequest>,
) -> Result<Json<Value>, ApiError> {
    if body.experts.is_empty() {
        return Err(ApiError::bad_request("experts must not be empty"));
    }
    if body.experts.len() > 1024 {
        return Err(ApiError::bad_request(
            "one route must not contain more than 1024 experts",
        ));
    }
    let record = state.models.get(body.model_id)?;
    let artifact_sha256 = match body.variant_id.as_deref() {
        Some(variant_id) => {
            let variant = state.models.variant(variant_id)?;
            let artifact = variant.artifact.ok_or_else(|| {
                ApiError::conflict(format!(
                    "variant '{variant_id}' has no registered artifact"
                ))
            })?;
            let expected_model = format!("model_{}", body.model_id);
            if artifact.logical_model_id.as_deref() != Some(expected_model.as_str()) {
                return Err(ApiError::conflict(format!(
                    "variant '{variant_id}' belongs to another model"
                )));
            }
            artifact.sha256
        }
        None => record.sha256.clone(),
    };
    if artifact_sha256.is_empty() {
        return Err(ApiError::bad_request(
            "the model has no registered artifact hash",
        ));
    }
    let expert_count = record.expert_count.ok_or_else(|| {
        ApiError::bad_request("the model has no expert metadata; manual routes are not valid")
    })?;
    if body.experts.iter().any(|expert| *expert >= expert_count) {
        return Err(ApiError::bad_request(format!(
            "expert index must be below {expert_count}"
        )));
    }
    let layer_count = record.moe_layer_count.ok_or_else(|| {
        ApiError::bad_request("the model has no MoE layer metadata; manual routes are not valid")
    })?;
    if body.layer >= layer_count {
        return Err(ApiError::bad_request(format!(
            "layer must be below {layer_count}"
        )));
    }
    state.record_expert_route(&artifact_sha256, body.layer, &body.experts);
    Ok(Json(json!({
        "recorded": body.experts.len(),
        "artifact_sha256": artifact_sha256,
    })))
}

#[cfg(test)]
mod hub_tests {
    use super::{is_split_gguf, preferred_gguf_rank, rank_gguf_candidates, valid_hub_repo};

    fn paths(files: &[(&str, u64)]) -> Vec<(String, u64)> {
        files
            .iter()
            .map(|(path, size)| ((*path).to_string(), *size))
            .collect()
    }

    #[test]
    fn hub_repo_validation_accepts_owner_and_name_only() {
        for repo in [
            "barozp/Nanbeige4.3-3B-Uncensored-GGUF",
            "unsloth/Qwen3-GGUF",
            "a_b/c-d.e",
        ] {
            assert!(valid_hub_repo(repo), "expected valid: {repo}");
        }
        for repo in [
            "",
            "owner",
            "owner/",
            "/repo",
            "owner/repo/extra",
            "../repo",
            "owner/..",
            "owner/re po",
            "owner/repo?x=1",
            r"owner\repo",
        ] {
            assert!(!valid_hub_repo(repo), "expected invalid: {repo}");
        }
    }

    #[test]
    fn gguf_rank_prefers_q4_k_m_over_q8() {
        let q4 = preferred_gguf_rank("model-Q4_K_M.gguf").expect("q4 rank");
        let q4s = preferred_gguf_rank("model-Q4_K_S.gguf").expect("q4s rank");
        let q8 = preferred_gguf_rank("model-Q8_0.gguf").expect("q8 rank");
        assert_eq!(q4, 0);
        assert!(q4 < q4s);
        assert!(q4s < q8);
        assert!(preferred_gguf_rank("model.gguf").is_some());
        assert!(preferred_gguf_rank("model.safetensors").is_none());
    }

    #[test]
    fn gguf_rank_rejects_mmproj_and_split_files() {
        for path in [
            "mmproj-model-f16.gguf",
            "sub/mmproj-model-f16.gguf",
            "model-00001-of-00002.gguf",
            "sub/model-00002-of-00003.gguf",
        ] {
            assert!(preferred_gguf_rank(path).is_none(), "must skip {path}");
        }
        assert!(is_split_gguf("model-00001-of-00002.gguf"));
        assert!(is_split_gguf("sub/model-00002-of-00003.gguf"));
        assert!(!is_split_gguf("model-00001.gguf"));
        assert!(!is_split_gguf("model-00001-of-2.gguf"));
    }

    #[test]
    fn gguf_picker_skips_mmproj_and_split_and_prefers_q4_k_m() {
        let ranked = rank_gguf_candidates(paths(&[
            ("mmproj-model-f16.gguf", 10),
            ("model-Q8_0.gguf", 900),
            ("model-Q4_K_M-00001-of-00002.gguf", 500),
            ("model-Q4_K_M.gguf", 700),
            ("model-Q4_K_S.gguf", 600),
            ("README.md", 1),
        ]));
        assert_eq!(
            ranked.first().map(|(_, path, _)| path.as_str()),
            Some("model-Q4_K_M.gguf")
        );
        assert_eq!(ranked.len(), 3);
        assert!(ranked
            .iter()
            .all(|(_, path, _)| !path.contains("mmproj") && !path.contains("-of-")));
        assert_eq!(
            ranked
                .iter()
                .map(|(_, path, _)| path.as_str())
                .collect::<Vec<_>>(),
            vec![
                "model-Q4_K_M.gguf",
                "model-Q4_K_S.gguf",
                "model-Q8_0.gguf"
            ]
        );
    }

    #[test]
    fn gguf_picker_is_empty_without_a_usable_file() {
        let ranked = rank_gguf_candidates(paths(&[
            ("mmproj-model-f16.gguf", 10),
            ("model-00001-of-00002.gguf", 20),
            ("README.md", 1),
        ]));
        assert!(ranked.is_empty());
    }
}
