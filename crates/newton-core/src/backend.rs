use std::collections::BTreeMap;

use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

use crate::capabilities::{BackendCapabilities, ModelFormat};
use crate::error::{BackendError, Result};
use crate::hardware::HardwareInfo;
use crate::registry::RuntimeResourceDelta;
use crate::scheduler::{ExpertRoutingPolicy, KvOffload};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Role {
    System,
    User,
    Assistant,
    /// A tool result, matched to its call by `ChatMessage::tool_call_id`.
    Tool,
}

fn empty_on_null<'de, D>(deserializer: D) -> std::result::Result<String, D::Error>
where
    D: serde::Deserializer<'de>,
{
    Ok(Option::<String>::deserialize(deserializer)?.unwrap_or_default())
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ChatMessage {
    pub role: Role,
    /// A client may send `null` here, as OpenAI does on an assistant message
    /// that carries tool calls. Read that as empty text.
    #[serde(default, deserialize_with = "empty_on_null")]
    pub content: String,
    /// Set on a `tool` message: the call this result answers.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
    /// Set on an assistant message: the calls the model asked for. The client
    /// sends them back so the engine can match them to the results.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Value>,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum KvCacheType {
    #[default]
    F16,
    Q8_0,
    Q4_0,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelLoadConfig {
    pub model_path: String,
    /// Optional expected SHA-256. A backend that supports verification must
    /// check it before it loads the file.
    #[serde(default)]
    pub expected_sha256: Option<String>,
    pub format: ModelFormat,
    /// 0 = CPU only, `None` = let the backend choose.
    pub gpu_layers: Option<u32>,
    pub context_length: Option<u32>,
    pub threads: Option<u32>,
    pub kv_cache_type: Option<KvCacheType>,
    /// Expert-weight routing the load asked for. Admission has already
    /// checked it against `ple_routing`; the backend still validates.
    #[serde(default)]
    pub expert_routing: Option<ExpertRoutingPolicy>,
    /// Cold KV offload the load asked for. Admission has already checked it
    /// against `kv_offload`; the backend still validates and reports the
    /// split it actually made.
    #[serde(default)]
    pub kv_offload: Option<KvOffload>,
    /// Backend-specific flags. Capability negotiation still applies.
    #[serde(default)]
    pub extra: BTreeMap<String, serde_json::Value>,
    /// Cancels a load that has not finished. A backend that spawns a process
    /// must stop that process tree before it returns. It is not serialized.
    #[serde(skip)]
    pub cancel: Option<CancellationToken>,
}

impl Default for ModelLoadConfig {
    fn default() -> Self {
        Self {
            model_path: String::new(),
            expected_sha256: None,
            format: ModelFormat::Gguf,
            gpu_layers: None,
            context_length: None,
            threads: None,
            kv_cache_type: None,
            expert_routing: None,
            kv_offload: None,
            extra: BTreeMap::new(),
            cancel: None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelHandle {
    pub id: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GenerationRequest {
    pub messages: Vec<ChatMessage>,
    pub max_tokens: u32,
    pub temperature: f32,
    pub top_p: f32,
    #[serde(default)]
    pub stop: Vec<String>,
    #[serde(default)]
    pub seed: Option<u64>,
    /// Tool schemas for this call. Newton passes them through as they are.
    #[serde(default)]
    pub tools: Vec<Value>,
    /// OpenAI `tool_choice`, passed through as it is.
    #[serde(default)]
    pub tool_choice: Option<Value>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FinishReason {
    Stop,
    Length,
    Cancelled,
}

/// A backend's own draft counters, straight from the engine. The acceptance
/// rate is derived at the row, never trusted from the backend, and a missing
/// counter is `None`, never zero.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct DraftCounters {
    /// Draft tokens the mechanism offered (the engine's `drafts` count).
    pub offered: u64,
    /// Draft tokens the target accepted (the engine's `drafts right` count).
    pub accepted: u64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum GenerationEvent {
    Started {
        request_id: String,
    },
    Token {
        request_id: String,
        text: String,
        index: u32,
    },
    Finished {
        request_id: String,
        finish_reason: FinishReason,
        /// `None` means the backend did not report a count. Zero is a valid
        /// count only for an empty prompt.
        prompt_tokens: Option<u32>,
        completion_tokens: u32,
        /// How many of the prompt tokens the backend served from its slot
        /// cache. `None` means the backend does not report it. Zero with a
        /// prompt means every token was prefilled fresh, which is where a
        /// slow first token comes from.
        prompt_tokens_cached: Option<u32>,
        /// The backend's own draft counters, when it drafted. `None` means the
        /// backend did not report them; the row stays null, never zero. Only
        /// counted when the backend declares `reports_draft_counters`.
        draft_counters: Option<DraftCounters>,
    },
    Error {
        request_id: String,
        error: BackendError,
    },
    /// One tool call the model asked for, complete. A streaming client gets it
    /// as a `tool_calls` delta, a normal client in `message.tool_calls`. Calls
    /// arrive in reply order, so the API numbers them as it sends them.
    ToolCall {
        request_id: String,
        call: Value,
    },
}

impl GenerationEvent {
    pub fn request_id(&self) -> &str {
        match self {
            Self::Started { request_id }
            | Self::Token { request_id, .. }
            | Self::Finished { request_id, .. }
            | Self::ToolCall { request_id, .. }
            | Self::Error { request_id, .. } => request_id,
        }
    }
}

/// A live token stream. Dropping the stream cancels the generation.
#[derive(Debug)]
pub struct GenerationStream {
    request_id: String,
    receiver: mpsc::Receiver<GenerationEvent>,
    cancel: CancellationToken,
}

impl GenerationStream {
    pub fn new(
        request_id: String,
        receiver: mpsc::Receiver<GenerationEvent>,
        cancel: CancellationToken,
    ) -> Self {
        Self {
            request_id,
            receiver,
            cancel,
        }
    }

    pub fn request_id(&self) -> &str {
        &self.request_id
    }

    pub async fn recv(&mut self) -> Option<GenerationEvent> {
        self.receiver.recv().await
    }

    pub fn cancel(&self) {
        self.cancel.cancel();
    }
}

impl Drop for GenerationStream {
    fn drop(&mut self) {
        self.cancel.cancel();
    }
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct BackendMetrics {
    pub models_loaded: u64,
    pub requests_total: u64,
    pub tokens_total: u64,
    pub last_tokens_per_sec: Option<f64>,
    pub vram_used_bytes: Option<u64>,
}

/// The replaceable inference backend contract.
///
/// Implementations must be safe to call from several tasks. `generate` returns
/// before the first token; the caller reads tokens from [`GenerationStream`].
#[async_trait]
pub trait InferenceBackend: Send + Sync {
    fn name(&self) -> &str;
    fn capabilities(&self) -> BackendCapabilities;
    fn metrics(&self) -> BackendMetrics;

    async fn detect_hardware(&self) -> Result<HardwareInfo>;
    async fn load_model(&self, config: ModelLoadConfig) -> Result<ModelHandle>;

    /// Load the draft artifact for speculative decoding. The default rejects
    /// it: a backend that does not declare `speculative_decoding` is never
    /// asked, and a backend that does must override this.
    async fn load_draft_model(&self, _config: ModelLoadConfig) -> Result<ModelHandle> {
        Err(BackendError::new(
            "speculative_unsupported",
            "the backend cannot load a draft model",
        ))
    }

    async fn generate(
        &self,
        handle: &ModelHandle,
        request: GenerationRequest,
        cancel: CancellationToken,
    ) -> Result<GenerationStream>;
    async fn unload_model(&self, handle: ModelHandle) -> Result<()>;

    /// Stop the backend process tree after a cancellation timeout. Newton
    /// reports `off` only when `process_alive` is false afterwards. A backend
    /// with no child process keeps the default no-op.
    async fn force_stop(&self) -> Result<()> {
        Ok(())
    }

    /// The exact token count the backend's tokenizer gives for these
    /// messages, when the backend can count them without a generation. The
    /// characters-over-three estimate overcounts by a third or more, and a
    /// context decision made on it rejects prompts that would fit. `None`
    /// means the backend cannot count; the caller keeps its estimate.
    async fn count_prompt_tokens(&self, messages: &[ChatMessage]) -> Option<u32> {
        let _ = messages;
        None
    }

    /// True while a backend process that owns model memory is still alive.
    fn process_alive(&self) -> bool {
        false
    }

    /// True only when the backend process that served the loaded model has
    /// exited. A backend with no child process keeps the default, so a
    /// watchdog never drops a model that is still usable.
    async fn process_exited(&self) -> bool {
        false
    }

    /// The last lines the backend process wrote to stderr, when the backend
    /// keeps them. A process that died after a successful load explains
    /// itself only through this, so the watchdog logs it.
    fn last_stderr(&self) -> Option<String> {
        None
    }

    /// Optional measured delta from the last run. A backend that cannot measure
    /// returns `None`; Newton must not invent the values.
    fn take_resource_delta(&self) -> Option<RuntimeResourceDelta> {
        None
    }

    /// The SHA-256 the backend verified for the loaded artifact, if it can
    /// report one. Newton compares this with the registry value; it never
    /// trusts it on its own.
    fn loaded_artifact_sha256(&self) -> Option<String> {
        None
    }
}
