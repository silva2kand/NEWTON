//! Sidecar wire types. The transport is newline-delimited JSON over the
//! sidecar's stdin and stdout. See `protocol/PROTOCOL.md`.

use serde::{Deserialize, Serialize};

use crate::backend::{
    ChatMessage, FinishReason, GenerationEvent, GenerationRequest,
};
use crate::capabilities::BackendCapabilities;
use crate::error::BackendError;

pub const PROTOCOL_VERSION: u32 = 1;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HelloParams {
    pub protocol_version: u32,
    pub client: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HelloResult {
    pub name: String,
    pub version: String,
    pub protocol_version: u32,
    pub capabilities: BackendCapabilities,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LoadResult {
    pub handle: String,
    /// SHA-256 the sidecar verified for the loaded artifact. A sidecar that
    /// cannot hash the file omits this field; Newton then relies on its own
    /// check and does not claim that the backend confirmed the bytes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub artifact_sha256: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GenerateParams {
    pub request_id: String,
    pub handle: String,
    pub messages: Vec<ChatMessage>,
    pub max_tokens: u32,
    pub temperature: f32,
    pub top_p: f32,
    #[serde(default)]
    pub stop: Vec<String>,
    #[serde(default)]
    pub seed: Option<u64>,
    #[serde(default)]
    pub tools: Vec<serde_json::Value>,
    #[serde(default)]
    pub tool_choice: Option<serde_json::Value>,
}

impl GenerateParams {
    pub fn new(request_id: String, handle: String, request: GenerationRequest) -> Self {
        Self {
            request_id,
            handle,
            messages: request.messages,
            max_tokens: request.max_tokens,
            temperature: request.temperature,
            top_p: request.top_p,
            stop: request.stop,
            seed: request.seed,
            tools: request.tools,
            tool_choice: request.tool_choice,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GenerationAck {
    pub accepted: bool,
}

/// Events pushed by a sidecar while a generation request runs.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "event")]
pub enum SidecarEvent {
    #[serde(rename = "generation.started")]
    Started { request_id: String },
    #[serde(rename = "generation.token")]
    Token {
        request_id: String,
        token: String,
        #[serde(default)]
        index: u32,
    },
    #[serde(rename = "generation.finished")]
    Finished {
        request_id: String,
        finish_reason: FinishReason,
        #[serde(default)]
        prompt_tokens: u32,
        #[serde(default)]
        completion_tokens: u32,
        #[serde(default)]
        prompt_tokens_cached: Option<u32>,
    },
    #[serde(rename = "generation.error")]
    Error {
        request_id: String,
        error: BackendError,
    },
}

impl SidecarEvent {
    pub fn request_id(&self) -> &str {
        match self {
            Self::Started { request_id }
            | Self::Token { request_id, .. }
            | Self::Finished { request_id, .. }
            | Self::Error { request_id, .. } => request_id,
        }
    }

    pub fn into_generation_event(self) -> GenerationEvent {
        match self {
            Self::Started { request_id } => GenerationEvent::Started { request_id },
            Self::Token {
                request_id,
                token,
                index,
            } => GenerationEvent::Token {
                request_id,
                text: token,
                index,
            },
            Self::Finished {
                request_id,
                finish_reason,
                prompt_tokens,
                completion_tokens,
                prompt_tokens_cached,
            } => GenerationEvent::Finished {
                request_id,
                finish_reason,
                prompt_tokens: Some(prompt_tokens),
                completion_tokens,
                prompt_tokens_cached,
                draft_counters: None,
            },
            Self::Error { request_id, error } => GenerationEvent::Error { request_id, error },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn token_event_uses_dotted_name() {
        let event = SidecarEvent::Token {
            request_id: "r1".into(),
            token: "hello".into(),
            index: 0,
        };
        let value = serde_json::to_value(&event).unwrap();
        assert_eq!(value["event"], "generation.token");
        assert_eq!(value["token"], "hello");
    }

    #[test]
    fn load_result_without_hash_stays_compatible() {
        let result: LoadResult = serde_json::from_str(r#"{"handle":"m-1"}"#).unwrap();
        assert_eq!(result.handle, "m-1");
        assert_eq!(result.artifact_sha256, None);
    }

    #[test]
    fn finished_event_maps_to_generation_event() {
        let event: SidecarEvent = serde_json::from_str(
            r#"{"event":"generation.finished","request_id":"r1","finish_reason":"length","prompt_tokens":3,"completion_tokens":9}"#,
        )
        .unwrap();
        match event.into_generation_event() {
            GenerationEvent::Finished {
                finish_reason,
                completion_tokens,
                ..
            } => {
                assert_eq!(finish_reason, FinishReason::Length);
                assert_eq!(completion_tokens, 9);
            }
            other => panic!("unexpected event: {other:?}"),
        }
    }
}
