use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
use newton_core::{
    Accelerator, BackendCapabilities, BackendError, BackendMetrics, ChatMessage, FinishReason,
    GenerationEvent, GenerationRequest, GenerationStream, HardwareInfo, InferenceBackend,
    MemoryPlacement, ModelFormat, ModelHandle, ModelLoadConfig, Result, Role,
};
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

use crate::mock_moe::{MockBackendConfig, MockMoeBackend, MockMoeError, MockMoeRun, MockRunContext};

#[derive(Default)]
struct Stats {
    loaded: AtomicU64,
    requests: AtomicU64,
    tokens: AtomicU64,
}

/// A deterministic backend for tests, demos and API work without a real
/// model. It echoes the last user message one word at a time.
pub struct MockBackend {
    next: AtomicU64,
    stats: Arc<Stats>,
    moe: MockMoeBackend,
}

impl Default for MockBackend {
    fn default() -> Self {
        Self::new()
    }
}

impl MockBackend {
    pub fn new() -> Self {
        Self::with_config(MockBackendConfig::default())
    }

    pub fn with_config(config: MockBackendConfig) -> Self {
        Self {
            next: AtomicU64::new(1),
            stats: Arc::new(Stats::default()),
            moe: MockMoeBackend::new(config),
        }
    }

    pub fn execute_moe(
        &self,
        plan: &newton_moe::ExpertCachePlan,
        policy: &newton_moe::ExpertCacheBudgetPolicy,
        approved_vram_bytes: u64,
        context: &MockRunContext,
    ) -> std::result::Result<MockMoeRun, MockMoeError> {
        self.moe
            .execute(plan, policy, approved_vram_bytes, context)
    }
}

#[async_trait]
impl InferenceBackend for MockBackend {
    fn name(&self) -> &str {
        "mock"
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
            // The mock drafts nothing, so a no-draft request is trivially
            // honored and there are no counters to report.
            spec_disabled_honored: true,
            reports_draft_counters: false,
            ..Default::default()
        }
    }

    fn metrics(&self) -> BackendMetrics {
        BackendMetrics {
            models_loaded: self.stats.loaded.load(Ordering::SeqCst),
            requests_total: self.stats.requests.load(Ordering::SeqCst),
            tokens_total: self.stats.tokens.load(Ordering::SeqCst),
            last_tokens_per_sec: None,
            vram_used_bytes: None,
        }
    }

    async fn detect_hardware(&self) -> Result<HardwareInfo> {
        Ok(HardwareInfo {
            os: "mock".into(),
            ..Default::default()
        })
    }

    async fn load_model(&self, config: ModelLoadConfig) -> Result<ModelHandle> {
        if config.model_path.trim().is_empty() {
            return Err(BackendError::new("bad_request", "model_path is empty"));
        }
        if !self.capabilities().supports_format(config.format) {
            return Err(BackendError::new(
                "bad_request",
                format!("mock backend cannot load {:?}", config.format),
            ));
        }
        self.stats.loaded.fetch_add(1, Ordering::SeqCst);
        Ok(ModelHandle {
            id: format!("mock-{}", self.next.fetch_add(1, Ordering::SeqCst)),
        })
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

        let request_id = format!("mock-gen-{}", self.next.fetch_add(1, Ordering::SeqCst));
        self.stats.requests.fetch_add(1, Ordering::SeqCst);
        let (sender, receiver) = mpsc::channel::<GenerationEvent>(64);
        let stats = self.stats.clone();
        let cancel_for_task = cancel.clone();
        let prompt = last_user_message(&request.messages);
        let max_tokens = request.max_tokens.clamp(1, 4096);
        let stream_request_id = request_id.clone();

        tokio::spawn(async move {
            let _ = sender
                .send(GenerationEvent::Started {
                    request_id: request_id.clone(),
                })
                .await;

            let mut pieces: Vec<String> = prompt
                .split_inclusive(char::is_whitespace)
                .map(str::to_string)
                .collect();
            if pieces.is_empty() {
                pieces.push("Hello".to_string());
            }

            let mut produced = 0u32;
            let mut cancelled = false;
            for (index, piece) in pieces.iter().take(max_tokens as usize).enumerate() {
                tokio::select! {
                    _ = tokio::time::sleep(Duration::from_millis(15)) => {}
                    _ = cancel_for_task.cancelled() => {
                        cancelled = true;
                        break;
                    }
                }
                let event = GenerationEvent::Token {
                    request_id: request_id.clone(),
                    text: piece.clone(),
                    index: index as u32,
                };
                if sender.send(event).await.is_err() {
                    return;
                }
                stats.tokens.fetch_add(1, Ordering::SeqCst);
                produced += 1;
            }

            if cancel_for_task.is_cancelled() {
                cancelled = true;
            }
            let finish_reason = if cancelled {
                FinishReason::Cancelled
            } else if produced >= max_tokens {
                FinishReason::Length
            } else {
                FinishReason::Stop
            };
            let _ = sender
                .send(GenerationEvent::Finished {
                    request_id,
                    finish_reason,
                    prompt_tokens: Some(prompt.split_whitespace().count() as u32),
                    completion_tokens: produced,
                    prompt_tokens_cached: None,
                    draft_counters: None,
                })
                .await;
        });

        Ok(GenerationStream::new(stream_request_id, receiver, cancel))
    }

    async fn unload_model(&self, _handle: ModelHandle) -> Result<()> {
        let _ = self
            .stats
            .loaded
            .fetch_update(Ordering::SeqCst, Ordering::SeqCst, |value| {
                Some(value.saturating_sub(1))
            });
        Ok(())
    }
}

fn last_user_message(messages: &[ChatMessage]) -> String {
    messages
        .iter()
        .rev()
        .find(|message| message.role == Role::User)
        .map(|message| message.content.clone())
        .unwrap_or_default()
}

#[cfg(test)]
mod tests {
    use super::*;
    use newton_core::KvCacheType;

    fn request() -> GenerationRequest {
        GenerationRequest {
            messages: vec![ChatMessage {
                role: Role::User,
                content: "hello mock world".into(),
                tool_call_id: None,
                tool_calls: None,
            }],
            max_tokens: 8,
            temperature: 0.0,
            top_p: 1.0,
            stop: vec![],
            seed: None,
            tools: Vec::new(),
            tool_choice: None,
        }
    }

    #[tokio::test]
    async fn streams_tokens_then_finishes() {
        let backend = MockBackend::new();
        let handle = backend
            .load_model(ModelLoadConfig {
                model_path: "mock.gguf".into(),
                kv_cache_type: Some(KvCacheType::F16),
                ..Default::default()
            })
            .await
            .unwrap();
        let mut stream = backend
            .generate(&handle, request(), CancellationToken::new())
            .await
            .unwrap();

        let mut text = String::new();
        let mut finished = false;
        while let Some(event) = stream.recv().await {
            match event {
                GenerationEvent::Token { text: token, .. } => text.push_str(&token),
                GenerationEvent::Finished { .. } => {
                    finished = true;
                    break;
                }
                GenerationEvent::Error { error, .. } => panic!("unexpected error: {error}"),
                GenerationEvent::Started { .. } | GenerationEvent::ToolCall { .. } => {}
            }
        }
        assert!(finished);
        assert!(text.contains("hello"));
        assert!(backend.metrics().tokens_total >= 3);
    }

    #[tokio::test]
    async fn cancel_stops_the_stream() {
        let backend = MockBackend::new();
        let handle = backend
            .load_model(ModelLoadConfig {
                model_path: "mock.gguf".into(),
                ..Default::default()
            })
            .await
            .unwrap();
        let cancel = CancellationToken::new();
        let mut stream = backend
            .generate(&handle, request(), cancel.clone())
            .await
            .unwrap();
        cancel.cancel();
        let mut finished = false;
        while let Some(event) = stream.recv().await {
            if let GenerationEvent::Finished { finish_reason, .. } = event {
                assert_eq!(finish_reason, FinishReason::Cancelled);
                finished = true;
                break;
            }
        }
        assert!(finished);
    }
}
