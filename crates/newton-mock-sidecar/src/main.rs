//! Reference sidecar. It speaks the Newton sidecar protocol and streams a fake
//! echo completion. Use it to test Newton Core without llama.cpp.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Duration;

use newton_core::protocol::{
    GenerateParams, HelloResult, SidecarEvent, PROTOCOL_VERSION,
};
use newton_core::{
    Accelerator, BackendCapabilities, BackendError, BackendMetrics, FinishReason, MemoryPlacement,
    ModelFormat, ModelLoadConfig, Role,
};
use serde_json::{json, Value};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader, BufWriter};
use tokio::sync::{mpsc, Mutex};
use tokio_util::sync::CancellationToken;

struct Server {
    out: mpsc::Sender<String>,
    handles: Mutex<HashMap<String, String>>,
    generations: Mutex<HashMap<String, CancellationToken>>,
    next: AtomicU64,
    requests: AtomicU64,
    tokens: Arc<AtomicU64>,
}

impl Server {
    async fn send(&self, value: Value) {
        let _ = self.out.send(value.to_string()).await;
    }

    async fn respond(&self, id: u64, result: Value) {
        self.send(json!({ "id": id, "result": result })).await;
    }

    async fn respond_error(&self, id: u64, error: BackendError) {
        self.send(json!({ "id": id, "error": error })).await;
    }

    async fn handle(&self, value: Value) {
        let id = value.get("id").and_then(Value::as_u64).unwrap_or(0);
        let method = value
            .get("method")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_string();
        let params = value.get("params").cloned().unwrap_or(Value::Null);

        match method.as_str() {
            "hello" => {
                let hello = HelloResult {
                    name: "newton-mock-sidecar".to_string(),
                    version: env!("CARGO_PKG_VERSION").to_string(),
                    protocol_version: PROTOCOL_VERSION,
                    capabilities: capabilities(),
                };
                self.respond(
                    id,
                    serde_json::to_value(hello).unwrap_or(Value::Null),
                )
                .await;
            }
            "capabilities" => {
                self.respond(id, serde_json::to_value(capabilities()).unwrap_or(Value::Null))
                    .await;
            }
            "hardware" => {
                self.respond(
                    id,
                    json!({
                        "cpu": {
                            "brand": "mock-cpu",
                            "logical_cores": 8,
                            "physical_cores": 4,
                            "arch": "x86_64"
                        },
                        "memory": {
                            "total_bytes": 17179869184u64,
                            "available_bytes": 8589934592u64
                        },
                        "gpus": [],
                        "disks": [],
                        "os": "mock"
                    }),
                )
                .await;
            }
            "load" => {
                let config: ModelLoadConfig = match serde_json::from_value(params) {
                    Ok(config) => config,
                    Err(error) => {
                        self.respond_error(
                            id,
                            BackendError::new("bad_request", format!("invalid load params: {error}")),
                        )
                        .await;
                        return;
                    }
                };
                if config.model_path.trim().is_empty() {
                    self.respond_error(
                        id,
                        BackendError::new("bad_request", "model_path is empty"),
                    )
                    .await;
                    return;
                }
                let handle = format!("mock-handle-{}", self.next.fetch_add(1, Ordering::SeqCst));
                self.handles
                    .lock()
                    .await
                    .insert(handle.clone(), config.model_path);
                self.respond(id, json!({ "handle": handle })).await;
            }
            "generate" => {
                let params: GenerateParams = match serde_json::from_value(params) {
                    Ok(params) => params,
                    Err(error) => {
                        self.respond_error(
                            id,
                            BackendError::new(
                                "bad_request",
                                format!("invalid generate params: {error}"),
                            ),
                        )
                        .await;
                        return;
                    }
                };
                if !self.handles.lock().await.contains_key(&params.handle) {
                    self.respond_error(
                        id,
                        BackendError::new("not_found", "unknown model handle"),
                    )
                    .await;
                    return;
                }

                let cancel = CancellationToken::new();
                self.generations
                    .lock()
                    .await
                    .insert(params.request_id.clone(), cancel.clone());
                self.requests.fetch_add(1, Ordering::SeqCst);
                let out = self.out.clone();
                let tokens = self.tokens.clone();
                tokio::spawn(run_generation(out, params, cancel, tokens));

                self.respond(id, json!({ "accepted": true })).await;
            }
            "cancel" => {
                let request_id = params
                    .get("request_id")
                    .and_then(Value::as_str)
                    .unwrap_or_default()
                    .to_string();
                if let Some(cancel) = self.generations.lock().await.remove(&request_id) {
                    cancel.cancel();
                }
                self.respond(id, json!({ "cancelled": true })).await;
            }
            "unload" => {
                let handle = params
                    .get("handle")
                    .and_then(Value::as_str)
                    .unwrap_or_default();
                self.handles.lock().await.remove(handle);
                self.respond(id, json!({ "unloaded": true })).await;
            }
            "metrics" => {
                let models_loaded = self.handles.lock().await.len() as u64;
                let metrics = BackendMetrics {
                    models_loaded,
                    requests_total: self.requests.load(Ordering::SeqCst),
                    tokens_total: self.tokens.load(Ordering::SeqCst),
                    last_tokens_per_sec: None,
                    vram_used_bytes: None,
                };
                self.respond(id, serde_json::to_value(metrics).unwrap_or(Value::Null))
                    .await;
            }
            "shutdown" => {
                self.respond(id, json!({ "ok": true })).await;
                tokio::time::sleep(Duration::from_millis(50)).await;
                std::process::exit(0);
            }
            other => {
                self.respond_error(
                    id,
                    BackendError::new("bad_request", format!("unknown method '{other}'")),
                )
                .await;
            }
        }
    }
}

fn capabilities() -> BackendCapabilities {
    BackendCapabilities {
        formats: vec![ModelFormat::Gguf],
        accelerators: vec![Accelerator::Cpu],
        gpu_layer_offload: false,
        cpu_offload: true,
        kv_cache_control: true,
        kv_cache_placement: vec![MemoryPlacement::Ram, MemoryPlacement::Disk],
        streaming_cancellation: true,
        mmap: true,
        ssd_streaming: true,
        max_context_length: Some(131_072),
        ..Default::default()
    }
}

async fn run_generation(
    out: mpsc::Sender<String>,
    params: GenerateParams,
    cancel: CancellationToken,
    tokens: Arc<AtomicU64>,
) {
    let request_id = params.request_id.clone();
    let _ = send_event(
        &out,
        SidecarEvent::Started {
            request_id: request_id.clone(),
        },
    )
    .await;

    let prompt = params
        .messages
        .iter()
        .rev()
        .find(|message| message.role == Role::User)
        .map(|message| message.content.clone())
        .unwrap_or_default();
    let mut pieces: Vec<String> = prompt
        .split_inclusive(char::is_whitespace)
        .map(str::to_string)
        .collect();
    if pieces.is_empty() {
        pieces.push("Hello".to_string());
    }
    let max_tokens = params.max_tokens.clamp(1, 4096) as usize;
    let mut produced = 0u32;
    let mut cancelled = false;

    for (index, piece) in pieces.into_iter().take(max_tokens).enumerate() {
        tokio::select! {
            _ = tokio::time::sleep(Duration::from_millis(15)) => {}
            _ = cancel.cancelled() => {
                cancelled = true;
                break;
            }
        }
        let event = SidecarEvent::Token {
            request_id: request_id.clone(),
            token: piece,
            index: index as u32,
        };
        if send_event(&out, event).await.is_err() {
            return;
        }
        tokens.fetch_add(1, Ordering::SeqCst);
        produced += 1;
    }

    let finish_reason = if cancelled || cancel.is_cancelled() {
        FinishReason::Cancelled
    } else if produced as usize >= max_tokens {
        FinishReason::Length
    } else {
        FinishReason::Stop
    };
    let _ = send_event(
        &out,
        SidecarEvent::Finished {
            request_id,
            finish_reason,
            prompt_tokens: prompt.split_whitespace().count() as u32,
            completion_tokens: produced,
            prompt_tokens_cached: None,
        },
    )
    .await;
}

async fn send_event(
    out: &mpsc::Sender<String>,
    event: SidecarEvent,
) -> std::result::Result<(), ()> {
    let line = serde_json::to_string(&event).map_err(|_| ())?;
    out.send(line).await.map_err(|_| ())
}

#[tokio::main]
async fn main() -> std::result::Result<(), Box<dyn std::error::Error>> {
    let (out, mut out_rx) = mpsc::channel::<String>(256);
    let writer = tokio::spawn(async move {
        let mut stdout = BufWriter::new(tokio::io::stdout());
        while let Some(line) = out_rx.recv().await {
            stdout.write_all(line.as_bytes()).await?;
            stdout.write_all(b"\n").await?;
            stdout.flush().await?;
        }
        Ok::<(), std::io::Error>(())
    });

    let server = Arc::new(Server {
        out,
        handles: Mutex::new(HashMap::new()),
        generations: Mutex::new(HashMap::new()),
        next: AtomicU64::new(1),
        requests: AtomicU64::new(0),
        tokens: Arc::new(AtomicU64::new(0)),
    });

    let mut lines = BufReader::new(tokio::io::stdin()).lines();
    while let Some(line) = lines.next_line().await? {
        if line.trim().is_empty() {
            continue;
        }
        match serde_json::from_str::<Value>(&line) {
            Ok(value) => server.handle(value).await,
            Err(error) => eprintln!("newton-mock-sidecar: invalid JSON: {error}"),
        }
    }

    for (_, cancel) in server.generations.lock().await.drain() {
        cancel.cancel();
    }
    drop(server);
    let _ = writer.await;
    Ok(())
}
