use std::collections::HashMap;
use std::path::PathBuf;
use std::process::Stdio;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, RwLock};
use std::time::Duration;

use async_trait::async_trait;
use newton_core::protocol::{
    GenerateParams, GenerationAck, HelloResult, LoadResult, SidecarEvent, PROTOCOL_VERSION,
};
use newton_core::{
    BackendCapabilities, BackendError, BackendMetrics, GenerationEvent, GenerationRequest,
    GenerationStream, HardwareInfo, InferenceBackend, ModelHandle, ModelLoadConfig, Result,
};
use serde_json::{json, Value};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::process::{Child, Command};
use tokio::sync::{mpsc, oneshot, Mutex};
use tokio::time::timeout;
use tokio_util::sync::CancellationToken;
use tracing::{debug, warn};

type PendingSender = oneshot::Sender<std::result::Result<Value, BackendError>>;

#[derive(Debug, Clone)]
pub struct SidecarCommand {
    pub program: PathBuf,
    pub args: Vec<String>,
    pub env: Vec<(String, String)>,
    pub cwd: Option<PathBuf>,
}

struct Inner {
    outbound: mpsc::Sender<String>,
    pending: Arc<Mutex<HashMap<u64, PendingSender>>>,
    active: Arc<Mutex<HashMap<String, mpsc::Sender<GenerationEvent>>>>,
    next_id: AtomicU64,
    metrics: Arc<RwLock<BackendMetrics>>,
}

/// Talks to an inference engine that runs in its own process.
///
/// A crash in the engine cannot take down Newton Core. The child is killed on
/// drop; call [`SidecarBackend::shutdown`] for a clean exit.
pub struct SidecarBackend {
    name: String,
    capabilities: RwLock<BackendCapabilities>,
    inner: Arc<Inner>,
    child: Mutex<Child>,
    /// Hash the sidecar reported for the last successful load, if any.
    loaded_sha256: Mutex<Option<String>>,
}

impl SidecarBackend {
    pub async fn spawn(
        name: impl Into<String>,
        command: SidecarCommand,
        handshake_timeout: Duration,
    ) -> Result<Self> {
        if command.program.as_os_str().is_empty() {
            return Err(BackendError::new(
                "spawn_failed",
                "sidecar program path is empty",
            ));
        }

        let mut process = Command::new(&command.program);
        process
            .args(&command.args)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .kill_on_drop(true);
        if let Some(cwd) = &command.cwd {
            process.current_dir(cwd);
        }
        for (key, value) in &command.env {
            process.env(key, value);
        }
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            process.as_std_mut().creation_flags(0x0800_0000);
        }

        let mut child = process.spawn().map_err(|error| {
            BackendError::new(
                "spawn_failed",
                format!(
                    "cannot start sidecar '{}': {error}",
                    command.program.display()
                ),
            )
        })?;
        let mut stdin = child
            .stdin
            .take()
            .ok_or_else(|| BackendError::new("spawn_failed", "sidecar stdin is unavailable"))?;
        let stdout = child
            .stdout
            .take()
            .ok_or_else(|| BackendError::new("spawn_failed", "sidecar stdout is unavailable"))?;
        let stderr = child
            .stderr
            .take()
            .ok_or_else(|| BackendError::new("spawn_failed", "sidecar stderr is unavailable"))?;

        let (outbound, mut outbound_rx) = mpsc::channel::<String>(64);
        tokio::spawn(async move {
            while let Some(line) = outbound_rx.recv().await {
                if stdin.write_all(line.as_bytes()).await.is_err() {
                    break;
                }
                if stdin.write_all(b"\n").await.is_err() {
                    break;
                }
                if stdin.flush().await.is_err() {
                    break;
                }
            }
            let _ = stdin.shutdown().await;
        });

        let pending: Arc<Mutex<HashMap<u64, PendingSender>>> =
            Arc::new(Mutex::new(HashMap::new()));
        let active: Arc<Mutex<HashMap<String, mpsc::Sender<GenerationEvent>>>> =
            Arc::new(Mutex::new(HashMap::new()));
        let metrics = Arc::new(RwLock::new(BackendMetrics::default()));

        let reader_pending = pending.clone();
        let reader_active = active.clone();
        let reader_metrics = metrics.clone();
        tokio::spawn(async move {
            let mut lines = BufReader::new(stdout).lines();
            loop {
                match lines.next_line().await {
                    Ok(Some(line)) => {
                        if line.trim().is_empty() {
                            continue;
                        }
                        if let Err(error) = dispatch_line(
                            &line,
                            &reader_pending,
                            &reader_active,
                            &reader_metrics,
                        )
                        .await
                        {
                            warn!(error = %error, "sidecar protocol error");
                        }
                    }
                    Ok(None) => {
                        debug!("sidecar stdout closed");
                        break;
                    }
                    Err(error) => {
                        warn!(error = %error, "sidecar stdout read failed");
                        break;
                    }
                }
            }
            fail_pending(&reader_pending).await;
            reader_active.lock().await.clear();
        });

        tokio::spawn(async move {
            let mut lines = BufReader::new(stderr).lines();
            while let Ok(Some(line)) = lines.next_line().await {
                debug!(target: "newton_sidecar", "{line}");
            }
        });

        let inner = Arc::new(Inner {
            outbound,
            pending,
            active,
            next_id: AtomicU64::new(1),
            metrics,
        });
        let backend = Self {
            name: name.into(),
            capabilities: RwLock::new(BackendCapabilities::default()),
            inner,
            child: Mutex::new(child),
            loaded_sha256: Mutex::new(None),
        };

        let hello_value = backend
            .request(
                "hello",
                json!({
                    "protocol_version": PROTOCOL_VERSION,
                    "client": format!("newton/{}", env!("CARGO_PKG_VERSION")),
                }),
                handshake_timeout,
            )
            .await?;
        let hello: HelloResult = serde_json::from_value(hello_value)
            .map_err(|error| BackendError::protocol(format!("invalid hello response: {error}")))?;
        if hello.protocol_version != PROTOCOL_VERSION {
            return Err(BackendError::new(
                "protocol_mismatch",
                format!(
                    "sidecar speaks protocol {}, Newton speaks {}",
                    hello.protocol_version, PROTOCOL_VERSION
                ),
            ));
        }
        debug!(
            sidecar = %hello.name,
            version = %hello.version,
            "sidecar handshake complete"
        );
        if let Ok(mut capabilities) = backend.capabilities.write() {
            *capabilities = hello.capabilities;
        }
        Ok(backend)
    }

    async fn request(&self, method: &str, params: Value, wait: Duration) -> Result<Value> {
        let id = self.inner.next_id.fetch_add(1, Ordering::SeqCst);
        let (sender, receiver) = oneshot::channel();
        self.inner.pending.lock().await.insert(id, sender);

        let payload = json!({
            "id": id,
            "method": method,
            "params": params,
        })
        .to_string();
        if self.inner.outbound.send(payload).await.is_err() {
            self.inner.pending.lock().await.remove(&id);
            return Err(BackendError::new(
                "backend_exited",
                "sidecar process is not accepting requests",
            ));
        }

        match timeout(wait, receiver).await {
            Ok(Ok(Ok(value))) => Ok(value),
            Ok(Ok(Err(error))) => Err(error),
            Ok(Err(_)) => Err(BackendError::new(
                "backend_exited",
                "sidecar dropped the request",
            )),
            Err(_) => {
                self.inner.pending.lock().await.remove(&id);
                Err(BackendError::timeout(format!(
                    "sidecar did not answer '{method}' in {} s",
                    wait.as_secs()
                )))
            }
        }
    }

    /// Ask the sidecar to exit, then kill it if it does not.
    pub async fn shutdown(&self) {
        let _ = self
            .request("shutdown", Value::Null, Duration::from_secs(2))
            .await;
        let mut child = self.child.lock().await;
        let _ = child.kill().await;
        let _ = child.wait().await;
    }
}

#[async_trait]
impl InferenceBackend for SidecarBackend {
    fn name(&self) -> &str {
        &self.name
    }

    fn capabilities(&self) -> BackendCapabilities {
        self.capabilities
            .read()
            .map(|capabilities| capabilities.clone())
            .unwrap_or_default()
    }

    fn metrics(&self) -> BackendMetrics {
        self.inner
            .metrics
            .read()
            .map(|metrics| metrics.clone())
            .unwrap_or_default()
    }

    async fn detect_hardware(&self) -> Result<HardwareInfo> {
        let value = self
            .request("hardware", Value::Null, Duration::from_secs(10))
            .await?;
        serde_json::from_value(value)
            .map_err(|error| BackendError::protocol(format!("invalid hardware response: {error}")))
    }

    async fn load_model(&self, config: ModelLoadConfig) -> Result<ModelHandle> {
        let expected = config.expected_sha256.clone();
        let params = serde_json::to_value(&config)
            .map_err(|error| BackendError::new("bad_request", error.to_string()))?;
        *self.loaded_sha256.lock().await = None;
        let value = self
            .request("load", params, Duration::from_secs(600))
            .await?;
        let result: LoadResult = serde_json::from_value(value)
            .map_err(|error| BackendError::protocol(format!("invalid load response: {error}")))?;

        // Compare only when both sides have a hash. A sidecar that cannot hash
        // the file reports nothing, and Newton does not claim it verified it.
        if let (Some(expected), Some(reported)) = (&expected, &result.artifact_sha256) {
            if expected != reported {
                let _ = self
                    .request(
                        "unload",
                        json!({ "handle": result.handle }),
                        Duration::from_secs(30),
                    )
                    .await;
                return Err(BackendError::new(
                    "artifact_mismatch",
                    "the sidecar loaded different bytes than the registry names",
                ));
            }
        }
        *self.loaded_sha256.lock().await = result.artifact_sha256;
        if let Ok(mut metrics) = self.inner.metrics.write() {
            metrics.models_loaded = metrics.models_loaded.saturating_add(1);
        }
        Ok(ModelHandle { id: result.handle })
    }

    async fn generate(
        &self,
        handle: &ModelHandle,
        request: GenerationRequest,
        cancel: CancellationToken,
    ) -> Result<GenerationStream> {
        let request_id = format!("gen-{}", self.inner.next_id.fetch_add(1, Ordering::SeqCst));
        let (sender, receiver) = mpsc::channel::<GenerationEvent>(64);
        self.inner
            .active
            .lock()
            .await
            .insert(request_id.clone(), sender);

        let params = GenerateParams::new(request_id.clone(), handle.id.clone(), request);
        let params_value = serde_json::to_value(&params)
            .map_err(|error| BackendError::new("bad_request", error.to_string()))?;
        let ack_value = match self
            .request("generate", params_value, Duration::from_secs(60))
            .await
        {
            Ok(value) => value,
            Err(error) => {
                self.inner.active.lock().await.remove(&request_id);
                return Err(error);
            }
        };
        let ack: GenerationAck = serde_json::from_value(ack_value)
            .unwrap_or(GenerationAck { accepted: true });
        if !ack.accepted {
            self.inner.active.lock().await.remove(&request_id);
            return Err(BackendError::new(
                "generation_failed",
                "sidecar refused the generation request",
            ));
        }
        if let Ok(mut metrics) = self.inner.metrics.write() {
            metrics.requests_total = metrics.requests_total.saturating_add(1);
        }

        let cancel_for_task = cancel.clone();
        let outbound = self.inner.outbound.clone();
        let cancel_request_id = request_id.clone();
        tokio::spawn(async move {
            cancel_for_task.cancelled().await;
            let cancel_line = json!({
                "id": 0,
                "method": "cancel",
                "params": { "request_id": cancel_request_id },
            })
            .to_string();
            let _ = outbound.send(cancel_line).await;
        });

        Ok(GenerationStream::new(request_id, receiver, cancel))
    }

    async fn unload_model(&self, handle: ModelHandle) -> Result<()> {
        self.request(
            "unload",
            json!({ "handle": handle.id }),
            Duration::from_secs(60),
        )
        .await?;
        *self.loaded_sha256.lock().await = None;
        if let Ok(mut metrics) = self.inner.metrics.write() {
            metrics.models_loaded = metrics.models_loaded.saturating_sub(1);
        }
        Ok(())
    }

    fn loaded_artifact_sha256(&self) -> Option<String> {
        self.loaded_sha256
            .try_lock()
            .ok()
            .and_then(|guard| guard.clone())
    }
}

async fn dispatch_line(
    line: &str,
    pending: &Mutex<HashMap<u64, PendingSender>>,
    active: &Mutex<HashMap<String, mpsc::Sender<GenerationEvent>>>,
    metrics: &RwLock<BackendMetrics>,
) -> std::result::Result<(), String> {
    let value: Value =
        serde_json::from_str(line).map_err(|error| format!("invalid JSON: {error}"))?;

    if let Some(id) = value.get("id").and_then(Value::as_u64) {
        let sender = pending.lock().await.remove(&id);
        if let Some(sender) = sender {
            let outcome = match value.get("error") {
                Some(error) if !error.is_null() => {
                    Err(serde_json::from_value::<BackendError>(error.clone())
                        .unwrap_or_else(|_| BackendError::protocol(error.to_string())))
                }
                _ => Ok(value.get("result").cloned().unwrap_or(Value::Null)),
            };
            let _ = sender.send(outcome);
        }
        return Ok(());
    }

    if value.get("event").is_some() {
        let event: SidecarEvent = serde_json::from_value(value)
            .map_err(|error| format!("invalid generation event: {error}"))?;
        if matches!(&event, SidecarEvent::Token { .. }) {
            if let Ok(mut metrics) = metrics.write() {
                metrics.tokens_total = metrics.tokens_total.saturating_add(1);
            }
        }
        let request_id = event.request_id().to_string();
        let final_event =
            matches!(&event, SidecarEvent::Finished { .. } | SidecarEvent::Error { .. });
        let sender = active.lock().await.get(&request_id).cloned();
        if let Some(sender) = sender {
            let _ = sender.send(event.into_generation_event()).await;
        }
        if final_event {
            active.lock().await.remove(&request_id);
        }
        return Ok(());
    }

    Err("message has neither an id nor an event".to_string())
}

async fn fail_pending(pending: &Mutex<HashMap<u64, PendingSender>>) {
    let senders: Vec<PendingSender> = {
        let mut guard = pending.lock().await;
        guard.drain().map(|(_, sender)| sender).collect()
    };
    for sender in senders {
        let _ = sender.send(Err(BackendError::new(
            "backend_exited",
            "sidecar process ended",
        )));
    }
}
