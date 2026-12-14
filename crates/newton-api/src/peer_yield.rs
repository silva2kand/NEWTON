//! Opt-in graceful yield of peer engines before Newton admits a VRAM claim.
//!
//! The problem this solves is measured, not hypothetical: with another engine
//! holding the card, a load's READY time ran ~1.7x and TTFT ~1.3x slower
//! (docs/ops/paired-card-experiment-2026-12-14.json), and under WDDM the two
//! engines evict each other's pages instead of failing cleanly. Asking a peer
//! to release is the system-level alternative to contending with it.
//!
//! Three rules decide the shape:
//!
//! 1. **Unload before stop.** Ollama and LM Studio release a model and keep
//!    serving; a stopped `llama-server` does not come back on its own, so
//!    stopping a process is opt-in per peer and off by default.
//! 2. **Identify by name and port, never by VRAM reading.** Per-process VRAM
//!    is unreliable under WDDM (`nvidia-smi --query-compute-apps` yields N/A
//!    or zero for processes that are genuinely holding memory). A peer is
//!    whatever answers on its configured endpoint.
//! 3. **Say what happened.** Every attempt becomes a `PeerYieldEvent` with the
//!    peer, the method, the outcome and the free-VRAM reading either side of
//!    it, so a row can distinguish "Newton asked and got the card" from
//!    "the card was already free".

use std::sync::Arc;
use std::time::{Duration, Instant};

use async_trait::async_trait;
use newton_core::HardwareSnapshot;
use serde::{Deserialize, Serialize};

use crate::state::HardwareProbe;

/// How long a peer is given to release before the next one is tried.
const PEER_SETTLE: Duration = Duration::from_secs(10);
const PEER_POLL: Duration = Duration::from_millis(500);
const PEER_HTTP_TIMEOUT: Duration = Duration::from_secs(5);

/// The peers Newton knows how to ask. The list is closed on purpose: each arm
/// carries a specific release mechanism, not a guess at one.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PeerKind {
    Ollama,
    LmStudio,
    LlamaServer,
    FreeToken,
}

impl PeerKind {
    pub fn as_str(self) -> &'static str {
        match self {
            PeerKind::Ollama => "ollama",
            PeerKind::LmStudio => "lmstudio",
            PeerKind::LlamaServer => "llama_server",
            PeerKind::FreeToken => "freetoken",
        }
    }

    /// Whether this peer has a release path that keeps it serving. Ollama and
    /// LM Studio do; the server-style engines only have process exit.
    pub fn has_graceful_unload(self) -> bool {
        matches!(self, PeerKind::Ollama | PeerKind::LmStudio)
    }

    /// The image name used to find the process, for the peers that need one.
    pub fn process_image(self) -> Option<&'static str> {
        match self {
            PeerKind::LlamaServer => Some("llama-server"),
            PeerKind::FreeToken => Some("ft"),
            _ => None,
        }
    }
}

/// One peer, as the operator configured it. `allow_process_stop` defaults to
/// false everywhere: killing another application's engine takes that
/// application's session down with it.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PeerSettings {
    pub kind: PeerKind,
    pub base_url: String,
    pub port: u16,
    pub allow_unload: bool,
    pub allow_process_stop: bool,
}

impl PeerSettings {
    pub fn unload_only(kind: PeerKind, base_url: &str, port: u16) -> Self {
        Self {
            kind,
            base_url: base_url.trim_end_matches('/').to_string(),
            port,
            allow_unload: true,
            allow_process_stop: false,
        }
    }

    pub fn with_process_stop(mut self) -> Self {
        self.allow_process_stop = true;
        self
    }
}

/// How a peer was asked to release.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum YieldMethod {
    ApiUnload,
    ProcessStop,
}

/// What came of the ask.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum YieldOutcome {
    /// The peer released, and the free reading rose.
    Yielded,
    /// The peer ran its release path and the reading did not move.
    NoEffect,
    /// The peer was not reachable on its configured endpoint.
    Unreachable,
    /// The release path failed.
    Failed,
    /// The peer needed a method the operator has not enabled.
    Declined,
}

impl YieldOutcome {
    pub fn as_str(self) -> &'static str {
        match self {
            YieldOutcome::Yielded => "yielded",
            YieldOutcome::NoEffect => "no_effect",
            YieldOutcome::Unreachable => "unreachable",
            YieldOutcome::Failed => "failed",
            YieldOutcome::Declined => "declined",
        }
    }
}

/// One peer's attempt, with both readings so the row can show the effect.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PeerYieldEvent {
    pub peer: PeerKind,
    pub method: YieldMethod,
    pub outcome: YieldOutcome,
    pub free_before_bytes: u64,
    pub free_after_bytes: u64,
    pub detail: String,
}

impl PeerYieldEvent {
    /// The one-line form that goes into the outcome row's warnings.
    pub fn row_line(&self) -> String {
        format!(
            "peer_yield: {} {} {} (vram free {} -> {} MiB){}",
            self.peer.as_str(),
            match self.method {
                YieldMethod::ApiUnload => "api_unload",
                YieldMethod::ProcessStop => "process_stop",
            },
            self.outcome.as_str(),
            self.free_before_bytes / (1024 * 1024),
            self.free_after_bytes / (1024 * 1024),
            if self.detail.is_empty() {
                String::new()
            } else {
                format!(": {}", self.detail)
            }
        )
    }
}

/// The whole attempt for one admission.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct YieldReport {
    pub needed_bytes: u64,
    pub free_before_bytes: u64,
    pub free_after_bytes: u64,
    pub sufficient: bool,
    pub events: Vec<PeerYieldEvent>,
}

impl YieldReport {
    pub fn yielded(&self) -> Vec<&'static str> {
        self.events
            .iter()
            .filter(|event| event.outcome == YieldOutcome::Yielded)
            .map(|event| event.peer.as_str())
            .collect()
    }

    pub fn declined(&self) -> Vec<&'static str> {
        self.events
            .iter()
            .filter(|event| event.outcome == YieldOutcome::Declined)
            .map(|event| event.peer.as_str())
            .collect()
    }

    /// The row lines: one per peer, plus the summary the user asked for --
    /// "Newton got the card by asking" must be distinguishable from "the card
    /// was already free".
    pub fn row_warnings(&self) -> Vec<String> {
        if self.events.is_empty() {
            return Vec::new();
        }
        let mut lines: Vec<String> = self.events.iter().map(PeerYieldEvent::row_line).collect();
        lines.push(format!(
            "peer_yield_summary: peers_yielded=[{}] peers_declined=[{}] needed={} MiB free {} -> {} MiB",
            self.yielded().join(","),
            self.declined().join(","),
            self.needed_bytes / (1024 * 1024),
            self.free_before_bytes / (1024 * 1024),
            self.free_after_bytes / (1024 * 1024),
        ));
        lines
    }
}

/// Everything the yielder needs from the outside world, injectable so tests
/// never touch a real engine.
#[async_trait]
pub trait PeerTransport: Send + Sync {
    async fn get_json(&self, url: &str) -> Result<String, String>;
    async fn post_json(&self, url: &str, body: serde_json::Value) -> Result<String, String>;
    async fn run_program(&self, program: &str, args: &[String]) -> Result<String, String>;
    async fn stop_process(&self, image: &str, port: u16) -> Result<String, String>;
}

/// The production transport: HTTP against the peer's endpoint, and process
/// control through the OS.
pub struct HttpTransport {
    client: reqwest::Client,
}

impl HttpTransport {
    pub fn new() -> Self {
        Self {
            client: reqwest::Client::builder()
                .timeout(PEER_HTTP_TIMEOUT)
                .build()
                .unwrap_or_default(),
        }
    }
}

impl Default for HttpTransport {
    fn default() -> Self {
        Self::new()
    }
}

#[async_trait]
impl PeerTransport for HttpTransport {
    async fn get_json(&self, url: &str) -> Result<String, String> {
        let response = self.client.get(url).send().await.map_err(|e| e.to_string())?;
        if !response.status().is_success() {
            return Err(format!("HTTP {}", response.status()));
        }
        response.text().await.map_err(|e| e.to_string())
    }

    async fn post_json(&self, url: &str, body: serde_json::Value) -> Result<String, String> {
        let response = self
            .client
            .post(url)
            .json(&body)
            .send()
            .await
            .map_err(|e| e.to_string())?;
        if !response.status().is_success() {
            return Err(format!("HTTP {}", response.status()));
        }
        response.text().await.map_err(|e| e.to_string())
    }

    async fn run_program(&self, program: &str, args: &[String]) -> Result<String, String> {
        let output = tokio::process::Command::new(program)
            .args(args)
            .output()
            .await
            .map_err(|e| e.to_string())?;
        if !output.status.success() {
            return Err(format!(
                "{} exited {}: {}",
                program,
                output.status,
                String::from_utf8_lossy(&output.stderr).trim()
            ));
        }
        Ok(String::from_utf8_lossy(&output.stdout).trim().to_string())
    }

    async fn stop_process(&self, image: &str, port: u16) -> Result<String, String> {
        // Both name and port are required: a `llama-server` that answers on a
        // different port is somebody else's lane, and only a process that
        // owns the configured port is stopped.
        let script = format!(
            "$c = Get-NetTCPConnection -LocalPort {port} -State Listen -ErrorAction SilentlyContinue; \
             if (-not $c) {{ 'no listening process'; exit 3 }} \
             foreach ($p in ($c.OwningProcess | Sort-Object -Unique)) {{ \
               $proc = Get-Process -Id $p -ErrorAction SilentlyContinue; \
               if ($proc -and $proc.ProcessName -like '{image}') {{ \
                 Stop-Process -Id $p -Force; \"stopped $($proc.ProcessName)/$p\" }} \
               else {{ \"port {port} is owned by $($proc.ProcessName)/$p, not {image}\"; exit 4 }} }}"
        );
        self.run_program(
            "powershell",
            &[
                "-NoProfile".to_string(),
                "-Command".to_string(),
                script,
            ],
        )
        .await
    }
}

/// How much VRAM the claim is short, before a peer is worth disturbing. Zero
/// means "admit without asking anybody": the claim fits, or it misses by less
/// than the headroom Newton keeps for itself.
pub fn shortfall_for(claim_vram: u64, available_vram: u64, headroom_bytes: u64) -> u64 {
    let short = claim_vram.saturating_sub(available_vram);
    if short <= headroom_bytes {
        0
    } else {
        short
    }
}

/// The yielder itself. Held by `AppState`; `None` means the feature is off,
/// which is the default.
pub struct PeerEngineYielder {
    peers: Vec<PeerSettings>,
    transport: Arc<dyn PeerTransport>,
    probe: HardwareProbe,
    headroom_bytes: u64,
}

impl PeerEngineYielder {
    /// The reserve Newton keeps for itself: a peer is only asked to yield when
    /// the shortfall is larger than this, so a load that is 100 MiB short does
    /// not disturb anything.
    pub const DEFAULT_HEADROOM_BYTES: u64 = 512 * 1024 * 1024;

    pub fn new(peers: Vec<PeerSettings>, probe: HardwareProbe) -> Self {
        Self {
            peers,
            transport: Arc::new(HttpTransport::new()),
            probe,
            headroom_bytes: Self::DEFAULT_HEADROOM_BYTES,
        }
    }

    pub fn with_headroom_bytes(mut self, bytes: u64) -> Self {
        self.headroom_bytes = bytes;
        self
    }

    pub fn with_transport(mut self, transport: Arc<dyn PeerTransport>) -> Self {
        self.transport = transport;
        self
    }

    pub fn headroom_bytes(&self) -> u64 {
        self.headroom_bytes
    }

    pub fn peers(&self) -> &[PeerSettings] {
        &self.peers
    }

    async fn free_vram(&self) -> Option<u64> {
        (self.probe)().await.ok().map(|info| HardwareSnapshot::from_hardware(&info).vram_free)
    }

    /// Ask peers, in configured order, until `need_bytes` is available or the
    /// list is exhausted. The reading is re-probed after every peer: a peer
    /// that released is worth knowing about even when the next one is the one
    /// that finally makes the room.
    pub async fn yield_for(&self, need_bytes: u64) -> YieldReport {
        let before = self.free_vram().await.unwrap_or(0);
        let mut report = YieldReport {
            needed_bytes: need_bytes,
            free_before_bytes: before,
            free_after_bytes: before,
            sufficient: before >= need_bytes,
            events: Vec::new(),
        };
        if report.sufficient {
            return report;
        }
        for peer in &self.peers {
            let free_before = report.free_after_bytes;
            let outcome = self.ask(peer).await;
            let free_after = self.free_vram().await.unwrap_or(free_before);
            let (outcome, detail) = outcome;
            let effective = match outcome {
                YieldOutcome::Yielded if free_after <= free_before => {
                    (YieldOutcome::NoEffect, format!("{} (the reading did not move)", detail))
                }
                other => (other, detail),
            };
            report.events.push(PeerYieldEvent {
                peer: peer.kind,
                method: if effective.0 == YieldOutcome::Declined
                    || peer.kind.has_graceful_unload()
                {
                    YieldMethod::ApiUnload
                } else {
                    YieldMethod::ProcessStop
                },
                outcome: effective.0,
                free_before_bytes: free_before,
                free_after_bytes: free_after,
                detail: effective.1,
            });
            report.free_after_bytes = free_after;
            if free_after >= need_bytes {
                report.sufficient = true;
                break;
            }
        }
        report
    }

    /// One peer's release path.
    async fn ask(&self, peer: &PeerSettings) -> (YieldOutcome, String) {
        match peer.kind {
            PeerKind::Ollama => {
                if !peer.allow_unload {
                    return (YieldOutcome::Declined, "unload not enabled for this peer".into());
                }
                self.ollama_unload(peer).await
            }
            PeerKind::LmStudio => {
                if !peer.allow_unload {
                    return (YieldOutcome::Declined, "unload not enabled for this peer".into());
                }
                self.lmstudio_unload(peer).await
            }
            PeerKind::LlamaServer | PeerKind::FreeToken => {
                if !peer.allow_process_stop {
                    return (
                        YieldOutcome::Declined,
                        "process stop not enabled: this peer has no unload API and stopping it ends its session".into(),
                    );
                }
                self.stop_peer_process(peer).await
            }
        }
    }

    /// Ollama: `/api/ps` lists what is loaded; `/api/chat` with an empty
    /// message list and `keep_alive: 0` releases each one while the server
    /// stays up.
    async fn ollama_unload(&self, peer: &PeerSettings) -> (YieldOutcome, String) {
        let ps_url = format!("{}/api/ps", peer.base_url);
        let listing = match self.transport.get_json(&ps_url).await {
            Ok(body) => body,
            Err(error) => return (YieldOutcome::Unreachable, error),
        };
        let models: Vec<String> = serde_json::from_str::<serde_json::Value>(&listing)
            .ok()
            .and_then(|value| {
                value
                    .get("models")
                    .and_then(|models| models.as_array())
                    .map(|models| {
                        models
                            .iter()
                            .filter_map(|model| {
                                model
                                    .get("name")
                                    .or_else(|| model.get("model"))
                                    .and_then(|name| name.as_str())
                                    .map(str::to_string)
                            })
                            .collect()
                    })
            })
            .unwrap_or_default();
        if models.is_empty() {
            return (YieldOutcome::NoEffect, "no models loaded".into());
        }
        for model in &models {
            let body = serde_json::json!({
                "model": model,
                "messages": [],
                "keep_alive": 0,
            });
            if let Err(error) = self
                .transport
                .post_json(&format!("{}/api/chat", peer.base_url), body)
                .await
            {
                return (YieldOutcome::Failed, format!("unload {model}: {error}"));
            }
        }
        let released = self.wait_until_ps_empty(peer).await;
        (
            if released { YieldOutcome::Yielded } else { YieldOutcome::Failed },
            format!(
                "{} model(s) released{}",
                models.len(),
                if released { "" } else { "; the ps list did not empty" }
            ),
        )
    }

    async fn wait_until_ps_empty(&self, peer: &PeerSettings) -> bool {
        let deadline = Instant::now() + PEER_SETTLE;
        let ps_url = format!("{}/api/ps", peer.base_url);
        while Instant::now() < deadline {
            if let Ok(body) = self.transport.get_json(&ps_url).await {
                let empty = serde_json::from_str::<serde_json::Value>(&body)
                    .ok()
                    .and_then(|value| {
                        value
                            .get("models")
                            .and_then(|models| models.as_array())
                            .map(Vec::is_empty)
                    })
                    .unwrap_or(false);
                if empty {
                    return true;
                }
            }
            tokio::time::sleep(PEER_POLL).await;
        }
        false
    }

    /// LM Studio: `lms unload --all`, only when the server answers and the CLI
    /// is on PATH.
    async fn lmstudio_unload(&self, peer: &PeerSettings) -> (YieldOutcome, String) {
        if self
            .transport
            .get_json(&format!("{}/v1/models", peer.base_url))
            .await
            .is_err()
        {
            return (YieldOutcome::Unreachable, "no server on the configured endpoint".into());
        }
        match self
            .transport
            .run_program("lms", &["unload".to_string(), "--all".to_string()])
            .await
        {
            Ok(output) => (YieldOutcome::Yielded, output),
            Err(error) => (YieldOutcome::Failed, error),
        }
    }

    async fn stop_peer_process(&self, peer: &PeerSettings) -> (YieldOutcome, String) {
        let Some(image) = peer.kind.process_image() else {
            return (YieldOutcome::Declined, "this peer has no process image".into());
        };
        match self.transport.stop_process(image, peer.port).await {
            Ok(detail) => (YieldOutcome::Yielded, detail),
            Err(error) => (YieldOutcome::Failed, error),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::sync::Mutex;

    /// A transport that records every call and answers from a script. No
    /// engine and no process is touched.
    #[derive(Default)]
    struct FakeTransport {
        ps_models: Mutex<Vec<String>>,
        calls: Mutex<Vec<String>>,
        unload_empties_ps: bool,
        unreachable: bool,
        /// Set by a test that wants the free-VRAM reading to move when the
        /// peer's unload lands: (reading, the value it becomes).
        free_after_unload: Mutex<Option<(Arc<AtomicU64>, u64)>>,
    }

    impl FakeTransport {
        fn free() -> Arc<Self> {
            Arc::new(Self {
                ps_models: Mutex::new(Vec::new()),
                calls: Mutex::new(Vec::new()),
                unload_empties_ps: false,
                unreachable: false,
                ..Default::default()
            })
        }

        fn with_models(models: &[&str], unload_empties_ps: bool) -> Arc<Self> {
            Arc::new(Self {
                ps_models: Mutex::new(models.iter().map(|m| m.to_string()).collect()),
                calls: Mutex::new(Vec::new()),
                unload_empties_ps,
                unreachable: false,
                ..Default::default()
            })
        }

        fn set_free_after_unload(&self, free: Arc<AtomicU64>, becomes_mib: u64) {
            *self.free_after_unload.lock().unwrap() = Some((free, becomes_mib));
        }

        fn unreachable() -> Arc<Self> {
            Arc::new(Self {
                unreachable: true,
                ..Default::default()
            })
        }

        fn calls(&self) -> Vec<String> {
            self.calls.lock().unwrap().clone()
        }
    }

    #[async_trait]
    impl PeerTransport for FakeTransport {
        async fn get_json(&self, url: &str) -> Result<String, String> {
            self.calls.lock().unwrap().push(format!("GET {url}"));
            if self.unreachable {
                return Err("connection refused".into());
            }
            if url.ends_with("/api/ps") {
                let models = self.ps_models.lock().unwrap().clone();
                return Ok(serde_json::json!({
                    "models": models.iter().map(|name| serde_json::json!({ "name": name })).collect::<Vec<_>>()
                })
                .to_string());
            }
            Ok("{}".into())
        }

        async fn post_json(&self, url: &str, body: serde_json::Value) -> Result<String, String> {
            self.calls
                .lock()
                .unwrap()
                .push(format!("POST {url} {body}"));
            if self.unreachable {
                return Err("connection refused".into());
            }
            if self.unload_empties_ps {
                self.ps_models.lock().unwrap().clear();
            }
            if let Some((free, becomes)) = self.free_after_unload.lock().unwrap().as_ref() {
                free.store(*becomes, Ordering::SeqCst);
            }
            Ok("{\"done_reason\":\"unload\"}".into())
        }

        async fn run_program(&self, program: &str, args: &[String]) -> Result<String, String> {
            self.calls
                .lock()
                .unwrap()
                .push(format!("RUN {program} {}", args.join(" ")));
            Ok("unloaded".into())
        }

        async fn stop_process(&self, image: &str, port: u16) -> Result<String, String> {
            self.calls
                .lock()
                .unwrap()
                .push(format!("STOP {image} {port}"));
            Ok("stopped".into())
        }
    }

    fn snapshot_probe(free_mib: Arc<AtomicU64>) -> HardwareProbe {
        // HardwareSnapshot::from_hardware reads gpus[].vram_free_bytes, so the
        // fake probe builds the GPU with the value under test. Nothing here
        // touches the machine.
        Arc::new(move || {
            let free_mib = free_mib.clone();
            Box::pin(async move {
                let free = free_mib.load(Ordering::SeqCst) * 1024 * 1024;
                Ok(newton_core::HardwareInfo {
                    memory: newton_core::MemoryInfo {
                        total_bytes: 8 << 30,
                        available_bytes: 6 << 30,
                    },
                    gpus: vec![newton_core::GpuInfo {
                        vendor: newton_core::GpuVendor::Nvidia,
                        name: "test gpu".into(),
                        vram_total_bytes: Some(16 << 30),
                        vram_free_bytes: Some(free),
                        driver: None,
                        accelerators: vec![newton_core::Accelerator::Cuda],
                    }],
                    ..Default::default()
                })
            })
        })
    }

    #[tokio::test]
    async fn ollama_unloads_every_loaded_model_and_releases_the_card() {
        let free = Arc::new(AtomicU64::new(1024));
        // The peer's release is what moves the reading: the fake transport
        // raises it when the unload post lands, exactly as a real unload does.
        let transport = FakeTransport::with_models(&["qwen3:32b"], true);
        transport.set_free_after_unload(free.clone(), 8192);
        let yielder = PeerEngineYielder::new(
            vec![PeerSettings::unload_only(PeerKind::Ollama, "http://127.0.0.1:11434", 11434)],
            snapshot_probe(free.clone()),
        )
        .with_transport(transport.clone());

        let report = yielder.yield_for(6 * 1024 * 1024 * 1024).await;
        let calls = transport.calls();
        assert!(
            calls.iter().any(|call| call.contains("keep_alive")),
            "the unload must carry keep_alive 0: {calls:?}"
        );
        assert!(calls.iter().any(|call| call.contains("qwen3:32b")));
        assert_eq!(report.events.len(), 1);
        assert_eq!(report.events[0].peer, PeerKind::Ollama);
        assert!(report.events[0].row_line().contains("peer_yield: ollama api_unload"));
        assert!(report
            .row_warnings()
            .iter()
            .any(|line| line.contains("peers_yielded=[ollama]")));
    }

    #[tokio::test]
    async fn a_process_peer_is_declined_unless_stop_is_enabled() {
        let transport = FakeTransport::free();
        let free = Arc::new(AtomicU64::new(1024));
        let yielder = PeerEngineYielder::new(
            vec![PeerSettings {
                kind: PeerKind::LlamaServer,
                base_url: "http://127.0.0.1:8423".into(),
                port: 8423,
                allow_unload: false,
                allow_process_stop: false,
            }],
            snapshot_probe(free),
        )
        .with_transport(transport.clone());

        let report = yielder.yield_for(6 * 1024 * 1024 * 1024).await;
        assert_eq!(report.events[0].outcome, YieldOutcome::Declined);
        assert!(
            transport.calls().is_empty(),
            "a declined peer must not be touched: {:?}",
            transport.calls()
        );
    }

    #[tokio::test]
    async fn an_enabled_process_peer_is_stopped_with_name_and_port() {
        let transport = FakeTransport::free();
        let free = Arc::new(AtomicU64::new(1024));
        let yielder = PeerEngineYielder::new(
            vec![PeerSettings {
                kind: PeerKind::LlamaServer,
                base_url: "http://127.0.0.1:8423".into(),
                port: 8423,
                allow_unload: false,
                allow_process_stop: true,
            }],
            snapshot_probe(free),
        )
        .with_transport(transport.clone());

        let report = yielder.yield_for(6 * 1024 * 1024 * 1024).await;
        assert_eq!(report.events[0].method, YieldMethod::ProcessStop);
        assert!(transport.calls().iter().any(|call| call == "STOP llama-server 8423"));
    }

    #[tokio::test]
    async fn an_unreachable_peer_is_recorded_not_fatal() {
        let transport = FakeTransport::unreachable();
        let free = Arc::new(AtomicU64::new(1024));
        let yielder = PeerEngineYielder::new(
            vec![PeerSettings::unload_only(PeerKind::Ollama, "http://127.0.0.1:11434", 11434)],
            snapshot_probe(free),
        )
        .with_transport(transport);

        let report = yielder.yield_for(6 * 1024 * 1024 * 1024).await;
        assert_eq!(report.events[0].outcome, YieldOutcome::Unreachable);
        assert!(!report.sufficient);
    }

    #[test]
    fn a_claim_inside_the_headroom_asks_nobody() {
        // Fits, exactly fits, and misses by less than the 512 MiB reserve.
        assert_eq!(shortfall_for(4 << 30, 8 << 30, 512 << 20), 0);
        assert_eq!(shortfall_for(8 << 30, 8 << 30, 512 << 20), 0);
        assert_eq!(shortfall_for((8 << 30) + (256 << 20), 8 << 30, 512 << 20), 0);
    }

    #[test]
    fn a_claim_beyond_the_headroom_reports_the_shortfall() {
        assert_eq!(shortfall_for(12 << 30, 8 << 30, 512 << 20), 4 << 30);
        // Just past the reserve: a 768 MiB miss is a peer worth asking.
        assert_eq!(
            shortfall_for((8 << 30) + (768 << 20), 8 << 30, 512 << 20),
            768 << 20
        );
    }

    #[tokio::test]
    async fn a_sufficient_reading_asks_nobody() {
        let transport = FakeTransport::free();
        let free = Arc::new(AtomicU64::new(8192));
        let yielder = PeerEngineYielder::new(
            vec![PeerSettings::unload_only(PeerKind::Ollama, "http://127.0.0.1:11434", 11434)],
            snapshot_probe(free),
        )
        .with_transport(transport.clone());

        let report = yielder.yield_for(1024 * 1024 * 1024).await;
        assert!(report.sufficient);
        assert!(report.events.is_empty());
        assert!(transport.calls().is_empty());
        assert!(report.row_warnings().is_empty());
    }
}
