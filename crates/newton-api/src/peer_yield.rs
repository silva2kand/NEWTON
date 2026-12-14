//! Opt-in graceful yield of peer engines before Newton admits a VRAM claim.
//!
//! The problem this solves is measured, not hypothetical: with another engine
//! holding the card, a load's READY time ran ~1.7x and TTFT ~1.3x slower
//! (docs/ops/paired-card-experiment-2026-12-14.json), and under WDDM the two
//! engines evict each other's pages instead of failing cleanly.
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
//! 3. **Say what happened.** Four outcomes, not two: a peer that had nothing
//!    loaded is not a peer that released, and a peer that released while the
//!    card's free count did not move is the WDDM case this whole document is
//!    about.

use std::sync::Arc;
use std::time::{Duration, Instant};

use async_trait::async_trait;
use newton_core::HardwareSnapshot;
use serde::{Deserialize, Serialize};

use crate::state::HardwareProbe;

/// A peer is given this long to release before the next one is tried. A 35B
/// model can take tens of seconds to unload, so this is the bound that keeps
/// a slow unload from reading as a decline.
const PEER_SETTLE: Duration = Duration::from_secs(30);
/// WDDM does not necessarily return freed pages to the free count at once:
/// the re-probe after a release is retried a few times, bounded, and then
/// recorded as "did not move" rather than looped on.
const PROBE_SETTLE_ATTEMPTS: usize = 3;
const PROBE_SETTLE_INTERVAL: Duration = Duration::from_millis(500);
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

    /// The flag an operator would have to add to let this peer be stopped.
    /// The refusal that names a declined peer names this, so the message is
    /// actionable instead of decorative.
    pub fn allow_stop_flag(self) -> &'static str {
        match self {
            PeerKind::LlamaServer => "--yield-llama-server",
            PeerKind::FreeToken => "--yield-freetoken",
            _ => "--yield-allow-process-stop",
        }
    }
}

/// One peer, as the operator configured it. `allow_process_stop` defaults to
/// false everywhere: killing another application's engine takes that
/// application's session down with it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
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

    /// A peer that can be neither unloaded nor stopped would never do
    /// anything, so configuring one is refused at startup rather than
    /// silently ignored at admit time.
    pub fn is_actionable(&self) -> bool {
        self.allow_unload || self.allow_process_stop
    }
}

/// How a peer was asked to release.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum YieldMethod {
    ApiUnload,
    ProcessStop,
}

/// What came of the ask. Four states, because "declined", "nothing to do",
/// "released" and "released but the card did not move" are different facts.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum YieldOutcome {
    /// The operator has not enabled a method this peer supports; no unload
    /// was attempted (a liveness-only reachability check may have run).
    Declined,
    /// The peer is not answering on its configured endpoint.
    Unreachable,
    /// The peer answered and had nothing loaded: no bytes were released.
    NothingToUnload,
    /// The peer ran its release path.
    Unloaded,
    /// The release path itself failed.
    Failed,
}

impl YieldOutcome {
    pub fn as_str(self) -> &'static str {
        match self {
            YieldOutcome::Declined => "declined",
            YieldOutcome::Unreachable => "unreachable",
            YieldOutcome::NothingToUnload => "nothing_to_unload",
            YieldOutcome::Unloaded => "unloaded",
            YieldOutcome::Failed => "failed",
        }
    }
}

/// One peer's attempt, with both readings and whether the card's free count
/// actually moved.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PeerYieldEvent {
    pub peer: PeerKind,
    pub port: u16,
    pub method: YieldMethod,
    pub outcome: YieldOutcome,
    pub bytes_freed: u64,
    pub vram_free_before_bytes: u64,
    pub vram_free_after_bytes: u64,
    /// False when the peer said it released and the free count did not move --
    /// the WDDM case, recorded rather than smoothed.
    pub vram_moved: bool,
    /// True when the peer's release path hit the settle bound.
    pub timed_out: bool,
    pub detail: String,
}

impl PeerYieldEvent {
    /// The human line for the row. The machine-readable form is the JSON in
    /// `YieldReport::row_json`.
    pub fn row_line(&self) -> String {
        format!(
            "peer_yield: {} :{} {} {} (vram free {} -> {} MiB, vram_moved={}, timed_out={}){}",
            self.peer.as_str(),
            self.port,
            match self.method {
                YieldMethod::ApiUnload => "api_unload",
                YieldMethod::ProcessStop => "process_stop",
            },
            self.outcome.as_str(),
            self.vram_free_before_bytes / (1024 * 1024),
            self.vram_free_after_bytes / (1024 * 1024),
            self.vram_moved,
            self.timed_out,
            if self.detail.is_empty() {
                String::new()
            } else {
                format!(": {}", self.detail)
            }
        )
    }

    /// The refusal sentence an operator can act on: which peer, on which
    /// port, and which flag would let Newton ask it.
    pub fn refusal_hint(&self) -> Option<String> {
        match self.outcome {
            YieldOutcome::Declined => Some(format!(
                "{} on port {} was not asked: add {} (or free it manually)",
                self.peer.as_str(),
                self.port,
                self.peer.allow_stop_flag()
            )),
            YieldOutcome::Unreachable => Some(format!(
                "{} on port {} did not answer",
                self.peer.as_str(),
                self.port
            )),
            YieldOutcome::NothingToUnload => Some(format!(
                "{} on port {} had nothing loaded",
                self.peer.as_str(),
                self.port
            )),
            _ => None,
        }
    }
}

/// The whole attempt for one admission.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct YieldReport {
    pub needed_vram_bytes: u64,
    pub needed_ram_bytes: u64,
    pub free_vram_before_bytes: u64,
    pub free_vram_after_bytes: u64,
    pub sufficient: bool,
    pub events: Vec<PeerYieldEvent>,
}

impl YieldReport {
    pub fn released(&self) -> Vec<&'static str> {
        self.events
            .iter()
            .filter(|event| {
                event.outcome == YieldOutcome::Unloaded && event.vram_moved
            })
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

    /// The machine-readable row value: autotune reads this, not prose.
    pub fn row_json(&self) -> serde_json::Value {
        serde_json::json!({
            "needed_vram_bytes": self.needed_vram_bytes,
            "needed_ram_bytes": self.needed_ram_bytes,
            "free_vram_before_bytes": self.free_vram_before_bytes,
            "free_vram_after_bytes": self.free_vram_after_bytes,
            "sufficient": self.sufficient,
            "released": self.released(),
            "declined": self.declined(),
            "events": self.events,
        })
    }

    /// The row lines: the JSON under a stable key, then one line per peer.
    pub fn row_warnings(&self) -> Vec<String> {
        if self.events.is_empty() {
            return Vec::new();
        }
        let mut lines = vec![format!("peer_yield_json:{}", self.row_json())];
        lines.extend(self.events.iter().map(PeerYieldEvent::row_line));
        lines
    }

    /// What the refusal appends when peers could have helped but were not
    /// allowed to, so the operator learns the flag instead of guessing.
    pub fn refusal_hints(&self) -> Vec<String> {
        self.events.iter().filter_map(PeerYieldEvent::refusal_hint).collect()
    }
}

/// How short the plan is, on both resources. Peers hold RAM as well as VRAM
/// -- an Ollama unload frees both -- so a RAM-short plan asks too.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Shortfall {
    pub vram_bytes: u64,
    pub ram_bytes: u64,
}

impl Shortfall {
    pub fn needs_yield(&self) -> bool {
        self.vram_bytes > 0 || self.ram_bytes > 0
    }
}

/// The gate's arithmetic. There is no extra margin here on purpose: the
/// scheduler's plan already carries its own headroom, so the claim this
/// compares is post-headroom and any shortfall is real.
pub fn shortfall_for(claim: (u64, u64), available: (u64, u64)) -> Shortfall {
    Shortfall {
        vram_bytes: claim.0.saturating_sub(available.0),
        ram_bytes: claim.1.saturating_sub(available.1),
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
            &["-NoProfile".to_string(), "-Command".to_string(), script],
        )
        .await
    }
}

/// The yielder itself. Held by `AppState`; `None` means the feature is off,
/// which is the default.
pub struct PeerEngineYielder {
    peers: Vec<PeerSettings>,
    transport: Arc<dyn PeerTransport>,
    probe: HardwareProbe,
}

impl std::fmt::Debug for PeerEngineYielder {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PeerEngineYielder")
            .field("peers", &self.peers)
            .finish_non_exhaustive()
    }
}

impl PeerEngineYielder {
    pub fn new(peers: Vec<PeerSettings>, probe: HardwareProbe) -> Self {
        Self {
            peers,
            transport: Arc::new(HttpTransport::new()),
            probe,
        }
    }

    pub fn with_transport(mut self, transport: Arc<dyn PeerTransport>) -> Self {
        self.transport = transport;
        self
    }

    pub fn peers(&self) -> &[PeerSettings] {
        &self.peers
    }

    async fn free_vram(&self) -> Option<u64> {
        (self.probe)()
            .await
            .ok()
            .map(|info| HardwareSnapshot::from_hardware(&info).vram_free)
    }

    /// The free reading after a release, with the bounded WDDM settle: three
    /// looks, half a second apart. A card that never moves is recorded as
    /// having never moved, not waited on.
    async fn free_vram_settled(&self, before: u64) -> (u64, bool) {
        let mut reading = self.free_vram().await.unwrap_or(before);
        if reading > before {
            return (reading, false);
        }
        for _ in 0..PROBE_SETTLE_ATTEMPTS {
            tokio::time::sleep(PROBE_SETTLE_INTERVAL).await;
            reading = self.free_vram().await.unwrap_or(reading);
            if reading > before {
                return (reading, false);
            }
        }
        (reading, false)
    }

    /// Ask peers, in configured order, until the shortfall is met or the list
    /// is exhausted. The reading is re-probed after every peer: a peer that
    /// released is worth knowing about even when the next one is what finally
    /// makes the room.
    pub async fn yield_for(&self, shortfall: Shortfall) -> YieldReport {
        let before = self.free_vram().await.unwrap_or(0);
        let mut report = YieldReport {
            needed_vram_bytes: shortfall.vram_bytes,
            needed_ram_bytes: shortfall.ram_bytes,
            free_vram_before_bytes: before,
            free_vram_after_bytes: before,
            sufficient: shortfall.vram_bytes == 0,
            events: Vec::new(),
        };
        if !shortfall.needs_yield() {
            return report;
        }
        for peer in &self.peers {
            let free_before = report.free_vram_after_bytes;
            let (outcome, detail, timed_out) = self.ask(peer).await;
            let (free_after, _) = self.free_vram_settled(free_before).await;
            let vram_moved = free_after > free_before;
            let outcome = match outcome {
                // A peer that ran its release path but left the card as it
                // found it is the WDDM case: still `Unloaded`, with
                // vram_moved=false, never a silent "yielded".
                YieldOutcome::Unloaded => YieldOutcome::Unloaded,
                other => other,
            };
            report.events.push(PeerYieldEvent {
                peer: peer.kind,
                port: peer.port,
                method: if peer.kind.has_graceful_unload() {
                    YieldMethod::ApiUnload
                } else {
                    YieldMethod::ProcessStop
                },
                outcome,
                bytes_freed: free_after.saturating_sub(free_before),
                vram_free_before_bytes: free_before,
                vram_free_after_bytes: free_after,
                vram_moved,
                timed_out,
                detail,
            });
            report.free_vram_after_bytes = free_after;
            if free_after >= shortfall.vram_bytes {
                report.sufficient = true;
                break;
            }
        }
        report
    }

    /// One peer's release path. Returns (outcome, detail, timed_out).
    async fn ask(&self, peer: &PeerSettings) -> (YieldOutcome, String, bool) {
        match peer.kind {
            PeerKind::Ollama => {
                if !peer.allow_unload {
                    return (
                        YieldOutcome::Declined,
                        "unload not enabled for this peer".into(),
                        false,
                    );
                }
                self.ollama_unload(peer).await
            }
            PeerKind::LmStudio => {
                if !peer.allow_unload {
                    return (
                        YieldOutcome::Declined,
                        "unload not enabled for this peer".into(),
                        false,
                    );
                }
                self.lmstudio_unload(peer).await
            }
            PeerKind::LlamaServer | PeerKind::FreeToken => {
                if !peer.allow_process_stop {
                    return (
                        YieldOutcome::Declined,
                        "this peer has no unload API; stopping it ends its session, which is not enabled".into(),
                        false,
                    );
                }
                self.stop_peer_process(peer).await
            }
        }
    }

    /// Ollama: `/api/ps` lists what is loaded; `/api/chat` with an empty
    /// message list and `keep_alive: 0` releases each one while the server
    /// stays up.
    async fn ollama_unload(&self, peer: &PeerSettings) -> (YieldOutcome, String, bool) {
        let models = match self.ollama_loaded(peer).await {
            Ok(models) => models,
            Err(error) => return (YieldOutcome::Unreachable, error, false),
        };
        if models.is_empty() {
            return (YieldOutcome::NothingToUnload, "no models loaded".into(), false);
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
                return (YieldOutcome::Failed, format!("unload {model}: {error}"), false);
            }
        }
        let released = self.wait_until_ps_empty(peer).await;
        let timed_out = !released;
        (
            YieldOutcome::Unloaded,
            format!(
                "{} model(s) released{}",
                models.len(),
                if released {
                    ""
                } else {
                    "; the ps list did not empty within the settle bound"
                }
            ),
            timed_out,
        )
    }

    async fn ollama_loaded(&self, peer: &PeerSettings) -> Result<Vec<String>, String> {
        let body = self
            .transport
            .get_json(&format!("{}/api/ps", peer.base_url))
            .await?;
        Ok(serde_json::from_str::<serde_json::Value>(&body)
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
            .unwrap_or_default())
    }

    async fn wait_until_ps_empty(&self, peer: &PeerSettings) -> bool {
        let deadline = Instant::now() + PEER_SETTLE;
        while Instant::now() < deadline {
            if let Ok(models) = self.ollama_loaded(peer).await {
                if models.is_empty() {
                    return true;
                }
            }
            tokio::time::sleep(PEER_POLL).await;
        }
        false
    }

    /// LM Studio: `lms unload --all`, only when the server answers and the CLI
    /// is on PATH.
    async fn lmstudio_unload(&self, peer: &PeerSettings) -> (YieldOutcome, String, bool) {
        if self
            .transport
            .get_json(&format!("{}/v1/models", peer.base_url))
            .await
            .is_err()
        {
            return (
                YieldOutcome::Unreachable,
                "no server on the configured endpoint".into(),
                false,
            );
        }
        match self
            .transport
            .run_program("lms", &["unload".to_string(), "--all".to_string()])
            .await
        {
            Ok(output) => (YieldOutcome::Unloaded, output, false),
            Err(error) => (YieldOutcome::Failed, error, false),
        }
    }

    async fn stop_peer_process(&self, peer: &PeerSettings) -> (YieldOutcome, String, bool) {
        let Some(image) = peer.kind.process_image() else {
            return (YieldOutcome::Declined, "this peer has no process image".into(), false);
        };
        match self.transport.stop_process(image, peer.port).await {
            Ok(detail) => (YieldOutcome::Unloaded, detail, false),
            Err(error) => (YieldOutcome::Failed, error, false),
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
        /// peer's release lands.
        free_after_unload: Mutex<Option<(Arc<AtomicU64>, u64)>>,
    }

    impl FakeTransport {
        fn free() -> Arc<Self> {
            Arc::new(Self::default())
        }

        fn with_models(models: &[&str], unload_empties_ps: bool) -> Arc<Self> {
            Arc::new(Self {
                ps_models: Mutex::new(models.iter().map(|m| m.to_string()).collect()),
                unload_empties_ps,
                ..Default::default()
            })
        }

        fn unreachable() -> Arc<Self> {
            Arc::new(Self {
                unreachable: true,
                ..Default::default()
            })
        }

        fn set_free_after_unload(&self, free: Arc<AtomicU64>, becomes_mib: u64) {
            *self.free_after_unload.lock().unwrap() = Some((free, becomes_mib));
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
            self.calls.lock().unwrap().push(format!("POST {url} {body}"));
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

    fn probe(free_mib: Arc<AtomicU64>) -> HardwareProbe {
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

    fn ollama() -> PeerSettings {
        PeerSettings::unload_only(PeerKind::Ollama, "http://127.0.0.1:11434", 11434)
    }

    #[test]
    fn a_replacement_does_not_ask_for_the_old_models_memory() {
        // 16 GiB card, old model claims 12 GiB (so free reads 4 GiB), the new
        // plan claims 15 GiB. The scheduler's `available_excluding` releases
        // the old claim, giving 16 GiB -- the shortfall is zero and no peer is
        // asked. This is the over-ask test: computing against raw `available`
        // would report an 11 GiB shortfall and unload peers for nothing.
        let claim = (15u64 << 30, 0);
        let raw_available = (4u64 << 30, 6u64 << 30);
        let excluding_old = (16u64 << 30, 6u64 << 30);
        assert!(shortfall_for(claim, raw_available).needs_yield());
        assert!(!shortfall_for(claim, excluding_old).needs_yield());
    }

    #[test]
    fn a_shortfall_in_ram_asks_too() {
        // Ollama's unload frees RAM as well as VRAM, so a RAM-short plan has
        // the same reason to ask as a VRAM-short one.
        let shortfall = shortfall_for((4 << 30, 40 << 30), (8 << 30, 32 << 30));
        assert_eq!(shortfall.vram_bytes, 0);
        assert_eq!(shortfall.ram_bytes, 8 << 30);
        assert!(shortfall.needs_yield());
    }

    #[tokio::test]
    async fn ollama_unloads_every_loaded_model_and_records_the_moved_reading() {
        let free = Arc::new(AtomicU64::new(1024));
        let transport = FakeTransport::with_models(&["qwen3:32b"], true);
        transport.set_free_after_unload(free.clone(), 8192);
        let yielder = PeerEngineYielder::new(vec![ollama()], probe(free.clone()))
            .with_transport(transport.clone());

        let report = yielder
            .yield_for(Shortfall {
                vram_bytes: 6 << 30,
                ram_bytes: 0,
            })
            .await;
        let calls = transport.calls();
        assert!(calls.iter().any(|call| call.contains("keep_alive")));
        assert_eq!(report.events.len(), 1);
        assert_eq!(report.events[0].outcome, YieldOutcome::Unloaded);
        assert!(report.events[0].vram_moved);
        assert!(!report.events[0].timed_out);
        assert!(report.sufficient);
        assert_eq!(report.released(), vec!["ollama"]);
    }

    #[tokio::test]
    async fn an_idle_peer_is_nothing_to_unload_not_yielded() {
        let free = Arc::new(AtomicU64::new(1024));
        let transport = FakeTransport::with_models(&[], true);
        let yielder = PeerEngineYielder::new(vec![ollama()], probe(free.clone()))
            .with_transport(transport.clone());
        let report = yielder
            .yield_for(Shortfall {
                vram_bytes: 6 << 30,
                ram_bytes: 0,
            })
            .await;
        assert_eq!(report.events[0].outcome, YieldOutcome::NothingToUnload);
        assert_eq!(report.events[0].bytes_freed, 0);
        assert!(report.released().is_empty());
        assert!(!report.sufficient);
    }

    #[tokio::test]
    async fn a_release_that_does_not_move_the_card_records_vram_moved_false() {
        // The WDDM case: the peer says it unloaded and the free count stays
        // put. It must not be reported as a yield.
        let free = Arc::new(AtomicU64::new(1024));
        let transport = FakeTransport::with_models(&["qwen3:32b"], true);
        let yielder = PeerEngineYielder::new(vec![ollama()], probe(free.clone()))
            .with_transport(transport);
        let report = yielder
            .yield_for(Shortfall {
                vram_bytes: 6 << 30,
                ram_bytes: 0,
            })
            .await;
        assert_eq!(report.events[0].outcome, YieldOutcome::Unloaded);
        assert!(!report.events[0].vram_moved);
        assert_eq!(report.events[0].bytes_freed, 0);
        assert!(report.released().is_empty(), "no bytes moved, so nothing was released");
        assert!(!report.sufficient);
    }

    #[tokio::test]
    async fn a_declined_peer_is_never_asked_and_the_refusal_names_its_flag() {
        let free = Arc::new(AtomicU64::new(1024));
        let transport = FakeTransport::free();
        let yielder = PeerEngineYielder::new(
            vec![PeerSettings {
                kind: PeerKind::LlamaServer,
                base_url: "http://127.0.0.1:8423".into(),
                port: 8423,
                allow_unload: false,
                allow_process_stop: false,
            }],
            probe(free),
        )
        .with_transport(transport.clone());

        let report = yielder
            .yield_for(Shortfall {
                vram_bytes: 6 << 30,
                ram_bytes: 0,
            })
            .await;
        assert_eq!(report.events[0].outcome, YieldOutcome::Declined);
        assert!(transport.calls().is_empty(), "no unload attempt was made");
        let hints = report.refusal_hints();
        assert_eq!(hints.len(), 1);
        assert!(hints[0].contains("llama_server"), "{hints:?}");
        assert!(hints[0].contains("port 8423"), "{hints:?}");
        assert!(hints[0].contains("--yield-llama-server"), "{hints:?}");
    }

    #[tokio::test]
    async fn an_enabled_process_peer_is_stopped_with_name_and_port() {
        let free = Arc::new(AtomicU64::new(1024));
        let transport = FakeTransport::free();
        let yielder = PeerEngineYielder::new(
            vec![PeerSettings {
                kind: PeerKind::LlamaServer,
                base_url: "http://127.0.0.1:8423".into(),
                port: 8423,
                allow_unload: false,
                allow_process_stop: true,
            }],
            probe(free),
        )
        .with_transport(transport.clone());
        let report = yielder
            .yield_for(Shortfall {
                vram_bytes: 6 << 30,
                ram_bytes: 0,
            })
            .await;
        assert_eq!(report.events[0].method, YieldMethod::ProcessStop);
        assert!(transport.calls().iter().any(|call| call == "STOP llama-server 8423"));
    }

    #[tokio::test]
    async fn an_unreachable_peer_is_recorded_not_fatal() {
        let free = Arc::new(AtomicU64::new(1024));
        let yielder = PeerEngineYielder::new(vec![ollama()], probe(free))
            .with_transport(FakeTransport::unreachable());
        let report = yielder
            .yield_for(Shortfall {
                vram_bytes: 6 << 30,
                ram_bytes: 0,
            })
            .await;
        assert_eq!(report.events[0].outcome, YieldOutcome::Unreachable);
        assert!(!report.sufficient);
    }

    #[tokio::test]
    async fn a_sufficient_reading_asks_nobody() {
        let free = Arc::new(AtomicU64::new(8192));
        let transport = FakeTransport::free();
        let yielder = PeerEngineYielder::new(vec![ollama()], probe(free.clone()))
            .with_transport(transport.clone());
        let report = yielder
            .yield_for(Shortfall {
                vram_bytes: 0,
                ram_bytes: 0,
            })
            .await;
        assert!(report.sufficient);
        assert!(report.events.is_empty());
        assert!(transport.calls().is_empty());
        assert!(report.row_warnings().is_empty());
    }

    #[test]
    fn the_row_carries_structured_events_not_a_sentence() {
        let report = YieldReport {
            needed_vram_bytes: 6 << 30,
            needed_ram_bytes: 0,
            free_vram_before_bytes: 1 << 30,
            free_vram_after_bytes: 8 << 30,
            sufficient: true,
            events: vec![PeerYieldEvent {
                peer: PeerKind::Ollama,
                port: 11434,
                method: YieldMethod::ApiUnload,
                outcome: YieldOutcome::Unloaded,
                bytes_freed: 7 << 30,
                vram_free_before_bytes: 1 << 30,
                vram_free_after_bytes: 8 << 30,
                vram_moved: true,
                timed_out: false,
                detail: "1 model(s) released".into(),
            }],
        };
        let lines = report.row_warnings();
        let json_line = lines
            .iter()
            .find(|line| line.starts_with("peer_yield_json:"))
            .expect("the structured line");
        let parsed: serde_json::Value =
            serde_json::from_str(json_line.trim_start_matches("peer_yield_json:")).unwrap();
        assert_eq!(parsed["events"][0]["peer"], "ollama");
        assert_eq!(parsed["events"][0]["outcome"], "unloaded");
        assert_eq!(parsed["events"][0]["bytes_freed"], 7u64 << 30);
        assert_eq!(parsed["released"][0], "ollama");
    }
}
