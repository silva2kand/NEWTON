//! Opt-in graceful yield of peer engines before Newton admits a memory claim.
//!
//! The problem this solves is measured, not hypothetical: with another engine
//! holding the card, a load's READY time ran ~1.7x and TTFT ~1.3x slower
//! (docs/ops/paired-card-experiment-2026-12-14.json), and under WDDM the two
//! engines evict each other's pages instead of failing cleanly.
//!
//! Four rules decide the shape:
//!
//! 1. **Unload before stop.** Ollama and LM Studio release a model and keep
//!    serving; a stopped `llama-server` does not come back on its own, so
//!    stopping a process is opt-in per peer and off by default.
//! 2. **Identify by name and port, never by VRAM reading.** Per-process VRAM
//!    is unreliable under WDDM (`nvidia-smi --query-compute-apps` yields N/A
//!    or zero for processes that are genuinely holding memory). A peer is
//!    whatever answers on its configured endpoint.
//! 3. **Both resources are measured.** A peer holds RAM as well as VRAM, and a
//!    RAM-short admission has the same reason to ask. An event that only
//!    looked at the card would call a successful RAM release a failure.
//! 4. **Say what happened.** Declined (not attempted), Unreachable, Nothing to
//!    unload, Unloaded (with whether each resource actually moved), and Failed
//!    (attempted, did not release, with a typed reason) are five different
//!    facts, and the row keeps them apart.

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

/// The stable, versioned key the machine-readable report is written under
/// inside the row's `warnings_json`. Versioned so a schema change is
/// distinguishable from a parse failure, and written and read by this one
/// module so a second parser cannot drift from it.
pub const ROW_KEY: &str = "peer_yield.v1:";

/// The peers Newton knows how to ask. The list is closed on purpose: each arm
/// carries a specific release mechanism, not a guess at one.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PeerKind {
    Ollama,
    LmStudio,
    LlamaServer,
    FreeToken,
    /// A process the operator names by image and port. It carries no release
    /// mechanism Newton trusts -- it is report-only -- so it is always `known`
    /// and is never stopped. This is how the engine actually holding the card
    /// gets onto the list when it is not one of the four above.
    Process,
}

impl PeerKind {
    pub fn as_str(self) -> &'static str {
        match self {
            PeerKind::Ollama => "ollama",
            PeerKind::LmStudio => "lmstudio",
            PeerKind::LlamaServer => "llama_server",
            PeerKind::FreeToken => "freetoken",
            PeerKind::Process => "process",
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

    /// The flag that would let an operator allow this peer to be stopped. A
    /// refusal names it, so the message is actionable instead of decorative.
    pub fn allow_stop_flag(self) -> &'static str {
        match self {
            PeerKind::LlamaServer => "--yield-llama-server",
            PeerKind::FreeToken => "--yield-freetoken",
            _ => "--yield-allow-process-stop",
        }
    }
}

/// What the operator allowed for one peer. Three states, and `known` is the
/// default: a peer named on the command line is on the list and is reported on
/// a refusal, but nothing is asked of it, so naming a peer you do not want
/// touched is useful on its own. `yield` is the state that can stop or unload.
/// `off` is a peer that is not configured at all.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PeerState {
    /// Read-only: liveness is checked, nothing is released, and the peer is
    /// named in `peer_yield_hints` when a refusal leaves no next step.
    #[default]
    Known,
    /// The peer may be asked to release: unloaded, or stopped when the
    /// operator allowed process stop.
    Yield,
    /// Not a peer: not on the list and not reported.
    Off,
}

impl PeerState {
    pub fn as_str(self) -> &'static str {
        match self {
            PeerState::Known => "known",
            PeerState::Yield => "yield",
            PeerState::Off => "off",
        }
    }
}

/// One peer, as the operator configured it. `allow_process_stop` defaults to
/// false everywhere: killing another application's engine takes that
/// application's session down with it. Both permissions are part of the
/// persisted settings, not daemon-only flags. `state` decides whether a
/// release is attempted at all; the permissions decide which method is used
/// when it is.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct PeerSettings {
    pub kind: PeerKind,
    pub base_url: String,
    pub port: u16,
    pub allow_unload: bool,
    pub allow_process_stop: bool,
    /// The process image a generic `process` peer was named with. None for the
    /// closed-list kinds, whose image is implied by the kind.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub image: Option<String>,
    /// What the operator allowed. A row written before this field existed has
    /// no value for it, so the permissions decide: a permission means the peer
    /// was a yielder (`yield`), no permission means it is `known`.
    pub state: PeerState,
}

/// A row read back from the settings table. `state` is optional because a row
/// written before the three states existed does not have one; an upgrade must
/// not turn a peer the operator allowed to stop into a read-only peer.
impl<'de> Deserialize<'de> for PeerSettings {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        #[derive(Deserialize)]
        struct Row {
            kind: PeerKind,
            base_url: String,
            port: u16,
            allow_unload: bool,
            #[serde(default)]
            allow_process_stop: bool,
            #[serde(default)]
            image: Option<String>,
            #[serde(default)]
            state: Option<PeerState>,
        }

        let row = Row::deserialize(deserializer)?;
        let state = row.state.unwrap_or_else(|| {
            // Only a permission this peer can act on makes it a yielder: an
            // Ollama peer acts on `allow_unload`, a llama-server peer acts on
            // `allow_process_stop`. A permission that does not apply leaves the
            // peer known instead of a yield that always declines.
            let applies = if row.kind.has_graceful_unload() {
                row.allow_unload
            } else {
                row.allow_process_stop
            };
            if applies {
                PeerState::Yield
            } else {
                PeerState::Known
            }
        });
        Ok(PeerSettings {
            kind: row.kind,
            base_url: row.base_url,
            port: row.port,
            allow_unload: row.allow_unload,
            allow_process_stop: row.allow_process_stop,
            image: row.image,
            state,
        })
    }
}

impl PeerSettings {
    /// The peer may be unloaded through its API when it has one, and is known
    /// only when it has no unload API and no permission to stop it.
    pub fn unload_only(kind: PeerKind, base_url: &str, port: u16) -> Self {
        Self {
            kind,
            base_url: base_url.trim_end_matches('/').to_string(),
            port,
            allow_unload: true,
            allow_process_stop: false,
            image: None,
            state: if kind.has_graceful_unload() {
                PeerState::Yield
            } else {
                PeerState::Known
            },
        }
    }

    /// A peer that is on the list and is never asked to release.
    pub fn read_only(kind: PeerKind, base_url: &str, port: u16) -> Self {
        Self {
            kind,
            base_url: base_url.trim_end_matches('/').to_string(),
            port,
            allow_unload: false,
            allow_process_stop: false,
            image: None,
            state: PeerState::Known,
        }
    }

    /// A process the operator named by image and port: on the list, reported
    /// on a refusal, never asked and never stopped. There is no constructor
    /// that makes one actionable, because Newton has no ownership check it
    /// trusts for an arbitrary image.
    pub fn reported_process(image: &str, port: u16) -> Self {
        Self {
            kind: PeerKind::Process,
            base_url: format!("http://127.0.0.1:{port}"),
            port,
            allow_unload: false,
            allow_process_stop: false,
            image: Some(image.to_string()),
            state: PeerState::Known,
        }
    }

    pub fn with_process_stop(mut self) -> Self {
        self.allow_process_stop = true;
        self.state = PeerState::Yield;
        self
    }

    /// Whether a release can actually be attempted: the state says `yield`
    /// and the permission applies to this peer's release path. A llama-server
    /// peer with only `allow_unload` has no unload API, so it is not
    /// actionable; the migration below keeps such a row `known` rather than
    /// promising a yield that cannot happen.
    pub fn is_actionable(&self) -> bool {
        self.state == PeerState::Yield
            && if self.kind.has_graceful_unload() {
                self.allow_unload
            } else {
                self.allow_process_stop
            }
    }

    /// Whether this peer is worth keeping: a `known` peer does no release, but
    /// it is the peer a refusal names, so it stays on the list.
    pub fn is_reported(&self) -> bool {
        self.state != PeerState::Off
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
    /// The operator has not enabled a method this peer supports; no unload
    /// was attempted (a liveness-only reachability check may have run).
    Declined,
    /// The peer is not answering on its configured endpoint.
    Unreachable,
    /// The peer answered and had nothing loaded: no bytes were released.
    NothingToUnload,
    /// The peer ran its release path. Whether each resource moved is on the
    /// event, not assumed.
    Unloaded,
    /// The peer was attempted and did not release. `failure` says why.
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

/// Why a peer's release path failed. Typed so a caller can act on it and a row
/// can be read without parsing prose.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", tag = "kind")]
pub enum PeerError {
    Timeout,
    HttpError { status: u16 },
    CliError { code: i32 },
    /// No process was listening on the configured port.
    ProcessNotFound,
    /// The port is owned by a different image than the one configured.
    IdentityMismatch,
    /// Process stop is Windows-only in v1; other platforms decline it.
    UnsupportedPlatform,
    Other { detail: String },
}

impl PeerError {
    pub fn as_str(&self) -> &'static str {
        match self {
            PeerError::Timeout => "timeout",
            PeerError::HttpError { .. } => "http_error",
            PeerError::CliError { .. } => "cli_error",
            PeerError::ProcessNotFound => "process_not_found",
            PeerError::IdentityMismatch => "identity_mismatch",
            PeerError::UnsupportedPlatform => "unsupported_platform",
            PeerError::Other { .. } => "other",
        }
    }
}

impl std::fmt::Display for PeerError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            PeerError::Timeout => write!(f, "timeout"),
            PeerError::HttpError { status } => write!(f, "HTTP {status}"),
            PeerError::CliError { code } => write!(f, "CLI exit {code}"),
            PeerError::ProcessNotFound => write!(f, "no process on the configured port"),
            PeerError::IdentityMismatch => write!(f, "the port is owned by another image"),
            PeerError::UnsupportedPlatform => write!(f, "process stop is not supported on this platform"),
            PeerError::Other { detail } => write!(f, "{detail}"),
        }
    }
}

/// Which resource a claim was short of. Refusal wording depends on it: a peer
/// that could free RAM is named for RAM, not for the card.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Resource {
    Vram,
    Ram,
    Both,
}

impl Resource {
    pub fn as_str(self) -> &'static str {
        match self {
            Resource::Vram => "VRAM",
            Resource::Ram => "RAM",
            Resource::Both => "memory",
        }
    }
}

/// One peer's attempt, with both readings and whether each resource moved.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PeerYieldEvent {
    pub peer: PeerKind,
    pub port: u16,
    /// The image a generic process peer was named with. Present only for
    /// `process`, where the kind alone does not say which engine holds
    /// memory.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub image: Option<String>,
    pub method: YieldMethod,
    pub outcome: YieldOutcome,
    /// Present only for `Failed`, and the reason is typed.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub failure: Option<PeerError>,
    pub bytes_freed_vram: u64,
    pub bytes_freed_ram: u64,
    pub vram_free_before_bytes: u64,
    pub vram_free_after_bytes: u64,
    pub ram_free_before_bytes: u64,
    pub ram_free_after_bytes: u64,
    pub vram_moved: bool,
    pub ram_moved: bool,
    /// True when the peer's release path hit the settle bound.
    pub timed_out: bool,
    /// Whether a release was actually attempted. A known peer is reported, not
    /// asked, so its `unreachable` means "not there", not "did not answer" --
    /// the hint layer reads this to keep a stopped engine out of the holders.
    #[serde(default)]
    pub asked: bool,
    pub detail: String,
}

impl PeerYieldEvent {
    /// The name a refusal shows: the image for a generic process peer, the
    /// kind for the closed-list peers whose image the kind already implies.
    pub fn display_name(&self) -> String {
        self.image
            .clone()
            .unwrap_or_else(|| self.peer.as_str().to_string())
    }

    pub fn row_line(&self) -> String {
        format!(
            "peer_yield: {} :{} {} {} (vram {}->{} MiB moved={}, ram {}->{} MiB moved={}, timed_out={}){}",
            self.display_name(),
            self.port,
            match self.method {
                YieldMethod::ApiUnload => "api_unload",
                YieldMethod::ProcessStop => "process_stop",
            },
            match (&self.outcome, &self.failure) {
                (YieldOutcome::Failed, Some(failure)) =>
                    format!("{} ({})", self.outcome.as_str(), failure),
                _ => self.outcome.as_str().to_string(),
            },
            self.vram_free_before_bytes / (1024 * 1024),
            self.vram_free_after_bytes / (1024 * 1024),
            self.vram_moved,
            self.ram_free_before_bytes / (1024 * 1024),
            self.ram_free_after_bytes / (1024 * 1024),
            self.ram_moved,
            self.timed_out,
            if self.detail.is_empty() {
                String::new()
            } else {
                format!(": {}", self.detail)
            }
        )
    }

    /// The refusal sentence an operator can act on. `resource` is what the
    /// claim was short of, so a RAM refusal says "holding RAM".
    pub fn refusal_hint(&self, resource: Resource) -> Option<String> {
        let what = resource.as_str();
        match self.outcome {
            YieldOutcome::Declined => Some(match &self.failure {
                Some(PeerError::UnsupportedPlatform) => format!(
                    "{} on port {} may be holding {}: process stop is not supported on this platform, so it has to be freed manually",
                    self.display_name(),
                    self.port,
                    what
                ),
                _ if self.peer == PeerKind::Process => format!(
                    "{} on port {} may be holding {}: Newton only reports this process, it never stops it -- free it in its own app",
                    self.display_name(),
                    self.port,
                    what
                ),
                _ => format!(
                    "{} on port {} may be holding {}: add {} (or free it manually)",
                    self.peer.as_str(),
                    self.port,
                    what,
                    self.peer.allow_stop_flag()
                ),
            }),
            YieldOutcome::Failed => Some(format!(
                "{} on port {} could not be released ({}) while holding {}",
                self.display_name(),
                self.port,
                self.failure
                    .as_ref()
                    .map(ToString::to_string)
                    .unwrap_or_else(|| "unknown error".into()),
                what
            )),
            YieldOutcome::NothingToUnload => Some(format!(
                "{} on port {} had nothing loaded",
                self.display_name(),
                self.port
            )),
            YieldOutcome::Unreachable => Some(format!(
                "{} on port {} did not answer",
                self.display_name(),
                self.port
            )),
            YieldOutcome::Unloaded => None,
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
    pub free_ram_before_bytes: u64,
    pub free_ram_after_bytes: u64,
    pub sufficient: bool,
    pub events: Vec<PeerYieldEvent>,
}

impl YieldReport {
    /// What the claim was short of, which decides whether a release counts and
    /// how a refusal is worded.
    pub fn resource(&self) -> Resource {
        match (self.needed_vram_bytes > 0, self.needed_ram_bytes > 0) {
            (true, true) => Resource::Both,
            (true, false) => Resource::Vram,
            (false, true) => Resource::Ram,
            (false, false) => Resource::Vram,
        }
    }

    /// Whether this event released what the claim was short of. A RAM-short
    /// admission counts a release that moved RAM and left the card alone;
    /// when both were short, both must move.
    pub fn released_event(&self, event: &PeerYieldEvent) -> bool {
        match self.resource() {
            Resource::Vram => event.vram_moved,
            Resource::Ram => event.ram_moved,
            Resource::Both => event.vram_moved && event.ram_moved,
        }
    }

    pub fn released(&self) -> Vec<&'static str> {
        self.events
            .iter()
            .filter(|event| event.outcome == YieldOutcome::Unloaded && self.released_event(event))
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

    pub fn failed(&self) -> Vec<&'static str> {
        self.events
            .iter()
            .filter(|event| event.outcome == YieldOutcome::Failed)
            .map(|event| event.peer.as_str())
            .collect()
    }

    pub fn row_json(&self) -> serde_json::Value {
        serde_json::json!({
            "version": 1,
            "resource": self.resource().as_str(),
            "needed_vram_bytes": self.needed_vram_bytes,
            "needed_ram_bytes": self.needed_ram_bytes,
            "free_vram_before_bytes": self.free_vram_before_bytes,
            "free_vram_after_bytes": self.free_vram_after_bytes,
            "free_ram_before_bytes": self.free_ram_before_bytes,
            "free_ram_after_bytes": self.free_ram_after_bytes,
            "sufficient": self.sufficient,
            "released": self.released(),
            "declined": self.declined(),
            "failed": self.failed(),
            "events": self.events,
        })
    }

    pub fn row_warnings(&self) -> Vec<String> {
        if self.events.is_empty() {
            return Vec::new();
        }
        let mut lines = vec![format!("{ROW_KEY}{}", self.row_json())];
        lines.extend(self.events.iter().map(PeerYieldEvent::row_line));
        lines
    }

    pub fn refusal_hints(&self) -> Vec<String> {
        let resource = self.resource();
        self.events
            .iter()
            .filter_map(|event| event.refusal_hint(resource))
            .collect()
    }

    /// The machine-readable half of a refusal: the resource the claim was short
    /// of, the shortfall, and one holder per peer that could give memory back.
    /// A client reads `holders[0].flag` and offers one button; without this it
    /// has the refusal text and nothing to act on. None when no peer is worth
    /// naming: a peer that had nothing loaded holds nothing.
    pub fn refusal_hints_json(&self) -> Option<serde_json::Value> {
        let holders: Vec<serde_json::Value> = self
            .events
            .iter()
            .filter_map(|event| {
                let (method, flag) = match (event.outcome, event.peer) {
                    (YieldOutcome::Declined, peer) if peer == PeerKind::Process => {
                        ("reported_only", None)
                    }
                    (YieldOutcome::Declined, peer) => {
                        if peer.has_graceful_unload() {
                            ("unload_available_but_disabled", None)
                        } else {
                            (
                                "process_stop_available_but_disabled",
                                Some(format!(
                                    "{} http://127.0.0.1:{} --yield-allow-process-stop",
                                    peer.allow_stop_flag(),
                                    event.port
                                )),
                            )
                        }
                    }
                    (YieldOutcome::Failed, _) => ("attempt_failed", None),
                    // A peer that was never asked and does not answer holds
                    // nothing Newton can name: a stopped engine is not a
                    // holder, and offering it would give a client a button
                    // for a process that is already gone. The row keeps it.
                    (YieldOutcome::Unreachable, _) if !event.asked => return None,
                    (YieldOutcome::Unreachable, _) => ("peer_unreachable", None),
                    // It answered and holds nothing, or it released already.
                    (YieldOutcome::NothingToUnload, _) | (YieldOutcome::Unloaded, _) => {
                        return None
                    }
                };
                let mut holder = serde_json::json!({
                    "peer": event.peer.as_str(),
                    "port": event.port,
                    "name": event.image.clone().or_else(|| {
                        event.peer.process_image().map(str::to_string)
                    }),
                    "method": method,
                });
                if let Some(flag) = flag {
                    holder["flag"] = serde_json::json!(flag);
                }
                Some(holder)
            })
            .collect();
        if holders.is_empty() {
            return None;
        }
        Some(serde_json::json!({
            "resource": match self.resource() {
                Resource::Vram => "vram",
                Resource::Ram => "ram",
                Resource::Both => "memory",
            },
            "shortfall_bytes": {
                "vram": self.needed_vram_bytes,
                "ram": self.needed_ram_bytes,
            },
            "holders": holders,
        }))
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
    async fn get_json(&self, url: &str) -> Result<String, PeerError>;
    async fn post_json(&self, url: &str, body: serde_json::Value) -> Result<String, PeerError>;
    async fn run_program(&self, program: &str, args: &[String]) -> Result<String, PeerError>;
    async fn stop_process(&self, image: &str, port: u16) -> Result<String, PeerError>;
    /// Whether anything still listens on the port. `taskkill` returns when the
    /// kill is sent, not when the process is gone, so this is what confirms a
    /// stop before the memory reading is taken.
    async fn port_listening(&self, port: u16) -> Result<bool, PeerError>;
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

    fn http_error(error: reqwest::Error) -> PeerError {
        if error.is_timeout() {
            PeerError::Timeout
        } else {
            PeerError::Other {
                detail: error.to_string(),
            }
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
    async fn get_json(&self, url: &str) -> Result<String, PeerError> {
        let response = self.client.get(url).send().await.map_err(Self::http_error)?;
        if !response.status().is_success() {
            return Err(PeerError::HttpError {
                status: response.status().as_u16(),
            });
        }
        response.text().await.map_err(Self::http_error)
    }

    async fn post_json(&self, url: &str, body: serde_json::Value) -> Result<String, PeerError> {
        let response = self
            .client
            .post(url)
            .json(&body)
            .send()
            .await
            .map_err(Self::http_error)?;
        if !response.status().is_success() {
            return Err(PeerError::HttpError {
                status: response.status().as_u16(),
            });
        }
        response.text().await.map_err(Self::http_error)
    }

    async fn run_program(&self, program: &str, args: &[String]) -> Result<String, PeerError> {
        let output = tokio::process::Command::new(program)
            .args(args)
            .output()
            .await
            .map_err(|error| {
                if error.kind() == std::io::ErrorKind::NotFound {
                    PeerError::ProcessNotFound
                } else {
                    PeerError::Other {
                        detail: error.to_string(),
                    }
                }
            })?;
        if !output.status.success() {
            let code = output.status.code().unwrap_or(-1);
            let stderr = String::from_utf8_lossy(&output.stderr).trim().to_string();
            if stderr.contains("no listening process") {
                return Err(PeerError::ProcessNotFound);
            }
            if stderr.contains("is owned by") {
                return Err(PeerError::IdentityMismatch);
            }
            return Err(PeerError::CliError { code });
        }
        Ok(String::from_utf8_lossy(&output.stdout).trim().to_string())
    }

    async fn stop_process(&self, image: &str, port: u16) -> Result<String, PeerError> {
        self.run_program(
            "powershell",
            &[
                "-NoProfile".to_string(),
                "-Command".to_string(),
                stop_process_script(image, port),
            ],
        )
        .await
    }

    async fn port_listening(&self, port: u16) -> Result<bool, PeerError> {
        let script = format!(
            "$c = Get-NetTCPConnection -LocalPort {port} -State Listen -ErrorAction SilentlyContinue;              if ($c) {{ 'listening' }} else {{ 'free' }}"
        );
        let output = self
            .run_program(
                "powershell",
                &["-NoProfile".to_string(), "-Command".to_string(), script],
            )
            .await?;
        Ok(output.contains("listening"))
    }
}

/// The stop script, named so the tree-kill test exercises exactly what
/// production runs. It refuses unless the port is owned by the configured
/// image, and it takes the whole tree: a `llama-server` that spawns children
/// leaves them holding memory if only the parent dies.
pub(crate) fn stop_process_script(image: &str, port: u16) -> String {
    format!(
        "$c = Get-NetTCPConnection -LocalPort {port} -State Listen -ErrorAction SilentlyContinue;          if (-not $c) {{ [Console]::Error.WriteLine('no listening process on port {port}'); exit 3 }}          $killed = @();          foreach ($p in ($c.OwningProcess | Sort-Object -Unique)) {{            $proc = Get-Process -Id $p -ErrorAction SilentlyContinue;            if ($proc -and $proc.ProcessName -like '{image}') {{              & taskkill.exe /PID $p /T /F | Out-Null;              if ($LASTEXITCODE -eq 0) {{ $killed += \"$($proc.ProcessName)/$p\" }}            }}            else {{ [Console]::Error.WriteLine(\"port {port} is owned by $($proc.ProcessName)/$p, not {image}\"); exit 4 }} }}          if ($killed.Count -eq 0) {{ [Console]::Error.WriteLine('nothing was stopped'); exit 5 }}          \"stopped the tree: $($killed -join ', ')\""
    )
}

/// Process stop is Windows-only in v1: the identity check and the tree kill
/// are `Get-NetTCPConnection` + `taskkill`.
pub fn platform_supports_process_stop() -> bool {
    cfg!(windows)
}

/// The yielder itself. Held by `AppState`; `None` means the feature is off,
/// which is the default.
pub struct PeerEngineYielder {
    peers: Vec<PeerSettings>,
    transport: Arc<dyn PeerTransport>,
    probe: HardwareProbe,
    /// Windows-only in v1. Held as a field so the decline branch is testable
    /// on any platform rather than only where it fires.
    platform_supports_process_stop: bool,
    /// Whether a known peer's port is probed before it is named as a holder.
    /// A field so a test can keep a known peer on a port it does not own.
    check_known_liveness: bool,
    /// How long a release and the poll after it may take. A field so tests do
    /// not spend the production bound.
    settle: Duration,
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
            platform_supports_process_stop: platform_supports_process_stop(),
            check_known_liveness: true,
            settle: PEER_SETTLE,
        }
    }

    pub fn with_transport(mut self, transport: Arc<dyn PeerTransport>) -> Self {
        self.transport = transport;
        self
    }

    pub fn with_settle(mut self, settle: Duration) -> Self {
        self.settle = settle;
        self
    }

    /// Test-only: keep a known peer listed even when nothing listens on its
    /// port, for the tests that assert the report shape rather than liveness.
    pub fn with_known_liveness(mut self, check: bool) -> Self {
        self.check_known_liveness = check;
        self
    }

    /// Test-only: pretend this platform cannot stop processes.
    pub fn with_process_stop_support(mut self, supported: bool) -> Self {
        self.platform_supports_process_stop = supported;
        self
    }

    pub fn peers(&self) -> &[PeerSettings] {
        &self.peers
    }

    /// Whether anything accepts a connection on the port. Bounded so a
    /// firewalled port cannot hold an admission.
    async fn port_open(&self, port: u16) -> bool {
        let address = std::net::SocketAddr::from(([127, 0, 0, 1], port));
        matches!(
            tokio::time::timeout(
                Duration::from_millis(400),
                tokio::net::TcpStream::connect(address)
            )
            .await,
            Ok(Ok(_))
        )
    }

    async fn free_memory(&self) -> Option<(u64, u64)> {
        (self.probe)().await.ok().map(|info| {
            let snapshot = HardwareSnapshot::from_hardware(&info);
            (snapshot.vram_free, snapshot.ram_available)
        })
    }

    /// The reading after a release, with the bounded WDDM settle: three looks,
    /// half a second apart, then whatever it is.
    async fn settled(&self, before: (u64, u64)) -> (u64, u64) {
        let mut reading = self.free_memory().await.unwrap_or(before);
        if reading != before {
            return reading;
        }
        for _ in 0..PROBE_SETTLE_ATTEMPTS {
            tokio::time::sleep(PROBE_SETTLE_INTERVAL).await;
            reading = self.free_memory().await.unwrap_or(reading);
            if reading != before {
                return reading;
            }
        }
        reading
    }

    /// Ask peers, in configured order, until both resources satisfy the
    /// shortfall or the list is exhausted.
    pub async fn yield_for(&self, shortfall: Shortfall) -> YieldReport {
        let before = self.free_memory().await.unwrap_or((0, 0));
        let mut report = YieldReport {
            needed_vram_bytes: shortfall.vram_bytes,
            needed_ram_bytes: shortfall.ram_bytes,
            free_vram_before_bytes: before.0,
            free_vram_after_bytes: before.0,
            free_ram_before_bytes: before.1,
            free_ram_after_bytes: before.1,
            sufficient: !shortfall.needs_yield(),
            events: Vec::new(),
        };
        if !shortfall.needs_yield() {
            return report;
        }
        for peer in &self.peers {
            let free_before = (report.free_vram_after_bytes, report.free_ram_after_bytes);
            let (outcome, failure, detail, timed_out) = self.ask(peer).await;
            let free_after = self.settled(free_before).await;
            let event = PeerYieldEvent {
                peer: peer.kind,
                port: peer.port,
                image: peer.image.clone(),
                method: if peer.kind.has_graceful_unload() {
                    YieldMethod::ApiUnload
                } else {
                    YieldMethod::ProcessStop
                },
                outcome,
                failure,
                bytes_freed_vram: free_after.0.saturating_sub(free_before.0),
                bytes_freed_ram: free_after.1.saturating_sub(free_before.1),
                vram_free_before_bytes: free_before.0,
                vram_free_after_bytes: free_after.0,
                ram_free_before_bytes: free_before.1,
                ram_free_after_bytes: free_after.1,
                vram_moved: free_after.0 > free_before.0,
                ram_moved: free_after.1 > free_before.1,
                timed_out,
                asked: peer.state == PeerState::Yield,
                detail,
            };
            report.events.push(event);
            report.free_vram_after_bytes = free_after.0;
            report.free_ram_after_bytes = free_after.1;
            let vram_ok = free_after.0 >= shortfall.vram_bytes;
            let ram_ok = free_after.1 >= shortfall.ram_bytes;
            if vram_ok && ram_ok {
                report.sufficient = true;
                break;
            }
        }
        report
    }

    /// One peer's release path. Returns (outcome, typed failure, detail, timed_out).
    async fn ask(
        &self,
        peer: &PeerSettings,
    ) -> (YieldOutcome, Option<PeerError>, String, bool) {
        // A known peer is named, never asked. The refusal it makes possible
        // comes with a hint that names the flag which would let Newton ask.
        // A port with no listener holds nothing, so a known peer is only a
        // candidate holder while something accepts a connection there.
        // Naming a stopped engine in the hints would offer a button for a
        // process that is already gone. The probe is a TCP connect, not the
        // peer's API: a peer that is up but refusing requests still holds
        // memory, and it must still be named.
        if peer.state != PeerState::Yield {
            if self.check_known_liveness && !self.port_open(peer.port).await {
                return (
                    YieldOutcome::Unreachable,
                    None,
                    format!(
                        "read-only peer ({}): nothing is listening on port {}",
                        peer.state.as_str(),
                        peer.port
                    ),
                    false,
                );
            }
            return (
                YieldOutcome::Declined,
                None,
                format!(
                    "read-only peer ({}): no release is attempted",
                    peer.state.as_str()
                ),
                false,
            );
        }
        match peer.kind {
            PeerKind::Ollama => {
                if !peer.allow_unload {
                    return (
                        YieldOutcome::Declined,
                        None,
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
                        None,
                        "unload not enabled for this peer".into(),
                        false,
                    );
                }
                self.lmstudio_unload(peer).await
            }
            PeerKind::Process => (
                YieldOutcome::Declined,
                None,
                "a reported process peer has no release path Newton will use".into(),
                false,
            ),
            PeerKind::LlamaServer | PeerKind::FreeToken => {
                if !self.platform_supports_process_stop {
                    return (
                        YieldOutcome::Declined,
                        Some(PeerError::UnsupportedPlatform),
                        "process stop is Windows-only in v1; this peer has no unload API".into(),
                        false,
                    );
                }
                if !peer.allow_process_stop {
                    return (
                        YieldOutcome::Declined,
                        None,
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
    async fn ollama_unload(
        &self,
        peer: &PeerSettings,
    ) -> (YieldOutcome, Option<PeerError>, String, bool) {
        let models = match self.ollama_loaded(peer).await {
            Ok(models) => models,
            Err(error) => return (YieldOutcome::Unreachable, Some(error), String::new(), false),
        };
        if models.is_empty() {
            return (
                YieldOutcome::NothingToUnload,
                None,
                "no models loaded".into(),
                false,
            );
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
                return (
                    YieldOutcome::Failed,
                    Some(error.clone()),
                    format!("unload {model}: {error}"),
                    false,
                );
            }
        }
        let released = self.wait_until_ps_empty(peer).await;
        let timed_out = !released;
        (
            if timed_out {
                YieldOutcome::Failed
            } else {
                YieldOutcome::Unloaded
            },
            timed_out.then_some(PeerError::Timeout),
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

    async fn ollama_loaded(&self, peer: &PeerSettings) -> Result<Vec<String>, PeerError> {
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
        let deadline = Instant::now() + self.settle;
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
    async fn lmstudio_unload(
        &self,
        peer: &PeerSettings,
    ) -> (YieldOutcome, Option<PeerError>, String, bool) {
        if let Err(error) = self
            .transport
            .get_json(&format!("{}/v1/models", peer.base_url))
            .await
        {
            return (YieldOutcome::Unreachable, Some(error), String::new(), false);
        }
        match self
            .transport
            .run_program("lms", &["unload".to_string(), "--all".to_string()])
            .await
        {
            Ok(output) => (YieldOutcome::Unloaded, None, output, false),
            Err(error) => (
                YieldOutcome::Failed,
                Some(error.clone()),
                error.to_string(),
                false,
            ),
        }
    }

    async fn stop_peer_process(
        &self,
        peer: &PeerSettings,
    ) -> (YieldOutcome, Option<PeerError>, String, bool) {
        let Some(image) = peer.kind.process_image() else {
            return (
                YieldOutcome::Declined,
                None,
                "this peer has no process image".into(),
                false,
            );
        };
        match self.transport.stop_process(image, peer.port).await {
            Ok(detail) => {
                // The port closing is the evidence that the tree is gone; the
                // memory reading must not be taken before it.
                if self.wait_until_port_free(peer.port).await {
                    (YieldOutcome::Unloaded, None, detail, false)
                } else {
                    (
                        YieldOutcome::Failed,
                        Some(PeerError::Timeout),
                        format!("{detail}; the port stayed open after the stop"),
                        true,
                    )
                }
            }
            Err(error) => (
                YieldOutcome::Failed,
                Some(error.clone()),
                error.to_string(),
                false,
            ),
        }
    }

    /// Bounded confirmation that a stop actually freed the port.
    async fn wait_until_port_free(&self, port: u16) -> bool {
        let deadline = Instant::now() + self.settle;
        while Instant::now() < deadline {
            match self.transport.port_listening(port).await {
                Ok(false) => return true,
                Ok(true) => {}
                Err(_) => {}
            }
            tokio::time::sleep(PROBE_SETTLE_INTERVAL).await;
        }
        false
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
        post_failure: Option<PeerError>,
        stop_failure: Option<PeerError>,
        /// How many liveness checks still see the port open; the poll must
        /// outlast them.
        port_open_looks: usize,
        port_looks: Mutex<usize>,
        after_unload: Mutex<Option<(Arc<AtomicU64>, u64, Arc<AtomicU64>, u64)>>,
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

        fn failing_post(error: PeerError) -> Arc<Self> {
            Arc::new(Self {
                ps_models: Mutex::new(vec!["qwen3:32b".into()]),
                post_failure: Some(error),
                ..Default::default()
            })
        }

        fn failing_stop(error: PeerError) -> Arc<Self> {
            Arc::new(Self {
                stop_failure: Some(error),
                ..Default::default()
            })
        }

        fn set_after_unload(
            &self,
            vram: Arc<AtomicU64>,
            vram_mib: u64,
            ram: Arc<AtomicU64>,
            ram_mib: u64,
        ) {
            *self.after_unload.lock().unwrap() = Some((vram, vram_mib, ram, ram_mib));
        }

        fn calls(&self) -> Vec<String> {
            self.calls.lock().unwrap().clone()
        }
    }

    #[async_trait]
    impl PeerTransport for FakeTransport {
        async fn get_json(&self, url: &str) -> Result<String, PeerError> {
            self.calls.lock().unwrap().push(format!("GET {url}"));
            if self.unreachable {
                return Err(PeerError::Other {
                    detail: "connection refused".into(),
                });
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

        async fn post_json(&self, url: &str, body: serde_json::Value) -> Result<String, PeerError> {
            self.calls.lock().unwrap().push(format!("POST {url} {body}"));
            if let Some(error) = &self.post_failure {
                return Err(error.clone());
            }
            if self.unload_empties_ps {
                self.ps_models.lock().unwrap().clear();
            }
            if let Some((vram, vram_mib, ram, ram_mib)) = self.after_unload.lock().unwrap().as_ref()
            {
                vram.store(*vram_mib, Ordering::SeqCst);
                ram.store(*ram_mib, Ordering::SeqCst);
            }
            Ok("{\"done_reason\":\"unload\"}".into())
        }

        async fn run_program(&self, program: &str, args: &[String]) -> Result<String, PeerError> {
            self.calls
                .lock()
                .unwrap()
                .push(format!("RUN {program} {}", args.join(" ")));
            Ok("unloaded".into())
        }

        async fn stop_process(&self, image: &str, port: u16) -> Result<String, PeerError> {
            self.calls
                .lock()
                .unwrap()
                .push(format!("STOP {image} {port}"));
            if let Some(error) = &self.stop_failure {
                return Err(error.clone());
            }
            Ok("stopped the tree".into())
        }

        async fn port_listening(&self, port: u16) -> Result<bool, PeerError> {
            self.calls
                .lock()
                .unwrap()
                .push(format!("LISTEN? {port}"));
            // The first look still sees the port: a stop that takes effect is
            // not instant, which is exactly why the poll exists.
            let mut looks = self.port_looks.lock().unwrap();
            *looks += 1;
            let still_open = *looks <= self.port_open_looks;
            drop(looks);
            if !still_open {
                if let Some((vram, vram_mib, ram, ram_mib)) =
                    self.after_unload.lock().unwrap().as_ref()
                {
                    vram.store(*vram_mib, Ordering::SeqCst);
                    ram.store(*ram_mib, Ordering::SeqCst);
                }
            }
            Ok(still_open)
        }
    }

    fn probe(vram_mib: Arc<AtomicU64>, ram_mib: Arc<AtomicU64>) -> HardwareProbe {
        Arc::new(move || {
            let vram_mib = vram_mib.clone();
            let ram_mib = ram_mib.clone();
            Box::pin(async move {
                Ok(newton_core::HardwareInfo {
                    memory: newton_core::MemoryInfo {
                        total_bytes: 128 << 30,
                        available_bytes: ram_mib.load(Ordering::SeqCst) * 1024 * 1024,
                    },
                    gpus: vec![newton_core::GpuInfo {
                        vendor: newton_core::GpuVendor::Nvidia,
                        name: "test gpu".into(),
                        vram_total_bytes: Some(16 << 30),
                        vram_free_bytes: Some(vram_mib.load(Ordering::SeqCst) * 1024 * 1024),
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

    fn llama_server(allow_stop: bool) -> PeerSettings {
        let settings = PeerSettings {
            kind: PeerKind::LlamaServer,
            base_url: "http://127.0.0.1:8423".into(),
            port: 8423,
            allow_unload: false,
            allow_process_stop: false,
            image: None,
            state: PeerState::Known,
        };
        if allow_stop {
            settings.with_process_stop()
        } else {
            settings
        }
    }

    /// A row written before the state field existed carries only permissions.
    /// A permission means the peer was a yielder, so an upgrade keeps it.
    #[test]
    fn an_unversioned_row_with_a_permission_restores_to_yield() {
        let legacy = serde_json::json!({
            "kind": "llama_server",
            "base_url": "http://127.0.0.1:8620",
            "port": 8620,
            "allow_unload": true,
            "allow_process_stop": true,
        });
        let peer: PeerSettings =
            serde_json::from_value(legacy).expect("an old row still parses");
        assert_eq!(peer.state, PeerState::Yield);
        assert!(peer.allow_process_stop, "the permission survives the upgrade");
        assert!(peer.is_actionable(), "the peer may still be asked");
    }

    /// The permission matrix the migration must respect. A llama-server row
    /// with only `allow_unload` is `known`: it has no unload API, so a `yield`
    /// there would be a promise nothing can keep.
    #[test]
    fn an_unversioned_row_whose_permission_does_not_apply_stays_known() {
        let legacy = serde_json::json!({
            "kind": "llama_server",
            "base_url": "http://127.0.0.1:8620",
            "port": 8620,
            "allow_unload": true,
            "allow_process_stop": false,
        });
        let peer: PeerSettings =
            serde_json::from_value(legacy).expect("an old row still parses");
        assert_eq!(peer.state, PeerState::Known);
        assert!(!peer.is_actionable());

        // The other direction: an Ollama row that names only process stop.
        let legacy = serde_json::json!({
            "kind": "ollama",
            "base_url": "http://127.0.0.1:11434",
            "port": 11434,
            "allow_unload": false,
            "allow_process_stop": true,
        });
        let peer: PeerSettings =
            serde_json::from_value(legacy).expect("an old row still parses");
        assert_eq!(peer.state, PeerState::Known);
        assert!(!peer.is_actionable());
    }

    /// The explicit state wins over a permission left on the row: a `known`
    /// peer with a leftover `allow_process_stop` must not come back as `yield`.
    #[test]
    fn a_written_known_row_with_a_leftover_permission_reads_back_as_known() {
        let text = serde_json::json!({
            "kind": "llama_server",
            "base_url": "http://127.0.0.1:8620",
            "port": 8620,
            "allow_unload": true,
            "allow_process_stop": true,
            "state": "known",
        })
        .to_string();
        let peer: PeerSettings = serde_json::from_str(&text).expect("the row reads");
        assert_eq!(peer.state, PeerState::Known);
        assert!(!peer.is_actionable());
    }

    #[test]
    fn an_unversioned_row_without_a_permission_restores_to_known() {
        let legacy = serde_json::json!({
            "kind": "llama_server",
            "base_url": "http://127.0.0.1:8620",
            "port": 8620,
            "allow_unload": false,
            "allow_process_stop": false,
        });
        let peer: PeerSettings =
            serde_json::from_value(legacy).expect("an old row still parses");
        assert_eq!(peer.state, PeerState::Known);
        assert!(!peer.is_actionable(), "a read-only peer is never asked");
    }

    /// A written row carries its state, so a second read is not a guess.
    #[test]
    fn a_written_row_round_trips_its_state() {
        let peer = llama_server(true);
        let text = serde_json::to_string(&peer).expect("the row writes");
        assert!(text.contains("\"state\":\"yield\""), "{text}");
        let read: PeerSettings = serde_json::from_str(&text).expect("the row reads");
        assert_eq!(read, peer);

        // Every state writes, `known` included: an omitted `known` would let a
        // leftover permission resurrect `yield` on the next read.
        let known = PeerSettings::read_only(PeerKind::LlamaServer, "http://127.0.0.1:8620", 8620);
        let text = serde_json::to_string(&known).expect("the row writes");
        assert!(text.contains("\"state\":\"known\""), "{text}");
        let read: PeerSettings = serde_json::from_str(&text).expect("the row reads");
        assert_eq!(read.state, PeerState::Known);
    }

    /// A known peer is named on a refusal and never asked. That is the shape a
    /// client needs to offer "unload <peer> and retry": peer, port, method and
    /// the flag that would let Newton ask.
    #[tokio::test]
    async fn a_known_peer_is_reported_and_never_asked() {
        let vram = Arc::new(AtomicU64::new(544));
        let ram = Arc::new(AtomicU64::new(4096));
        let transport = FakeTransport::with_models(&[], true);
        let yielder = PeerEngineYielder::new(vec![llama_server(false)], probe(vram, ram))
            .with_transport(transport.clone())
            .with_known_liveness(false);

        let report = yielder
            .yield_for(Shortfall {
                vram_bytes: 6 << 30,
                ram_bytes: 0,
            })
            .await;

        assert!(
            transport.calls().is_empty(),
            "a known peer is never asked: {:?}",
            transport.calls()
        );
        assert_eq!(report.events[0].outcome, YieldOutcome::Declined);
        let hints = report
            .refusal_hints_json()
            .expect("a known peer is named in the refusal");
        assert_eq!(hints["resource"], "vram");
        assert_eq!(hints["shortfall_bytes"]["vram"], 6u64 << 30);
        assert_eq!(hints["holders"][0]["peer"], "llama_server");
        assert_eq!(hints["holders"][0]["port"], 8423);
        assert_eq!(
            hints["holders"][0]["method"],
            "process_stop_available_but_disabled"
        );
        assert!(hints["holders"][0]["flag"]
            .as_str()
            .expect("the flag is named")
            .contains("--yield-allow-process-stop"));
    }

    #[test]
    fn a_replacement_does_not_ask_for_the_old_models_memory() {
        let claim = (15u64 << 30, 0);
        let raw_available = (4u64 << 30, 6u64 << 30);
        let excluding_old = (16u64 << 30, 6u64 << 30);
        assert!(shortfall_for(claim, raw_available).needs_yield());
        assert!(!shortfall_for(claim, excluding_old).needs_yield());
    }

    #[test]
    fn a_shortfall_in_ram_asks_too() {
        let shortfall = shortfall_for((4 << 30, 40 << 30), (8 << 30, 32 << 30));
        assert_eq!(shortfall.vram_bytes, 0);
        assert_eq!(shortfall.ram_bytes, 8 << 30);
        assert!(shortfall.needs_yield());
    }

    #[tokio::test]
    async fn ram_shortfall_ollama_unload_releases_without_vram_moving() {
        // RAM short, VRAM ample. The unload frees RAM and leaves the card
        // alone; that is a release for a RAM-short claim, and the row says RAM.
        let vram = Arc::new(AtomicU64::new(8192));
        let ram = Arc::new(AtomicU64::new(4096));
        let transport = FakeTransport::with_models(&["qwen3:32b"], true);
        transport.set_after_unload(vram.clone(), 8192, ram.clone(), 16384);
        let yielder =
            PeerEngineYielder::new(vec![ollama()], probe(vram, ram)).with_transport(transport);

        let report = yielder
            .yield_for(Shortfall {
                vram_bytes: 0,
                ram_bytes: 8 << 30,
            })
            .await;
        assert_eq!(report.resource(), Resource::Ram);
        assert_eq!(report.events[0].outcome, YieldOutcome::Unloaded);
        assert!(!report.events[0].vram_moved);
        assert!(report.events[0].ram_moved);
        assert_eq!(report.released(), vec!["ollama"]);
        assert!(report.sufficient);
        assert_eq!(report.row_json()["resource"], "RAM");
    }

    #[tokio::test]
    async fn ollama_unloads_every_loaded_model_and_records_both_readings() {
        let vram = Arc::new(AtomicU64::new(1024));
        let ram = Arc::new(AtomicU64::new(4096));
        let transport = FakeTransport::with_models(&["qwen3:32b"], true);
        transport.set_after_unload(vram.clone(), 8192, ram.clone(), 8192);
        let yielder =
            PeerEngineYielder::new(vec![ollama()], probe(vram, ram)).with_transport(transport.clone());

        let report = yielder
            .yield_for(Shortfall {
                vram_bytes: 6 << 30,
                ram_bytes: 0,
            })
            .await;
        let calls = transport.calls();
        assert!(calls.iter().any(|call| call.contains("keep_alive")));
        assert_eq!(report.events[0].outcome, YieldOutcome::Unloaded);
        assert!(report.events[0].vram_moved);
        assert!(!report.events[0].timed_out);
        assert_eq!(report.released(), vec!["ollama"]);
    }

    #[tokio::test]
    async fn an_idle_peer_is_nothing_to_unload_not_released() {
        let vram = Arc::new(AtomicU64::new(1024));
        let ram = Arc::new(AtomicU64::new(4096));
        let transport = FakeTransport::with_models(&[], true);
        let yielder = PeerEngineYielder::new(vec![ollama()], probe(vram, ram)).with_transport(transport);
        let report = yielder
            .yield_for(Shortfall {
                vram_bytes: 6 << 30,
                ram_bytes: 0,
            })
            .await;
        assert_eq!(report.events[0].outcome, YieldOutcome::NothingToUnload);
        assert_eq!(report.events[0].bytes_freed_vram, 0);
        assert!(report.released().is_empty());
        assert!(!report.sufficient);
    }

    #[tokio::test]
    async fn a_release_that_moves_nothing_records_both_flags_false() {
        let vram = Arc::new(AtomicU64::new(1024));
        let ram = Arc::new(AtomicU64::new(4096));
        let transport = FakeTransport::with_models(&["qwen3:32b"], true);
        let yielder = PeerEngineYielder::new(vec![ollama()], probe(vram, ram)).with_transport(transport);
        let report = yielder
            .yield_for(Shortfall {
                vram_bytes: 6 << 30,
                ram_bytes: 0,
            })
            .await;
        assert_eq!(report.events[0].outcome, YieldOutcome::Unloaded);
        assert!(!report.events[0].vram_moved);
        assert!(!report.events[0].ram_moved);
        assert!(report.released().is_empty());
    }

    #[tokio::test]
    async fn failed_unload_is_not_released_and_not_declined() {
        let vram = Arc::new(AtomicU64::new(1024));
        let ram = Arc::new(AtomicU64::new(4096));
        let transport = FakeTransport::failing_post(PeerError::HttpError { status: 500 });
        let yielder = PeerEngineYielder::new(vec![ollama()], probe(vram, ram)).with_transport(transport);
        let report = yielder
            .yield_for(Shortfall {
                vram_bytes: 6 << 30,
                ram_bytes: 0,
            })
            .await;
        assert_eq!(report.events[0].outcome, YieldOutcome::Failed);
        assert_eq!(
            report.events[0].failure,
            Some(PeerError::HttpError { status: 500 })
        );
        assert!(report.released().is_empty());
        assert!(report.declined().is_empty());
        assert_eq!(report.failed(), vec!["ollama"]);
        let hints = report.refusal_hints();
        assert!(hints[0].contains("HTTP 500"), "{hints:?}");
    }

    /// A generic process peer puts the engine that is actually holding the card
    /// on the list without giving Newton any way to stop it: the hint names the
    /// image and offers no flag, because no permission makes a stop of an
    /// arbitrary image safe.
    #[tokio::test]
    async fn a_generic_process_peer_is_named_by_its_image_and_never_stopped() {
        let vram = Arc::new(AtomicU64::new(544));
        let ram = Arc::new(AtomicU64::new(4096));
        let transport = FakeTransport::free();
        let peer = PeerSettings::reported_process("strata-poly", 18081);
        assert_eq!(peer.kind, PeerKind::Process);
        assert_eq!(peer.state, PeerState::Known);
        assert!(!peer.is_actionable(), "a reported process is never asked");
        let yielder = PeerEngineYielder::new(vec![peer], probe(vram, ram))
            .with_transport(transport.clone())
            .with_known_liveness(false);

        let report = yielder
            .yield_for(Shortfall {
                vram_bytes: 12 << 30,
                ram_bytes: 0,
            })
            .await;

        assert!(transport.calls().is_empty(), "nothing is asked of it");
        assert_eq!(report.events[0].outcome, YieldOutcome::Declined);
        assert_eq!(report.events[0].image.as_deref(), Some("strata-poly"));
        let hints = report.refusal_hints_json().expect("a holder is named");
        assert_eq!(hints["holders"][0]["name"], "strata-poly");
        assert_eq!(hints["holders"][0]["port"], 18081);
        assert_eq!(hints["holders"][0]["method"], "reported_only");
        assert!(hints["holders"][0].get("flag").is_none(), "{hints}");
        let lines = report.refusal_hints();
        assert!(lines[0].contains("strata-poly"), "{lines:?}");
        assert!(lines[0].contains("never stops it"), "{lines:?}");
    }

    /// A configured peer with nothing listening holds nothing: the row keeps
    /// the attempt, and the hints do not offer a button for a process that is
    /// already gone.
    #[tokio::test]
    async fn a_peer_with_nothing_listening_is_in_the_row_but_not_the_hints() {
        let live = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("a listening socket");
        let live_port = live.local_addr().expect("an address").port();
        let dead = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("a second socket");
        let dead_port = dead.local_addr().expect("an address").port();
        drop(dead);

        let vram = Arc::new(AtomicU64::new(544));
        let ram = Arc::new(AtomicU64::new(4096));
        let transport = FakeTransport::free();
        let yielder = PeerEngineYielder::new(
            vec![
                PeerSettings::reported_process("live-engine", live_port),
                PeerSettings::reported_process("gone-engine", dead_port),
            ],
            probe(vram, ram),
        )
        .with_transport(transport);

        let report = yielder
            .yield_for(Shortfall {
                vram_bytes: 12 << 30,
                ram_bytes: 0,
            })
            .await;

        assert_eq!(report.events.len(), 2, "the dead peer stays in the row");
        assert_eq!(report.events[0].outcome, YieldOutcome::Declined);
        assert_eq!(report.events[1].outcome, YieldOutcome::Unreachable);
        let hints = report.refusal_hints_json().expect("the live peer is a holder");
        let names: Vec<&str> = hints["holders"]
            .as_array()
            .expect("holders")
            .iter()
            .filter_map(|holder| holder["name"].as_str())
            .collect();
        assert_eq!(names, vec!["live-engine"], "{hints}");
    }
    #[tokio::test]
    async fn a_declined_peer_is_never_asked_and_the_refusal_names_its_flag() {
        let vram = Arc::new(AtomicU64::new(1024));
        let ram = Arc::new(AtomicU64::new(4096));
        let transport = FakeTransport::free();
        let yielder =
            PeerEngineYielder::new(vec![llama_server(false)], probe(vram, ram))
                .with_transport(transport.clone())
                .with_known_liveness(false);
        let report = yielder
            .yield_for(Shortfall {
                vram_bytes: 6 << 30,
                ram_bytes: 0,
            })
            .await;
        assert_eq!(report.events[0].outcome, YieldOutcome::Declined);
        assert!(transport.calls().is_empty());
        let hints = report.refusal_hints();
        assert!(hints[0].contains("llama_server"), "{hints:?}");
        assert!(hints[0].contains("port 8423"), "{hints:?}");
        assert!(hints[0].contains("--yield-llama-server"), "{hints:?}");
    }

    #[tokio::test]
    async fn a_ram_refusal_names_the_peer_and_says_ram() {
        let vram = Arc::new(AtomicU64::new(8192));
        let ram = Arc::new(AtomicU64::new(1024));
        let transport = FakeTransport::free();
        let yielder =
            PeerEngineYielder::new(vec![llama_server(false)], probe(vram, ram))
                .with_transport(transport)
                .with_known_liveness(false);
        let report = yielder
            .yield_for(Shortfall {
                vram_bytes: 0,
                ram_bytes: 8 << 30,
            })
            .await;
        let hints = report.refusal_hints();
        assert!(hints[0].contains("holding RAM"), "{hints:?}");
        assert!(hints[0].contains("--yield-llama-server"), "{hints:?}");
    }

    #[tokio::test]
    async fn an_enabled_process_peer_is_stopped_with_name_and_port() {
        let vram = Arc::new(AtomicU64::new(1024));
        let ram = Arc::new(AtomicU64::new(4096));
        let transport = FakeTransport::free();
        let yielder =
            PeerEngineYielder::new(vec![llama_server(true)], probe(vram, ram)).with_transport(transport.clone());
        let report = yielder
            .yield_for(Shortfall {
                vram_bytes: 6 << 30,
                ram_bytes: 0,
            })
            .await;
        assert_eq!(report.events[0].method, YieldMethod::ProcessStop);
        assert!(transport
            .calls()
            .iter()
            .any(|call| call == "STOP llama-server 8423"));
    }

    #[tokio::test]
    async fn a_failed_process_stop_keeps_its_typed_reason() {
        let vram = Arc::new(AtomicU64::new(1024));
        let ram = Arc::new(AtomicU64::new(4096));
        let transport = FakeTransport::failing_stop(PeerError::IdentityMismatch);
        let yielder =
            PeerEngineYielder::new(vec![llama_server(true)], probe(vram, ram)).with_transport(transport);
        let report = yielder
            .yield_for(Shortfall {
                vram_bytes: 6 << 30,
                ram_bytes: 0,
            })
            .await;
        assert_eq!(report.events[0].outcome, YieldOutcome::Failed);
        assert_eq!(report.events[0].failure, Some(PeerError::IdentityMismatch));
        assert!(report.refusal_hints()[0].contains("another image"));
    }

    #[tokio::test]
    async fn an_unreachable_peer_is_recorded_not_fatal() {
        let vram = Arc::new(AtomicU64::new(1024));
        let ram = Arc::new(AtomicU64::new(4096));
        let yielder = PeerEngineYielder::new(vec![ollama()], probe(vram, ram))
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
        let vram = Arc::new(AtomicU64::new(8192));
        let ram = Arc::new(AtomicU64::new(8192));
        let transport = FakeTransport::free();
        let yielder = PeerEngineYielder::new(vec![ollama()], probe(vram, ram)).with_transport(transport.clone());
        let report = yielder.yield_for(Shortfall::default()).await;
        assert!(report.sufficient);
        assert!(report.events.is_empty());
        assert!(transport.calls().is_empty());
        assert!(report.row_warnings().is_empty());
    }


    #[tokio::test]
    async fn a_process_peer_on_a_platform_without_stop_declines_with_the_reason() {
        // Windows-only in v1: on any other platform a process peer is declined
        // with a reason, not silently ignored and not attempted.
        let vram = Arc::new(AtomicU64::new(1024));
        let ram = Arc::new(AtomicU64::new(4096));
        let transport = FakeTransport::free();
        let yielder = PeerEngineYielder::new(vec![llama_server(true)], probe(vram, ram))
            .with_transport(transport.clone())
            .with_process_stop_support(false);
        let report = yielder
            .yield_for(Shortfall {
                vram_bytes: 6 << 30,
                ram_bytes: 0,
            })
            .await;
        assert_eq!(report.events[0].outcome, YieldOutcome::Declined);
        assert_eq!(
            report.events[0].failure,
            Some(PeerError::UnsupportedPlatform)
        );
        assert!(transport.calls().is_empty(), "nothing may be attempted");
        let hints = report.refusal_hints();
        assert!(hints[0].contains("not supported on this platform"), "{hints:?}");
    }

    #[tokio::test]
    async fn a_stop_whose_port_never_closes_is_a_timeout_not_a_release() {
        // `taskkill` returns when the kill is sent, not when the process is
        // gone. A port that stays open is the evidence the tree is still there.
        let vram = Arc::new(AtomicU64::new(1024));
        let ram = Arc::new(AtomicU64::new(4096));
        let transport = Arc::new(FakeTransport {
            port_open_looks: usize::MAX,
            ..Default::default()
        });
        let yielder = PeerEngineYielder::new(vec![llama_server(true)], probe(vram.clone(), ram.clone()))
            .with_transport(transport.clone())
            .with_settle(Duration::from_millis(400));
        let report = yielder
            .yield_for(Shortfall {
                vram_bytes: 6 << 30,
                ram_bytes: 0,
            })
            .await;
        assert_eq!(report.events[0].outcome, YieldOutcome::Failed);
        assert_eq!(report.events[0].failure, Some(PeerError::Timeout));
        assert!(report.events[0].timed_out);
        assert!(report.released().is_empty());
        assert!(transport.calls().iter().any(|call| call.starts_with("LISTEN?")),
            "the stop must be confirmed, not assumed: {:?}", transport.calls());
    }

    #[tokio::test]
    async fn a_stop_is_confirmed_before_the_memory_reading_is_taken() {
        // The port closes on the second look, and the memory only moves after
        // that: the poll has to happen before the reading or the release looks
        // like it did nothing.
        let vram = Arc::new(AtomicU64::new(1024));
        let ram = Arc::new(AtomicU64::new(4096));
        let transport = Arc::new(FakeTransport {
            port_open_looks: 1,
            ..Default::default()
        });
        transport.set_after_unload(vram.clone(), 8192, ram.clone(), 4096);
        let yielder = PeerEngineYielder::new(vec![llama_server(true)], probe(vram, ram))
            .with_transport(transport.clone())
            .with_settle(Duration::from_secs(5));
        let report = yielder
            .yield_for(Shortfall {
                vram_bytes: 6 << 30,
                ram_bytes: 0,
            })
            .await;
        assert_eq!(report.events[0].outcome, YieldOutcome::Unloaded);
        assert_eq!(report.events[0].failure, None);
        assert!(report.events[0].vram_moved);
        assert_eq!(report.released(), vec!["llama_server"]);
    }

    #[cfg(windows)]
    #[test]
    fn the_stop_script_kills_the_tree_not_only_the_parent() {
        use std::net::TcpListener;
        use std::process::Command;
        use std::time::{Duration, Instant};

        fn free_port() -> u16 {
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            listener.local_addr().unwrap().port()
        }

        fn open(port: u16) -> bool {
            std::net::TcpStream::connect_timeout(
                &format!("127.0.0.1:{port}").parse().unwrap(),
                Duration::from_millis(200),
            )
            .is_ok()
        }

        fn wait_for(predicate: impl Fn() -> bool, bound: Duration) -> bool {
            let deadline = Instant::now() + bound;
            while Instant::now() < deadline {
                if predicate() {
                    return true;
                }
                std::thread::sleep(Duration::from_millis(100));
            }
            false
        }

        let parent_port = free_port();
        let child_port = free_port();
        let child = format!(
            "$l=[System.Net.Sockets.TcpListener]::new([System.Net.IPAddress]::Loopback,{child_port}); \
             $l.Start(); Start-Sleep -Seconds 120"
        );
        let parent = format!(
            "$l=[System.Net.Sockets.TcpListener]::new([System.Net.IPAddress]::Loopback,{parent_port}); \
             $l.Start(); Start-Process powershell -WindowStyle Hidden \
             -ArgumentList '-NoProfile','-Command','{child}'; Start-Sleep -Seconds 120"
        );
        let mut parent_process = Command::new("powershell")
            .args(["-NoProfile", "-WindowStyle", "Hidden", "-Command", &parent])
            .spawn()
            .expect("the parent starts");
        let parent_pid = parent_process.id();

        let both_listening = wait_for(
            || open(parent_port) && open(child_port),
            Duration::from_secs(30),
        );
        assert!(both_listening, "the parent and child listeners must come up");

        // The production script, with the image the processes actually carry.
        let output = Command::new("powershell")
            .args([
                "-NoProfile",
                "-Command",
                &stop_process_script("powershell", parent_port),
            ])
            .output()
            .expect("the stop script runs");

        let ports_free = wait_for(
            || !open(parent_port) && !open(child_port),
            Duration::from_secs(15),
        );
        if !ports_free {
            // Leave nothing behind on failure.
            let _ = Command::new("taskkill")
                .args(["/PID", &parent_pid.to_string(), "/T", "/F"])
                .status();
        }
        parent_process.kill().ok();
        assert!(
            output.status.success(),
            "the stop must succeed: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        assert!(
            ports_free,
            "taskkill /T must take the child too: parent {} still {}, child port {} open",
            parent_pid,
            open(parent_port),
            open(child_port)
        );
    }

    #[cfg(windows)]
    #[test]
    fn the_stop_script_refuses_a_port_owned_by_another_image() {
        use std::net::TcpListener;
        use std::process::Command;

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        // This listener owns the port, but its image is not "llama-server".
        let output = Command::new("powershell")
            .args([
                "-NoProfile",
                "-Command",
                &stop_process_script("llama-server", port),
            ])
            .output()
            .expect("the stop script runs");
        assert_eq!(
            output.status.code(),
            Some(4),
            "a foreign image must be refused: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        assert!(String::from_utf8_lossy(&output.stderr).contains("is owned by"));
        drop(listener);
    }

    #[test]
    fn the_row_is_versioned_json_with_typed_events() {
        let report = YieldReport {
            needed_vram_bytes: 6 << 30,
            needed_ram_bytes: 0,
            free_vram_before_bytes: 1 << 30,
            free_vram_after_bytes: 8 << 30,
            free_ram_before_bytes: 0,
            free_ram_after_bytes: 0,
            sufficient: true,
            events: vec![PeerYieldEvent {
                peer: PeerKind::Ollama,
                port: 11434,
                image: None,
                method: YieldMethod::ApiUnload,
                outcome: YieldOutcome::Failed,
                failure: Some(PeerError::HttpError { status: 500 }),
                bytes_freed_vram: 0,
                bytes_freed_ram: 0,
                vram_free_before_bytes: 1 << 30,
                vram_free_after_bytes: 1 << 30,
                ram_free_before_bytes: 0,
                ram_free_after_bytes: 0,
                vram_moved: false,
                ram_moved: false,
                timed_out: false,
                asked: true,
                detail: "unload qwen3:32b: HTTP 500".into(),
            }],
        };
        let lines = report.row_warnings();
        assert!(lines[0].starts_with(ROW_KEY), "{}", lines[0]);
        let parsed: serde_json::Value =
            serde_json::from_str(lines[0].trim_start_matches(ROW_KEY)).unwrap();
        assert_eq!(parsed["version"], 1);
        assert_eq!(parsed["events"][0]["outcome"], "failed");
        assert_eq!(parsed["events"][0]["failure"]["kind"], "http_error");
        assert_eq!(parsed["events"][0]["failure"]["status"], 500);
        assert_eq!(parsed["failed"][0], "ollama");
    }
}
