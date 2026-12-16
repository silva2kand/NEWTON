use std::collections::VecDeque;
use std::hash::{BuildHasher, Hasher};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use async_trait::async_trait;
use futures_util::StreamExt;
use newton_core::{
    Accelerator, ArtifactId, BackendCapabilities, BackendError, BackendFailure, BackendMetrics,
    ChatMessage, FinishReason, GenerationEvent, GenerationRequest, GenerationStream, HardwareInfo,
    InferenceBackend, KvCacheType, MemoryPlacement, Metric, ModelFormat, ModelHandle, ModelId,
    ModelLoadConfig, Result, RuntimeResourceDelta,
};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use tokio::process::{Child, Command};
use tokio::sync::{mpsc, Mutex as AsyncMutex};
use tokio_util::sync::CancellationToken;
use tracing::debug;

/// The accelerator that the installed llama-server build uses.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LlamaGpu {
    None,
    Cuda,
    Vulkan,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LlamaCppConfig {
    pub program: PathBuf,
    pub port: u16,
    /// Declare the GPU only when the installed llama-server build supports it.
    pub gpu: LlamaGpu,
    /// Limit offload to one device (for example `Vulkan1`). `None` lets
    /// llama.cpp choose, which can pick an integrated GPU when one is listed.
    pub device: Option<String>,
    pub no_mmap: bool,
    pub mlock: bool,
    /// Ask the model template to keep its reasoning out of the answer. A
    /// thinking model otherwise writes its plan into the reply, which looks
    /// like noise to a client and wastes the answer tokens.
    pub no_thinking: bool,
    /// Where to record the child PID, so a crash leaves a known owner.
    pub pid_ledger: Option<PathBuf>,
    /// The configured llama-server build supports in-process speculative
    /// decoding (`--model-draft` with `--spec-type draft-dflash2`, the
    /// DFlash2 PR). Default false: a build without the flags must never
    /// claim it, and a wrong build fails at spawn with the engine's own
    /// error, not a silent no-draft run.
    pub speculative_dflash2: bool,
    /// The minimum llama-server build number the DFlash2 flags are known to
    /// work on, when the deploy can attest one. `Some(min)` turns the
    /// `--version` pre-check into a hard gate: a build below it is refused
    /// with `dflash2_build_too_old` before any argv is sent. `None` skips
    /// the numeric gate; the engine's own rejection maps to
    /// `dflash2_not_supported_on_build` as the backstop.
    pub min_dflash2_build: Option<u32>,
}

impl Default for LlamaCppConfig {
    fn default() -> Self {
        Self {
            program: PathBuf::from("llama-server"),
            port: 8423,
            gpu: LlamaGpu::None,
            device: None,
            // mmap is the safe default. It lets the OS evict pages instead of
            // pinning the whole model until the process exits.
            no_mmap: false,
            mlock: false,
            no_thinking: false,
            pid_ledger: None,
            speculative_dflash2: false,
            min_dflash2_build: None,
        }
    }
}

/// Who holds the backend port.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PortOwner {
    Free,
    Ours { pid: u32 },
    Foreign {
        pid: Option<u32>,
        binary: Option<String>,
    },
}

/// Record of the last server process. It is written when a load succeeds and
/// removed when the child stops. A crash leaves it for the next start.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
struct PidLedger {
    port: u16,
    pid: u32,
    program: Option<String>,
    sha256: Option<String>,
    alias: String,
    started_at: u64,
}

fn read_ledger(path: &Path) -> Option<PidLedger> {
    let text = std::fs::read_to_string(path).ok()?;
    serde_json::from_str(&text).ok()
}

fn write_ledger(path: &Path, ledger: &PidLedger) {
    if let Some(parent) = path.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    match serde_json::to_string(ledger) {
        Ok(text) => {
            if let Err(error) = std::fs::write(path, text) {
                tracing::warn!(error = %error, "could not record the llama-server PID");
            }
        }
        Err(error) => tracing::warn!(error = %error, "could not encode the llama-server PID"),
    }
}

fn clear_ledger(path: &Path) {
    let _ = std::fs::remove_file(path);
}

fn canonical(path: &Path) -> Option<PathBuf> {
    std::fs::canonicalize(path).ok()
}

fn normalize_path(value: &Path) -> String {
    let text = value.to_string_lossy().replace('\\', "/");
    // Windows canonicalize adds a verbatim prefix that the OS process path
    // does not have.
    let text = text.strip_prefix("//?/").unwrap_or(&text);
    if cfg!(windows) {
        text.to_ascii_lowercase()
    } else {
        text.to_string()
    }
}

fn same_program(pid: u32, program: &Path) -> bool {
    let (Some(actual), Some(expected)) = (process_executable(pid), canonical(program)) else {
        return false;
    };
    normalize_path(Path::new(&actual)) == normalize_path(&expected)
}

/// PID of the process that listens on the loopback port, if it can be read.
pub fn listening_pid(port: u16) -> Option<u32> {
    #[cfg(windows)]
    {
        let mut command = std::process::Command::new("netstat");
        command.args(["-ano", "-p", "tcp"]);
        use std::os::windows::process::CommandExt;
        command.creation_flags(0x0800_0000);
        let output = command.output().ok()?;
        let text = String::from_utf8_lossy(&output.stdout);
        for line in text.lines() {
            let parts: Vec<&str> = line.split_whitespace().collect();
            if parts.len() < 5 || parts[3] != "LISTENING" {
                continue;
            }
            let local = parts[1];
            let Some((_, local_port)) = local.rsplit_once(':') else {
                continue;
            };
            if local_port.parse::<u16>().ok() == Some(port) {
                return parts[4].parse::<u32>().ok();
            }
        }
        None
    }
    #[cfg(unix)]
    {
        let output = std::process::Command::new("ss")
            .args(["-ltnp"])
            .output()
            .ok()?;
        let text = String::from_utf8_lossy(&output.stdout);
        for line in text.lines() {
            if !line.contains(&format!(":{port} ")) {
                continue;
            }
            let marker = line.find("pid=")? + 4;
            let digits: String = line[marker..].chars().take_while(char::is_ascii_digit).collect();
            if let Ok(pid) = digits.parse::<u32>() {
                return Some(pid);
            }
        }
        None
    }
    #[cfg(not(any(windows, unix)))]
    {
        let _ = port;
        None
    }
}

/// Full executable path of a process, when the OS allows it.
pub fn process_executable(pid: u32) -> Option<String> {
    #[cfg(windows)]
    {
        let mut command = std::process::Command::new("powershell");
        command.args([
            "-NoProfile",
            "-Command",
            &format!("(Get-Process -Id {pid} -ErrorAction SilentlyContinue).Path"),
        ]);
        use std::os::windows::process::CommandExt;
        command.creation_flags(0x0800_0000);
        let output = command.output().ok()?;
        let path = String::from_utf8_lossy(&output.stdout).trim().to_string();
        return (!path.is_empty()).then_some(path);
    }
    #[cfg(unix)]
    {
        return std::fs::read_link(format!("/proc/{pid}/exe"))
            .ok()
            .map(|path| path.to_string_lossy().to_string());
    }
    #[cfg(not(any(windows, unix)))]
    {
        let _ = pid;
        None
    }
}

fn kill_command(pid: u32) -> String {
    if cfg!(windows) {
        format!("taskkill /PID {pid} /T /F")
    } else {
        format!("kill -9 {pid}")
    }
}

fn stop_pid(pid: u32) -> bool {
    #[cfg(windows)]
    {
        let mut command = std::process::Command::new("taskkill");
        command.args(["/PID", &pid.to_string(), "/T", "/F"]);
        use std::os::windows::process::CommandExt;
        command.creation_flags(0x0800_0000);
        return command.status().map(|status| status.success()).unwrap_or(false);
    }
    #[cfg(unix)]
    {
        return std::process::Command::new("kill")
            .args(["-KILL", &pid.to_string()])
            .status()
            .map(|status| status.success())
            .unwrap_or(false);
    }
    #[cfg(not(any(windows, unix)))]
    {
        let _ = pid;
        false
    }
}

fn port_bound(port: u16) -> bool {
    std::net::TcpStream::connect(("127.0.0.1", port)).is_ok()
}

fn wait_port_free(port: u16, timeout: Duration) -> bool {
    let started = Instant::now();
    while started.elapsed() < timeout {
        if !port_bound(port) {
            return true;
        }
        std::thread::sleep(Duration::from_millis(100));
    }
    !port_bound(port)
}

fn handshake_token() -> String {
    let mut hasher = std::collections::hash_map::RandomState::new().build_hasher();
    hasher.write_u128(
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|duration| duration.as_nanos())
            .unwrap_or(0),
    );
    hasher.write_u32(std::process::id());
    format!("{:016x}", hasher.finish())
}

fn registered_sha256(config: &ModelLoadConfig) -> Option<&str> {
    config.expected_sha256.as_deref().or_else(|| {
        config
            .extra
            .get("newton.artifact_id")
            .and_then(Value::as_str)
            .map(|id| id.strip_prefix("sha256:").unwrap_or(id))
    })
}

fn handshake_alias(expected_sha256: Option<&str>) -> String {
    let prefix = expected_sha256
        .filter(|sha| sha.len() >= 16)
        .map(|sha| &sha[..16])
        .unwrap_or("nosha");
    format!("newton-{prefix}-{}", handshake_token())
}

/// The server must echo the alias we passed with `--alias`. A listener that
/// answers `/health` but not this alias is not our child with our artifact.
fn alias_matches(models: &Value, alias: &str) -> bool {
    models
        .get("models")
        .and_then(Value::as_array)
        .is_some_and(|rows| {
            rows.iter()
                .any(|row| row.get("name").and_then(Value::as_str) == Some(alias))
        })
}

/// The weight hash inside `newton-<hash>-<token>`.
fn alias_hash(name: &str) -> Option<&str> {
    name.strip_prefix("newton-")
        .and_then(|rest| rest.split_once('-'))
        .map(|(hash, _)| hash)
}

/// Why the server did not echo the alias. Another token for the same hash is a
/// stale server for these weights. Another hash means the server is not
/// serving the weights we asked for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum AliasVerdict {
    Match,
    AliasMismatch,
    WeightHashMismatch,
}

fn alias_verdict(models: &Value, alias: &str) -> AliasVerdict {
    if alias_matches(models, alias) {
        return AliasVerdict::Match;
    }
    let expected = alias_hash(alias);
    let mut same_hash = false;
    let mut other_hash = false;
    if let Some(rows) = models.get("models").and_then(Value::as_array) {
        for name in rows
            .iter()
            .filter_map(|row| row.get("name").and_then(Value::as_str))
        {
            match alias_hash(name) {
                Some(hash) if Some(hash) == expected => same_hash = true,
                Some(_) => other_hash = true,
                None => {}
            }
        }
    }
    if other_hash && !same_hash {
        AliasVerdict::WeightHashMismatch
    } else {
        AliasVerdict::AliasMismatch
    }
}

async fn verify_alias(port: u16, alias: &str) -> Result<()> {
    let unreachable = || {
        BackendError::new(
            "artifact_handshake_failed",
            format!("llama-server did not answer the alias check on port {port}"),
        )
    };
    let client = reqwest::Client::builder()
        .timeout(Duration::from_secs(3))
        .build()
        .map_err(|_| unreachable())?;
    let response = client
        .get(format!("http://127.0.0.1:{port}/v1/models"))
        .send()
        .await
        .map_err(|_| unreachable())?;
    let body = response.json::<Value>().await.map_err(|_| unreachable())?;
    match alias_verdict(&body, alias) {
        AliasVerdict::Match => Ok(()),
        AliasVerdict::AliasMismatch => Err(BackendError::new(
            "alias_mismatch",
            format!(
                "llama-server did not echo the alias {alias}; another process may hold the port"
            ),
        )),
        AliasVerdict::WeightHashMismatch => Err(BackendError::new(
            "weight_hash_mismatch",
            format!("llama-server echoed an alias for other weights, not {alias}"),
        )),
    }
}

/// Who owns the port now. `expected_pid` is the PID we recorded earlier.
pub fn check_port_owner(port: u16, expected_pid: Option<u32>) -> PortOwner {
    if !port_bound(port) {
        return PortOwner::Free;
    }
    let pid = listening_pid(port);
    match (pid, expected_pid) {
        (Some(pid), Some(expected)) if pid == expected => PortOwner::Ours { pid },
        (pid, _) => PortOwner::Foreign {
            pid,
            binary: pid.and_then(process_executable),
        },
    }
}

/// On start, stop a server that this program left behind, and refuse to run
/// over a process that belongs to someone else.
pub async fn scan_startup_orphans(
    port: u16,
    program: &Path,
    ledger: Option<&Path>,
) -> Result<Option<String>> {
    let recorded = ledger.and_then(read_ledger);
    let owner = check_port_owner(port, recorded.as_ref().map(|entry| entry.pid));
    match owner {
        PortOwner::Free => Ok(None),
        PortOwner::Ours { pid } if same_program(pid, program) => {
            tracing::warn!(pid, "stopping a stale llama-server from an earlier run");
            stop_pid(pid);
            if let Some(path) = ledger {
                clear_ledger(path);
            }
            if wait_port_free(port, Duration::from_secs(5)) {
                Ok(Some(format!("stopped stale llama-server PID {pid}")))
            } else {
                Err(BackendError::new(
                    "orphan_stop_failed",
                    format!("stale llama-server PID {pid} did not stop; run: {}", kill_command(pid)),
                ))
            }
        }
        PortOwner::Foreign { pid, binary } => Err(BackendError::new(
            "orphan_server_detected",
            format!(
                "port {port} is held by PID {} ({}), which Newton did not start. Stop it with: {}",
                pid.map(|pid| pid.to_string()).unwrap_or_else(|| "unknown".to_string()),
                binary.unwrap_or_else(|| "unknown binary".to_string()),
                pid.map(kill_command).unwrap_or_else(|| "close the process".to_string()),
            ),
        )),
        PortOwner::Ours { pid } => Err(BackendError::new(
            "orphan_server_detected",
            format!(
                "port {port} is held by PID {pid}, but it is not the configured llama-server {}. Stop it with: {}",
                program.display(),
                kill_command(pid),
            ),
        )),
    }
}

#[derive(Default)]
struct Stats {
    requests: AtomicU64,
    tokens: AtomicU64,
    loaded: AtomicU64,
    last_tokens_per_sec: Mutex<Option<f64>>,
}

#[derive(Debug, Clone)]
struct LoadIdentity {
    model_id: ModelId,
    artifact_id: ArtifactId,
    hardware_id: String,
    workload: String,
    planned_vram_bytes: u64,
    planned_ram_bytes: u64,
}

#[derive(Default)]
struct GpuSampler {
    /// Only the server process may contribute to a model's VRAM peak.
    pid: Option<u32>,
    peak_used_bytes: u64,
}

impl GpuSampler {
    fn sample(&mut self) -> Option<u64> {
        let pid = self.pid?;
        let mut command = std::process::Command::new("nvidia-smi");
        command.args([
            "--query-compute-apps=pid,used_memory",
            "--format=csv,noheader,nounits",
        ]);
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            command.creation_flags(0x0800_0000);
        }
        let output = command.output().ok()?;
        if !output.status.success() {
            return None;
        }
        let used = parse_compute_apps(&String::from_utf8_lossy(&output.stdout), pid)?;
        self.peak_used_bytes = self.peak_used_bytes.max(used);
        Some(used)
    }
}

/// Sum only the rows for this server PID. A process that is not listed has no
/// attributable VRAM, so the caller must store no value.
fn parse_compute_apps(text: &str, pid: u32) -> Option<u64> {
    let mut total_mib = 0u64;
    let mut found = false;
    for line in text.lines() {
        let mut parts = line.split(',').map(str::trim);
        let (Some(row_pid), Some(used_mib)) = (parts.next(), parts.next()) else {
            continue;
        };
        if row_pid.parse::<u32>().ok() != Some(pid) {
            continue;
        }
        let Some(used_mib) = used_mib.parse::<u64>().ok() else {
            continue;
        };
        total_mib = total_mib.saturating_add(used_mib);
        found = true;
    }
    found.then_some(total_mib * 1024 * 1024)
}

pub struct LlamaCppBackend {
    config: LlamaCppConfig,
    child: AsyncMutex<Option<Child>>,
    /// True while the server process owns memory. It stays true when a stop
    /// fails, so engine off can refuse to report success.
    alive: AtomicBool,
    next_handle: AtomicU64,
    stats: Arc<Stats>,
    identity: Mutex<Option<LoadIdentity>>,
    loaded_sha256: Mutex<Option<String>>,
    sampler: Mutex<GpuSampler>,
    /// The last lines the server wrote to stderr, kept past the load so an
    /// exit that happens later can say why: a backend that dies mid-prefill
    /// otherwise reports only "no typed failure".
    stderr_tail: Arc<Mutex<VecDeque<String>>>,
}

impl LlamaCppBackend {
    pub fn new(config: LlamaCppConfig) -> Self {
        Self {
            config,
            child: AsyncMutex::new(None),
            alive: AtomicBool::new(false),
            next_handle: AtomicU64::new(1),
            stats: Arc::new(Stats::default()),
            identity: Mutex::new(None),
            loaded_sha256: Mutex::new(None),
            sampler: Mutex::new(GpuSampler::default()),
            stderr_tail: Arc::new(Mutex::new(VecDeque::new())),
        }
    }

    /// Returns true only when no server process remains. A failed stop keeps
    /// the loaded identity and the process handle.
    async fn unload_current(&self) -> bool {
        let mut slot = self.child.lock().await;
        let stopped = match slot.as_mut() {
            Some(child) => stop_child(child).await,
            None => true,
        };
        if stopped {
            *slot = None;
            self.alive.store(false, Ordering::SeqCst);
        }
        drop(slot);
        if stopped {
            self.clear_loaded_state();
            if let Some(path) = &self.config.pid_ledger {
                clear_ledger(path);
            }
        }
        stopped
    }

    fn clear_loaded_state(&self) {
        {
            let mut sampler = self.sampler.lock().unwrap_or_else(|p| p.into_inner());
            sampler.pid = None;
            sampler.peak_used_bytes = 0;
        }
        self.stats.loaded.store(0, Ordering::SeqCst);
        *self.identity.lock().unwrap_or_else(|p| p.into_inner()) = None;
        *self
            .loaded_sha256
            .lock()
            .unwrap_or_else(|p| p.into_inner()) = None;
    }

    fn load_identity(config: &ModelLoadConfig) -> Option<LoadIdentity> {
        let model_id = config.extra.get("newton.model_id")?.as_str()?;
        let artifact_id = config.extra.get("newton.artifact_id")?.as_str()?;
        let planned_vram = config
            .extra
            .get("newton.planned_vram_bytes")
            .and_then(Value::as_u64)
            .unwrap_or(0);
        let planned_ram = config
            .extra
            .get("newton.planned_ram_bytes")
            .and_then(Value::as_u64)
            .unwrap_or(0);
        Some(LoadIdentity {
            model_id: ModelId::new(model_id),
            artifact_id: ArtifactId::new(artifact_id),
            hardware_id: config
                .extra
                .get("newton.hardware_id")
                .and_then(Value::as_str)
                .unwrap_or("unknown")
                .to_string(),
            workload: config
                .extra
                .get("newton.workload")
                .and_then(Value::as_str)
                .unwrap_or("chat")
                .to_string(),
            planned_vram_bytes: planned_vram,
            planned_ram_bytes: planned_ram,
        })
    }
}

#[async_trait]
impl InferenceBackend for LlamaCppBackend {
    fn name(&self) -> &str {
        "llama.cpp"
    }

    fn capabilities(&self) -> BackendCapabilities {
        let mut accelerators = vec![Accelerator::Cpu];
        match self.config.gpu {
            LlamaGpu::Cuda => accelerators.push(Accelerator::Cuda),
            LlamaGpu::Vulkan => accelerators.push(Accelerator::Vulkan),
            LlamaGpu::None => {}
        }
        let gpu_offload = self.config.gpu != LlamaGpu::None;
        BackendCapabilities {
            formats: vec![ModelFormat::Gguf],
            accelerators,
            gpu_layer_offload: gpu_offload,
            cpu_offload: true,
            managed_memory: false,
            kv_cache_control: true,
            kv_cache_placement: if gpu_offload {
                vec![MemoryPlacement::Vram, MemoryPlacement::Ram]
            } else {
                vec![MemoryPlacement::Ram]
            },
            // Mainline llama.cpp does not expose per-expert cache control,
            // so it also cannot enforce an expert-cache accounting cap.
            moe_expert_cache: false,
            moe_expert_cache_accounting: false,
            // Refusal behaviour comes from the weights, not a runtime switch.
            refusal_control: false,
            refusal_control_strength_doc: String::new(),
            speculative_decoding: self.config.speculative_dflash2,
            // Mainline llama.cpp takes a flag that really disables drafting.
            spec_disabled_honored: true,
            // The OpenAI-compatible API does not report draft counters in
            // this path: the row's draft fields stay None until it does,
            // and the spec_source records the declared mechanism.
            reports_draft_counters: false,
            draft_model_separate_process: false,
            draft_model_in_process: self.config.speculative_dflash2,
            dflash2_supported: self.config.speculative_dflash2,
            vision: false,
            audio: false,
            embeddings: false,
            streaming_cancellation: true,
            mmap: true,
            ssd_streaming: false,
            // The backend answers /tokenize from the loaded model's own
            // tokenizer, so its count is authoritative.
            exact_token_count: true,
            max_context_length: Some(131_072),
            // Mainline llama.cpp runs no in-target MTP here, cannot route
            // expert weights through a PLE path, and cannot offload cold KV
            // tiers itself. A future build that gains any of these declares
            // it here; Newton never assumes it.
            spec_source: None,
            ple_routing: false,
            kv_offload: false,
            // The Finished event carries the slot-cache count, so the row can
            // say what the cache served.
            reports_prompt_cache: true,
            // Counting goes through the /tokenize round trip, so the 80
            // percent estimate gate applies.
            counts_locally: false,
            // llama.cpp keeps a q8_0 KV cache on the model families Newton
            // loads; the plan and its warnings record the trade when the
            // scheduler picks it.
            kv_quant_q8_0: true,
        }
    }

    fn metrics(&self) -> BackendMetrics {
        let mut sampler = self.sampler.lock().unwrap_or_else(|p| p.into_inner());
        let current = sampler.sample();
        BackendMetrics {
            models_loaded: self.stats.loaded.load(Ordering::SeqCst),
            requests_total: self.stats.requests.load(Ordering::SeqCst),
            tokens_total: self.stats.tokens.load(Ordering::SeqCst),
            last_tokens_per_sec: *self
                .stats
                .last_tokens_per_sec
                .lock()
                .unwrap_or_else(|p| p.into_inner()),
            vram_used_bytes: current,
        }
    }

    async fn detect_hardware(&self) -> Result<HardwareInfo> {
        Ok(HardwareInfo {
            os: format!("{} {}", std::env::consts::OS, std::env::consts::ARCH),
            ..Default::default()
        })
    }

    async fn load_model(&self, config: ModelLoadConfig) -> Result<ModelHandle> {
        if config.model_path.trim().is_empty() {
            return Err(BackendError::new("bad_request", "model_path is empty"));
        }
        if let Some(expected) = &config.expected_sha256 {
            let actual = sha256_file(Path::new(&config.model_path))
                .map_err(|error| BackendError::new("artifact_read_failed", error.to_string()))?;
            if &actual != expected {
                return Err(BackendError::new(
                    "artifact_mismatch",
                    format!("expected {expected}, found {actual}"),
                ));
            }
        }

        if !self.unload_current().await {
            return Err(BackendError::new(
                "backend_alive",
                "the previous llama-server process did not exit",
            ));
        }

        // The DFlash2 build gate: a deployment that attests a minimum build
        // number gets the `--version` probe BEFORE any argv is sent, so an
        // old binary is refused with a typed reason instead of failing the
        // load on an unrecognized flag.
        let draft_requested = config
            .extra
            .get("newton.draft_model_path")
            .and_then(serde_json::Value::as_str)
            .is_some();
        if draft_requested {
            if let Some(minimum) = self.config.min_dflash2_build {
                let version = llama_server_version(&self.config.program)?;
                match version.build_number {
                    Some(build) if build >= minimum => {}
                    Some(build) => {
                        return Err(BackendError::new(
                            "dflash2_build_too_old",
                            format!(
                                "llama-server build {build} predates the DFlash2 support \
                                 (minimum {minimum}); upgrade the build or drop the draft"
                            ),
                        ));
                    }
                    None => {
                        return Err(BackendError::new(
                            "dflash2_build_too_old",
                            format!(
                                "llama-server reported no parsable build number ({:?}); \
                                 the deployment attests minimum {minimum}",
                                version.raw
                            ),
                        ));
                    }
                }
            }
        }

        let recorded = self.config.pid_ledger.as_deref().and_then(read_ledger);
        match check_port_owner(self.config.port, recorded.as_ref().map(|entry| entry.pid)) {
            PortOwner::Free => {}
            PortOwner::Ours { pid } if same_program(pid, &self.config.program) => {
                // Our own orphan from a crash. Stop it and load fresh.
                tracing::warn!(pid, "stopping a stale llama-server before load");
                stop_pid(pid);
                if !wait_port_free(self.config.port, Duration::from_secs(5)) {
                    return Err(BackendError::new(
                        "backend_alive",
                        format!(
                            "stale llama-server PID {pid} did not stop; run: {}",
                            kill_command(pid)
                        ),
                    ));
                }
            }
            PortOwner::Foreign { pid, binary } => {
                return Err(BackendError::new(
                    "port_in_use_foreign_process",
                    format!(
                        "port {} is held by PID {} ({}), not by Newton. Stop it with: {}",
                        self.config.port,
                        pid.map(|pid| pid.to_string())
                            .unwrap_or_else(|| "unknown".to_string()),
                        binary.unwrap_or_else(|| "unknown binary".to_string()),
                        pid.map(kill_command)
                            .unwrap_or_else(|| "close the process".to_string()),
                    ),
                ));
            }
            PortOwner::Ours { pid } => {
                return Err(BackendError::new(
                    "port_in_use_foreign_process",
                    format!(
                        "port {} is held by PID {pid}, but the executable does not match {}. Stop it with: {}",
                        self.config.port,
                        self.config.program.display(),
                        kill_command(pid),
                    ),
                ));
            }
        }

        let alias = handshake_alias(registered_sha256(&config));
        let mut command = Command::new(&self.config.program);
        command
            .arg("-m")
            .arg(&config.model_path)
            .arg("--alias")
            .arg(&alias)
            .arg("--host")
            .arg("127.0.0.1")
            .arg("--port")
            .arg(self.config.port.to_string())
            .arg("-ngl")
            .arg(config.gpu_layers.unwrap_or(0).to_string())
            .arg("-c")
            .arg(config.context_length.unwrap_or(4096).to_string())
            // One slot, so the context the plan claimed is the context a
            // request gets. The server's default splits `-c` across four
            // slots (a 65,536 plan served 9,984 per request, per its own log
            // on 2026-12-16), which keeps the claim and the served window out
            // of step and hides the difference until a long prompt meets it.
            .arg("-np")
            .arg("1")
            // The default prefill batch allocates a compute buffer sized for
            // 2,048-token chunks, and on a card this tight that buffer
            // overruns mid-prefill: the server exits 1 with nothing in its
            // log (measured 2026-12-16, standalone, 2,048 of 3,450 tokens
            // processed). The same prompt at -ub 256 -b 512 served in 40 s.
            .arg("-ub")
            .arg("256")
            .arg("-b")
            .arg("512")
            .arg("--metrics")
            .stdout(Stdio::null())
            .stderr(Stdio::piped())
            .kill_on_drop(true);
        for argument in extra_server_args(&self.config, &config) {
            command.arg(argument);
        }
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            command.as_std_mut().creation_flags(0x0800_0000);
        }
        #[cfg(unix)]
        {
            use std::os::unix::process::CommandExt;
            command.as_std_mut().process_group(0);
        }

        let stderr_tail = self.stderr_tail.clone();
        stderr_tail
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .clear();
        let mut child = command.spawn().map_err(|error| {
            BackendError::new(
                "spawn_failed",
                format!(
                    "cannot start {}: {error}",
                    self.config.program.display()
                ),
            )
        })?;
        // A killed `newtond` cannot run cleanup, so a plain kill orphaned
        // llama-server with the port and the GPU memory held. The job object
        // dies with this process and takes the whole server tree with it.
        match child.raw_handle() {
            Some(handle) => {
                if let Err(error) = newton_core::process_tree::bind_raw_handle_to_job(handle) {
                    tracing::warn!(error = %error, "llama-server is not in a job object");
                }
            }
            None => tracing::warn!("llama-server has no process handle for a job object"),
        }
        if let Some(stderr) = child.stderr.take() {
            let tail = stderr_tail.clone();
            tokio::spawn(async move {
                use tokio::io::AsyncBufReadExt;
                let mut lines = tokio::io::BufReader::new(stderr).lines();
                while let Ok(Some(line)) = lines.next_line().await {
                    debug!(target: "newton_llama_cpp", "{line}");
                    let mut tail = tail.lock().unwrap_or_else(|p| p.into_inner());
                    if tail.len() == 40 {
                        tail.pop_front();
                    }
                    tail.push_back(line);
                }
            });
        }

        let started = Instant::now();
        loop {
            if config.cancel.as_ref().is_some_and(|cancel| cancel.is_cancelled()) {
                stop_child(&mut child).await;
                return Err(BackendError::new(
                    "cancelled",
                    "the model load was cancelled",
                ));
            }
            let tail = stderr_tail
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .iter()
                .cloned()
                .collect::<Vec<_>>()
                .join("\n");
            // The server can log the allocation failure and stay in its
            // shutdown path. Report the OOM at once instead of waiting for the
            // process to exit or the health timeout.
            if BackendFailure::classify_text(&tail) == Some(BackendFailure::Oom) {
                // Do not make the caller wait for process-tree teardown. The
                // failure is already known; clean up in the background.
                tokio::spawn(async move {
                    let mut child = child;
                    stop_child(&mut child).await;
                });
                return Err(BackendError::new(
                    "out_of_memory",
                    format!("llama-server reported an allocation failure: {tail}"),
                )
                .retryable());
            }
            if let Ok(Some(status)) = child.try_wait() {
                if BackendFailure::classify_text(&tail) == Some(BackendFailure::Oom) {
                    return Err(BackendError::new(
                        "out_of_memory",
                        format!("llama-server exited with an allocation failure: {tail}"),
                    )
                    .retryable());
                }
                if draft_requested {
                    if let Some(kind) = classify_draft_load_exit(&tail) {
                        return Err(BackendError::new(
                            kind,
                            format!(
                                "llama-server rejected the draft flags during load with                                  {status}: {tail}"
                            ),
                        ));
                    }
                }
                return Err(BackendError::new(
                    "backend_exited",
                    format!("llama-server exited during load with {status}: {tail}"),
                ));
            }
            if tokio::net::TcpStream::connect(("127.0.0.1", self.config.port))
                .await
                .is_ok()
                && health_ready(self.config.port).await
            {
                // The child must still be the one behind the port.
                if child.try_wait().ok().flatten().is_none() {
                    break;
                }
                return Err(BackendError::new(
                    "backend_exited",
                    "llama-server exited before it became healthy",
                ));
            }
            if started.elapsed() > Duration::from_secs(120) {
                stop_child(&mut child).await;
                return Err(BackendError::timeout(
                    "llama-server did not become healthy within 120 seconds",
                ));
            }
            if let Some(cancel) = &config.cancel {
                tokio::select! {
                    _ = cancel.cancelled() => {
                        stop_child(&mut child).await;
                        return Err(BackendError::new(
                            "cancelled",
                            "the model load was cancelled",
                        ));
                    }
                    _ = tokio::time::sleep(Duration::from_millis(500)) => {}
                }
            } else {
                tokio::time::sleep(Duration::from_millis(500)).await;
            }
        }

        if let Some(path) = &self.config.pid_ledger {
            if let Some(pid) = child.id() {
                write_ledger(
                    path,
                    &PidLedger {
                        port: self.config.port,
                        pid,
                        program: canonical(&self.config.program)
                            .map(|path| path.to_string_lossy().to_string()),
                        sha256: registered_sha256(&config).map(str::to_string),
                        alias: alias.clone(),
                        started_at: now_secs(),
                    },
                );
            }
        }
        // The server must echo the alias we gave it. A listener that only
        // answers /health is not our child with our artifact.
        if let Err(error) = verify_alias(self.config.port, &alias).await {
            stop_child(&mut child).await;
            if let Some(path) = &self.config.pid_ledger {
                clear_ledger(path);
            }
            return Err(error);
        }

        let id = self.next_handle.fetch_add(1, Ordering::SeqCst);
        self.alive.store(true, Ordering::SeqCst);
        self.stats.loaded.store(1, Ordering::SeqCst);
        {
            let mut sampler = self.sampler.lock().unwrap_or_else(|p| p.into_inner());
            // Only CUDA processes appear in the nvidia-smi compute list.
            sampler.pid = if self.config.gpu == LlamaGpu::Cuda {
                child.id()
            } else {
                None
            };
            sampler.peak_used_bytes = 0;
        }
        *self.identity.lock().unwrap_or_else(|p| p.into_inner()) = Self::load_identity(&config);
        *self
            .loaded_sha256
            .lock()
            .unwrap_or_else(|p| p.into_inner()) = config.expected_sha256.clone();
        *self.child.lock().await = Some(child);
        Ok(ModelHandle {
            id: format!("llama-{id}"),
        })
    }

    async fn generate(
        &self,
        handle: &ModelHandle,
        request: GenerationRequest,
        cancel: CancellationToken,
    ) -> Result<GenerationStream> {
        if handle.id.is_empty() || self.stats.loaded.load(Ordering::SeqCst) == 0 {
            return Err(BackendError::new(
                "model_not_loaded",
                "load a model before generating",
            ));
        }
        let request_id = format!("llama-gen-{}", self.next_handle.fetch_add(1, Ordering::SeqCst));
        self.stats.requests.fetch_add(1, Ordering::SeqCst);

        let mut body = json!({
            "model": "local",
            "messages": request.messages,
            "stream": true,
            "temperature": request.temperature,
            "top_p": request.top_p,
            "max_tokens": request.max_tokens,
            "stop": request.stop,
            // An agent resends the whole conversation every turn. The slot
            // cache keeps the common prefix, so each turn prefills only the
            // new suffix instead of the full history again.
            "cache_prompt": true,
            "stream_options": { "include_usage": true },
        });
        // Tool schemas go to the engine unchanged. A model that was not trained
        // for them answers in words, which is the engine's choice to make.
        if !request.tools.is_empty() {
            body["tools"] = json!(request.tools);
            if let Some(choice) = &request.tool_choice {
                body["tool_choice"] = choice.clone();
            }
        }
        let client = reqwest::Client::new();
        let response = client
            .post(format!(
                "http://127.0.0.1:{}/v1/chat/completions",
                self.config.port
            ))
            .json(&body)
            .send()
            .await
            .map_err(|error| BackendError::new("network_error", error.to_string()))?;
        if !response.status().is_success() {
            let status = response.status();
            let text = response.text().await.unwrap_or_default();
            // A prompt that does not fit is machine-actionable: llama-server
            // reports its type and both counts, so the API can pin
            // `tokens_to_cut` instead of relaying prose.
            if let Ok(value) = serde_json::from_str::<Value>(&text) {
                let kind = value["error"]["type"].as_str().unwrap_or_default();
                if kind == "exceed_context_size_error" {
                    let prompt = value["error"]["n_prompt_tokens"].as_u64().unwrap_or(0) as u32;
                    let context = value["error"]["n_ctx"].as_u64().unwrap_or(0) as u32;
                    let message = value["error"]["message"]
                        .as_str()
                        .unwrap_or(&text)
                        .to_string();
                    return Err(BackendError::context_overflow(message, prompt, context));
                }
            }
            return Err(BackendError::new(
                "http_error",
                format!("llama.cpp returned {status}: {text}"),
            ));
        }

        let (sender, receiver) = mpsc::channel::<GenerationEvent>(64);
        let stream_request_id = request_id.clone();
        let cancel_for_task = cancel.clone();
        let stats = self.stats.clone();
        tokio::spawn(async move {
            let _ = sender
                .send(GenerationEvent::Started {
                    request_id: request_id.clone(),
                })
                .await;
            let mut bytes = response.bytes_stream();
            let mut buffer = String::new();
            let mut completion_tokens = 0u32;
            let mut prompt_tokens: Option<u32> = None;
            let mut cached_tokens: Option<u32> = None;
            let mut reported_completion: Option<u32> = None;
            let mut finish_reason = FinishReason::Stop;
            let mut tool_calls: Vec<Value> = Vec::new();
            let mut done = false;
            let started = Instant::now();

            while !done {
                let next = tokio::select! {
                    _ = cancel_for_task.cancelled() => {
                        finish_reason = FinishReason::Cancelled;
                        break;
                    }
                    next = bytes.next() => next,
                };
                let Some(chunk) = next else {
                    break;
                };
                let chunk = match chunk {
                    Ok(chunk) => chunk,
                    Err(error) => {
                        let _ = sender
                            .send(GenerationEvent::Error {
                                request_id,
                                error: BackendError::new("stream_error", error.to_string()),
                            })
                            .await;
                        return;
                    }
                };
                buffer.push_str(&String::from_utf8_lossy(&chunk));
                while let Some(index) = buffer.find("\n\n") {
                    let event = buffer[..index].to_string();
                    buffer = buffer[index + 2..].to_string();
                    for line in event.lines() {
                        let Some(data) = line.strip_prefix("data:") else {
                            continue;
                        };
                        let data = data.trim();
                        if data == "[DONE]" {
                            done = true;
                            break;
                        }
                        let Ok(value) = serde_json::from_str::<Value>(data) else {
                            continue;
                        };
                        let (usage_prompt, usage_completion, usage_cached) = parse_usage(&value);
                        if usage_prompt.is_some() {
                            prompt_tokens = usage_prompt;
                        }
                        if usage_completion.is_some() {
                            reported_completion = usage_completion;
                        }
                        if usage_cached.is_some() {
                            cached_tokens = usage_cached;
                        }
                        if let Some(reason) = value["choices"][0]["finish_reason"].as_str() {
                            finish_reason = if reason == "length" {
                                FinishReason::Length
                            } else {
                                FinishReason::Stop
                            };
                        }
                        if let Some(calls) = value["choices"][0]["delta"]["tool_calls"].as_array() {
                            for call in calls {
                                merge_tool_call(&mut tool_calls, call);
                            }
                        }
                        if let Some(text) = delta_text(&value["choices"][0]["delta"]) {
                            if sender
                                .send(GenerationEvent::Token {
                                    request_id: request_id.clone(),
                                    text: text.to_string(),
                                    index: completion_tokens,
                                })
                                .await
                                .is_err()
                            {
                                return;
                            }
                            completion_tokens += 1;
                            stats.tokens.fetch_add(1, Ordering::SeqCst);
                        }
                    }
                    if done {
                        break;
                    }
                }
            }

            let elapsed = started.elapsed().as_secs_f64();
            if elapsed > 0.0 {
                *stats
                    .last_tokens_per_sec
                    .lock()
                    .unwrap_or_else(|p| p.into_inner()) =
                    Some(completion_tokens as f64 / elapsed);
            }
            // A call is complete only at the end: the engine streams its name and
            // its arguments in pieces.
            for call in tool_calls {
                if sender
                    .send(GenerationEvent::ToolCall {
                        request_id: request_id.clone(),
                        call,
                    })
                    .await
                    .is_err()
                {
                    return;
                }
            }
            let _ = sender
                .send(GenerationEvent::Finished {
                    request_id,
                    finish_reason,
                    prompt_tokens,
                    prompt_tokens_cached: cached_tokens,
                    completion_tokens: reported_completion.unwrap_or(completion_tokens),
                    draft_counters: None,
                })
                .await;
        });

        Ok(GenerationStream::new(stream_request_id, receiver, cancel))
    }

    async fn unload_model(&self, _handle: ModelHandle) -> Result<()> {
        if self.unload_current().await {
            Ok(())
        } else {
            Err(BackendError::new(
                "backend_alive",
                "the llama-server process did not exit; the reservation stays",
            ))
        }
    }

    async fn force_stop(&self) -> Result<()> {
        let mut slot = self.child.lock().await;
        let Some(child) = slot.as_mut() else {
            self.alive.store(false, Ordering::SeqCst);
            return Ok(());
        };
        let stopped = stop_child(child).await;
        if stopped {
            *slot = None;
            self.alive.store(false, Ordering::SeqCst);
            drop(slot);
            self.clear_loaded_state();
        }
        if stopped {
            Ok(())
        } else {
            Err(BackendError::new(
                "backend_alive",
                "the llama-server process did not exit after a forced stop",
            ))
        }
    }

    fn process_alive(&self) -> bool {
        self.alive.load(Ordering::SeqCst)
    }

    async fn count_prompt_tokens(&self, messages: &[ChatMessage]) -> Option<u32> {
        // The tokenizer lives with the loaded model, so a server that is down
        // cannot count and the caller keeps its estimate. llama-server's
        // /tokenize takes one `content` string on this build, not `messages`,
        // so the chat text is joined; the template overhead it misses is a
        // few dozen tokens, far inside the estimate's error.
        if !self.alive.load(Ordering::SeqCst) {
            return None;
        }
        let joined = messages
            .iter()
            .map(|message| message.content.as_str())
            .collect::<Vec<_>>()
            .join("\n\n");
        if joined.is_empty() {
            return Some(0);
        }
        let client = reqwest::Client::new();
        let response = client
            .post(format!("http://127.0.0.1:{}/tokenize", self.config.port))
            .json(&json!({ "content": joined }))
            .send()
            .await
            .ok()?;
        if !response.status().is_success() {
            return None;
        }
        let value: Value = response.json().await.ok()?;
        let tokens = value["tokens"].as_array()?;
        Some(tokens.len().min(u32::MAX as usize) as u32)
    }

    /// Poll the child handle. The `alive` flag stays true when the server
    /// crashes, so it cannot answer this question on its own.
    async fn process_exited(&self) -> bool {
        let mut slot = self.child.lock().await;
        match slot.as_mut() {
            Some(child) => matches!(child.try_wait(), Ok(Some(_))),
            None => true,
        }
    }

    fn last_stderr(&self) -> Option<String> {
        let tail = self
            .stderr_tail
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .iter()
            .cloned()
            .collect::<Vec<_>>()
            .join("
");
        (!tail.is_empty()).then_some(tail)
    }

    fn loaded_artifact_sha256(&self) -> Option<String> {
        self.loaded_sha256
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .clone()
    }

    fn take_resource_delta(&self) -> Option<RuntimeResourceDelta> {
        let identity = self
            .identity
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .clone()?;
        let mut sampler = self.sampler.lock().unwrap_or_else(|p| p.into_inner());
        let measured = sampler.sample();
        let peak = sampler.peak_used_bytes;
        sampler.peak_used_bytes = 0;
        Some(RuntimeResourceDelta {
            model_id: identity.model_id,
            artifact_id: identity.artifact_id,
            backend: "llama.cpp".to_string(),
            hardware_id: identity.hardware_id,
            workload: identity.workload,
            planned_vram_bytes: identity.planned_vram_bytes,
            // No process row means no attributable VRAM. Store an estimated
            // zero so the API records null, never a system-wide total.
            actual_peak_vram_bytes: if measured.is_some() {
                Metric::measured(peak, now_secs())
            } else {
                Metric::estimated(0, now_secs())
            },
            planned_ram_bytes: identity.planned_ram_bytes,
            // Process-scoped RAM is not sampled yet. Estimated values cannot
            // train policy and the outcome stores null.
            actual_peak_ram_bytes: Metric::estimated(0, now_secs()),
            kv_host_bytes: None,
        })
    }
}

/// Merge one `delta.tool_calls` fragment into the calls seen so far. The engine
/// sends the id and name first, then pieces of the arguments. The index says
/// which call a fragment belongs to.
fn merge_tool_call(calls: &mut Vec<Value>, fragment: &Value) {
    let index = fragment["index"].as_u64().unwrap_or(0) as usize;
    while calls.len() <= index {
        calls.push(json!({
            "id": "",
            "type": "function",
            "function": { "name": "", "arguments": "" }
        }));
    }
    let call = &mut calls[index];
    if let Some(id) = fragment["id"].as_str().filter(|id| !id.is_empty()) {
        call["id"] = json!(id);
    }
    // The name usually comes whole, but join pieces the same way as arguments.
    if let Some(name) = fragment["function"]["name"].as_str() {
        let seen = call["function"]["name"].as_str().unwrap_or("");
        call["function"]["name"] = json!(format!("{seen}{name}"));
    }
    if let Some(arguments) = fragment["function"]["arguments"].as_str() {
        let seen = call["function"]["arguments"].as_str().unwrap_or("");
        call["function"]["arguments"] = json!(format!("{seen}{arguments}"));
    }
}

/// Switches for how llama-server runs, as opposed to what it loads: the device,
/// the thread count, the cache type, and how the answer is shaped. Kept apart
/// so a test can read the exact list.
fn extra_server_args(backend: &LlamaCppConfig, load: &ModelLoadConfig) -> Vec<String> {
    let mut args = Vec::new();
    // The server's diagnostics go to stdout, which nothing keeps: a process
    // that died after its load explained itself only through a single stderr
    // line (2026-12-16). A log file is the durable copy, next to the PID
    // ledger when the deploy records one.
    let log_file = backend
        .pid_ledger
        .as_ref()
        .and_then(|path| path.parent().map(|dir| dir.join("llama-server.log")))
        .unwrap_or_else(|| std::env::temp_dir().join("newton-llama-server.log"));
    args.push("--log-file".to_string());
    args.push(log_file.display().to_string());
    if let Some(device) = &backend.device {
        args.push("--device".to_string());
        args.push(device.clone());
    }
    if let Some(threads) = load.threads {
        args.push("-t".to_string());
        args.push(threads.to_string());
    }
    if let Some(kv) = load.kv_cache_type {
        let name = match kv {
            KvCacheType::F16 => "f16",
            KvCacheType::Q8_0 => "q8_0",
            KvCacheType::Q4_0 => "q4_0",
        };
        args.push("--cache-type-k".to_string());
        args.push(name.to_string());
        args.push("--cache-type-v".to_string());
        args.push(name.to_string());
    }
    if backend.no_mmap {
        args.push("--no-mmap".to_string());
    }
    if backend.mlock {
        args.push("--mlock".to_string());
    }
    if backend.no_thinking {
        // A template that knows the keyword answers directly; one that does not
        // know it ignores the keyword.
        args.push("--chat-template-kwargs".to_string());
        args.push("{\"enable_thinking\":false}".to_string());
    }
    // In-process DFlash2: the drafter is a registry-resolved artifact path
    // (verified at admission), passed to the same llama-server process. The
    // draft window is the autotune-visible dial -- verifying 1 + n draft
    // tokens activates more distinct experts per step on a 256-expert MoE,
    // so a large window can slow prefill. The default 4 matches the
    // runtime's MTP --spec 4 measurement, and the load config records what
    // was sent.
    if let Some(draft_path) = load
        .extra
        .get("newton.draft_model_path")
        .and_then(serde_json::Value::as_str)
    {
        args.push("--model-draft".to_string());
        args.push(draft_path.to_string());
        args.push("--spec-type".to_string());
        args.push("draft-dflash2".to_string());
        let max_draft = load
            .extra
            .get("newton.draft_max_tokens")
            .and_then(serde_json::Value::as_u64)
            .filter(|value| *value > 0)
            .unwrap_or(4);
        args.push("--spec-draft-n-max".to_string());
        args.push(max_draft.to_string());
    }
    args
}

/// The llama-server build identity, from `--version`. The raw string is
/// kept for the row; the number is what the gate compares.
struct LlamaServerVersion {
    raw: String,
    build_number: Option<u32>,
}

fn llama_server_version(program: &std::path::Path) -> Result<LlamaServerVersion> {
    let output = std::process::Command::new(program)
        .arg("--version")
        .output()
        .map_err(|error| {
            BackendError::new(
                "dflash2_build_too_old",
                format!("cannot probe {}: {error}", program.display()),
            )
        })?;
    let raw = String::from_utf8_lossy(&output.stdout).trim().to_string();
    // llama-server prints `version: <build> (<sha>)` among its lines.
    let build_number = raw
        .lines()
        .find_map(|line| line.trim().strip_prefix("version: "))
        .and_then(|rest| rest.split_whitespace().next())
        .and_then(|token| token.parse::<u32>().ok());
    Ok(LlamaServerVersion { raw, build_number })
}

/// A draft-carrying load that died on an unrecognized flag is a build
/// without the DFlash2 PR: typed, so the row says why instead of quoting
/// the engine's error string.
fn classify_draft_load_exit(tail: &str) -> Option<&'static str> {
    let lowered = tail.to_ascii_lowercase();
    let unknown_flag = lowered.contains("unknown option")
        || lowered.contains("invalid argument")
        || lowered.contains("unrecognized")
        || lowered.contains("unknown speculative type");
    let draft_flag = lowered.contains("model-draft")
        || lowered.contains("spec-type")
        || lowered.contains("draft-dflash2")
        || lowered.contains("spec-draft-n-max");
    // A build that carries `--spec-type` but not the DFlash2 value rejects the
    // ARGUMENT rather than the flag: build 10872 answers
    // "error while handling argument \"--spec-type\": unknown speculative
    // type: draft-dflash2". Both shapes mean the same thing -- this build does
    // not carry the PR -- so both are classified the same way.
    (unknown_flag && draft_flag).then_some("dflash2_not_supported_on_build")
}

/// The text a stream delta carries. Qwen-style models put their reasoning in
/// `reasoning_content`. Those tokens count toward `max_tokens`, so keep them.
/// Empty text is not a token, and content wins when both fields are set.
fn delta_text(delta: &Value) -> Option<&str> {
    ["content", "reasoning_content"]
        .into_iter()
        .find_map(|field| delta[field].as_str().filter(|text| !text.is_empty()))
}

fn parse_usage(value: &Value) -> (Option<u32>, Option<u32>, Option<u32>) {
    let usage = &value["usage"];
    (
        usage["prompt_tokens"].as_u64().map(|value| value as u32),
        usage["completion_tokens"].as_u64().map(|value| value as u32),
        usage["prompt_tokens_details"]["cached_tokens"]
            .as_u64()
            .map(|value| value as u32),
    )
}

async fn health_ready(port: u16) -> bool {
    let Ok(client) = reqwest::Client::builder()
        .timeout(Duration::from_secs(2))
        .build()
    else {
        return false;
    };
    matches!(
        client
            .get(format!("http://127.0.0.1:{port}/health"))
            .send()
            .await,
        Ok(response) if response.status().is_success()
    )
}

/// Kill the process tree and wait for the child. Returns true only when the
/// child is known to be gone.
async fn stop_child(child: &mut Child) -> bool {
    if let Some(pid) = child.id() {
        #[cfg(windows)]
        {
            let mut command = Command::new("taskkill");
            command
                .args(["/PID", &pid.to_string(), "/T", "/F"])
                .stdout(Stdio::null())
                .stderr(Stdio::null());
            use std::os::windows::process::CommandExt;
            command.as_std_mut().creation_flags(0x0800_0000);
            let _ = command.status().await;
        }
        #[cfg(unix)]
        {
            // The child leads its own process group, so the negative PID also
            // stops workers that llama.cpp started.
            let _ = std::process::Command::new("kill")
                .args(["-TERM", &format!("-{pid}")])
                .status();
            tokio::time::sleep(Duration::from_millis(500)).await;
            // A process that ignores SIGTERM must not survive the stop.
            let _ = std::process::Command::new("kill")
                .args(["-KILL", &format!("-{pid}")])
                .status();
        }
    }
    let _ = child.kill().await;
    child.wait().await.is_ok()
}

fn sha256_file(path: &Path) -> std::io::Result<String> {
    let mut file = std::fs::File::open(path)?;
    let mut hasher = Sha256::new();
    let mut buffer = vec![0u8; 1024 * 1024];
    loop {
        let read = file.read(&mut buffer)?;
        if read == 0 {
            break;
        }
        hasher.update(&buffer[..read]);
    }
    Ok(format!("{:x}", hasher.finalize()))
}

fn now_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_secs())
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use newton_core::Role;
    use std::collections::BTreeMap;

    #[test]
    fn tool_call_fragments_merge_into_one_call() {
        let mut calls: Vec<Value> = Vec::new();
        merge_tool_call(
            &mut calls,
            &json!({
                "index": 0,
                "id": "call_1",
                "type": "function",
                "function": { "name": "get_", "arguments": "{\"ci" }
            }),
        );
        merge_tool_call(
            &mut calls,
            &json!({
                "index": 0,
                "function": { "name": "weather", "arguments": "ty\":\"Lisbon\"}" }
            }),
        );
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0]["id"], "call_1");
        assert_eq!(calls[0]["function"]["name"], "get_weather");
        assert_eq!(
            calls[0]["function"]["arguments"],
            "{\"city\":\"Lisbon\"}"
        );
    }

    #[test]
    fn no_thinking_asks_the_template_to_keep_planning_out_of_the_answer() {
        let backend = LlamaCppConfig {
            no_thinking: true,
            ..Default::default()
        };
        let args = extra_server_args(&backend, &ModelLoadConfig::default());
        // The log file comes first and is always there; the template switch is
        // what this test is about.
        assert_eq!(
            args,
            vec![
                "--log-file",
                args[1].as_str(),
                "--chat-template-kwargs",
                "{\"enable_thinking\":false}"
            ]
        );
    }

    /// The only extra argument a default backend adds is the log file, so a
    /// server that dies can be read afterwards. Everything else stays opt-in.
    #[test]
    fn a_default_backend_adds_only_the_log_file() {
        let backend = LlamaCppConfig::default();
        let args = extra_server_args(&backend, &ModelLoadConfig::default());
        assert_eq!(args.first().map(String::as_str), Some("--log-file"));
        assert_eq!(args.len(), 2, "unexpected arguments: {args:?}");
        let expected = backend
            .pid_ledger
            .as_ref()
            .and_then(|path| path.parent().map(|dir| dir.join("llama-server.log")))
            .unwrap_or_else(|| std::env::temp_dir().join("newton-llama-server.log"));
        assert_eq!(args[1], expected.display().to_string());
    }

    #[test]
    fn cpu_only_capabilities_do_not_claim_gpu_offload() {
        let backend = LlamaCppBackend::new(LlamaCppConfig::default());
        assert!(!backend.config.no_mmap, "mmap must be the default");
        let capabilities = backend.capabilities();
        assert!(!capabilities.gpu_layer_offload);
        assert_eq!(capabilities.accelerators, vec![Accelerator::Cpu]);
        assert!(!capabilities.moe_expert_cache);
        assert!(!capabilities.moe_expert_cache_accounting);
        assert!(capabilities.kv_cache_control);
    }

    #[tokio::test]
    async fn load_refuses_a_port_held_by_another_process() {
        // A stale llama-server on the port would answer the health check and
        // the engine would generate with the wrong model.
        let listener = tokio::net::TcpListener::bind(("127.0.0.1", 0))
            .await
            .unwrap();
        let port = listener.local_addr().unwrap().port();
        let backend = LlamaCppBackend::new(LlamaCppConfig {
            program: std::path::PathBuf::from("missing-llama-server"),
            port,
            ..Default::default()
        });
        let error = backend
            .load_model(ModelLoadConfig {
                model_path: "probe.gguf".into(),
                ..Default::default()
            })
            .await
            .unwrap_err();
        assert_eq!(error.code, "port_in_use_foreign_process");
        assert!(
            error.message.contains("taskkill") || error.message.contains("kill -9"),
            "the error must tell the user how to stop the foreign process: {}",
            error.message
        );
        assert!(!backend.process_alive(), "no child may be left running");
        drop(listener);
    }

    #[test]
    fn a_build_that_rejects_the_spec_type_value_is_still_a_missing_pr() {
        // The real stderr from the build installed on this machine
        // (spark-x25/bin-b10872, build 10872): it carries `--spec-type` but not
        // the DFlash2 value, and rejects the ARGUMENT rather than the flag. The
        // earlier classifier only knew "unknown option"/"invalid argument", so
        // this shape surfaced as a raw startup error instead of a typed
        // refusal.
        let observed = "error while handling argument \"--spec-type\": unknown speculative type: draft-dflash2";
        assert_eq!(
            classify_draft_load_exit(observed),
            Some("dflash2_not_supported_on_build")
        );
        // The older shape still classifies.
        assert_eq!(
            classify_draft_load_exit("error: unknown option --spec-type"),
            Some("dflash2_not_supported_on_build")
        );
        // A failure that is not about the draft flags stays unclassified.
        assert_eq!(classify_draft_load_exit("error: failed to load model"), None);
    }

    #[tokio::test]
    async fn dflash2_build_pre_check_refuses_before_gen_send() {
        // The version gate runs before any spawn: a build below the
        // attested minimum is refused with the typed reason and the stub's
        // serve-mode marker never appears -- nothing was launched.
        let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../target/test-tmp")
            .join(format!(
                "dflash2-precheck-{}-{}",
                std::process::id(),
                std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .unwrap()
                    .as_nanos()
            ));
        std::fs::create_dir_all(&dir).unwrap();
        let marker = dir.join("spawned.marker");
        let stub = dir.join("old-llama.cmd");
        std::fs::write(
            &stub,
            format!(
                "@echo off
if \"%~1\"==\"--version\" (
  echo version: 1000 (stub)
  exit /b 0
)
echo spawned > \"{}\"
",
                marker.display()
            ),
        )
        .unwrap();

        let listener = tokio::net::TcpListener::bind(("127.0.0.1", 0))
            .await
            .unwrap();
        let port = listener.local_addr().unwrap().port();
        drop(listener);

        let backend = LlamaCppBackend::new(LlamaCppConfig {
            program: stub,
            port,
            min_dflash2_build: Some(2000),
            ..Default::default()
        });
        let mut extra = BTreeMap::new();
        extra.insert(
            "newton.draft_model_path".to_string(),
            serde_json::json!("draft.gguf"),
        );
        let error = backend
            .load_model(ModelLoadConfig {
                model_path: "target.gguf".into(),
                extra,
                ..Default::default()
            })
            .await
            .unwrap_err();
        assert_eq!(error.code, "dflash2_build_too_old");
        assert!(
            !marker.exists(),
            "no llama-server may be spawned once the version gate refuses"
        );
    }

    #[tokio::test]
    async fn startup_scan_refuses_a_foreign_listener() {
        let listener = tokio::net::TcpListener::bind(("127.0.0.1", 0))
            .await
            .unwrap();
        let port = listener.local_addr().unwrap().port();
        let error = scan_startup_orphans(port, Path::new("missing-llama-server"), None)
            .await
            .unwrap_err();
        assert_eq!(error.code, "orphan_server_detected");
        assert!(
            error.message.contains("taskkill") || error.message.contains("kill -9"),
            "the startup error must name the stop command: {}",
            error.message
        );
        drop(listener);
    }

    #[tokio::test]
    async fn startup_scan_ignores_a_free_port() {
        let listener = tokio::net::TcpListener::bind(("127.0.0.1", 0))
            .await
            .unwrap();
        let port = listener.local_addr().unwrap().port();
        drop(listener);
        assert!(scan_startup_orphans(port, Path::new("missing"), None)
            .await
            .unwrap()
            .is_none());
    }

    #[test]
    fn verbatim_paths_compare_equal() {
        assert_eq!(
            normalize_path(Path::new(r"\\?\C:\models\llama-server.exe")),
            normalize_path(Path::new(r"C:\models\llama-server.exe")),
        );
    }

    #[test]
    fn handshake_alias_must_match() {
        let hash = "0123456789abcdef";
        let token = "fedcba9876543210";
        let exact = format!("newton-{hash}-{token}");
        let body = json!({ "models": [{ "name": exact }] });
        // The exact alias is the only match.
        assert!(alias_matches(&body, &exact));
        // The same alias with another server run is not a match.
        assert!(!alias_matches(
            &body,
            &format!("newton-{hash}-0000000000000000")
        ));
        // An alias built from another weight hash is not a match.
        assert!(!alias_matches(
            &body,
            &format!("newton-aaaaaaaaaaaaaaaa-{token}")
        ));
        // A name without a hash part is not a match.
        assert!(!alias_matches(
            &json!({ "models": [{ "name": "newton" }] }),
            &exact
        ));
    }

    #[test]
    fn alias_verdict_names_the_mismatch() {
        let hash = "0123456789abcdef";
        let token = "fedcba9876543210";
        let exact = format!("newton-{hash}-{token}");
        let same_hash = format!("newton-{hash}-1111111111111111");
        let other_hash = format!("newton-aaaaaaaaaaaaaaaa-{token}");

        let json = |name: &str| json!({ "models": [{ "name": name }] });
        assert_eq!(alias_verdict(&json(&exact), &exact), AliasVerdict::Match);
        // Same weights, another token: a stale server for this model.
        assert_eq!(
            alias_verdict(&json(&same_hash), &exact),
            AliasVerdict::AliasMismatch
        );
        // Another weight hash: this server did not load our artifact.
        assert_eq!(
            alias_verdict(&json(&other_hash), &exact),
            AliasVerdict::WeightHashMismatch
        );
        // No alias at all.
        assert_eq!(
            alias_verdict(&json!({ "models": [] }), &exact),
            AliasVerdict::AliasMismatch
        );
    }

    async fn models_server(body: Value) -> (u16, tokio::task::JoinHandle<()>) {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        let listener = tokio::net::TcpListener::bind(("127.0.0.1", 0))
            .await
            .unwrap();
        let port = listener.local_addr().unwrap().port();
        let payload = body.to_string();
        let handle = tokio::spawn(async move {
            let (mut socket, _) = listener.accept().await.unwrap();
            let mut request = [0u8; 2048];
            let _ = socket.read(&mut request).await;
            let response = format!(
                "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{}",
                payload.len(),
                payload
            );
            let _ = socket.write_all(response.as_bytes()).await;
        });
        (port, handle)
    }

    #[tokio::test]
    async fn verify_alias_rejects_another_weight_hash_with_a_typed_reason() {
        let exact = handshake_alias(Some("0123456789abcdef0123"));
        let stale = handshake_alias(Some("aaaaaaaaaaaaaaaaaaaa"));
        let (port, server) = models_server(json!({ "models": [{ "name": stale }] })).await;
        let error = verify_alias(port, &exact).await.unwrap_err();
        assert_eq!(error.code, "weight_hash_mismatch");
        server.await.unwrap();
    }

    #[tokio::test]
    async fn verify_alias_rejects_a_stale_server_for_the_same_weights() {
        let exact = handshake_alias(Some("0123456789abcdef0123"));
        let stale = handshake_alias(Some("0123456789abcdef0123"));
        let (port, server) = models_server(json!({ "models": [{ "name": stale }] })).await;
        let error = verify_alias(port, &exact).await.unwrap_err();
        assert_eq!(error.code, "alias_mismatch");
        server.await.unwrap();
    }

    #[test]
    fn cuda_capabilities_are_opt_in() {
        let backend = LlamaCppBackend::new(LlamaCppConfig {
            gpu: LlamaGpu::Cuda,
            ..Default::default()
        });
        let capabilities = backend.capabilities();
        assert!(capabilities.gpu_layer_offload);
        assert!(capabilities.supports_accelerator(Accelerator::Cuda));
    }

    #[test]
    fn vulkan_capabilities_are_declared_as_vulkan() {
        let backend = LlamaCppBackend::new(LlamaCppConfig {
            gpu: LlamaGpu::Vulkan,
            ..Default::default()
        });
        let capabilities = backend.capabilities();
        assert!(capabilities.gpu_layer_offload);
        assert!(capabilities.supports_accelerator(Accelerator::Vulkan));
        assert!(
            !capabilities.supports_accelerator(Accelerator::Cuda),
            "a Vulkan build must not report CUDA"
        );
        assert!(capabilities
            .kv_cache_placement
            .contains(&MemoryPlacement::Vram));
    }

    #[test]
    fn sums_only_the_server_process_rows() {
        let rows = "33328, 1200\n62596, 42\n62596, 8\n777, 9000\n";
        assert_eq!(
            parse_compute_apps(rows, 62596),
            Some(50 * 1024 * 1024),
            "only the requested PID may contribute"
        );
        assert_eq!(parse_compute_apps(rows, 999), None);
    }

    #[test]
    fn forwards_reasoning_content_as_a_token() {
        // Qwen4 sends its first tokens only in reasoning_content. Dropping
        // them made a long answer arrive empty and end on the length limit.
        let reasoning = json!({ "reasoning_content": "Let me think." });
        assert_eq!(delta_text(&reasoning), Some("Let me think."));
        // An empty content field must not hide the reasoning beside it.
        let empty_content = json!({ "content": "", "reasoning_content": "Let me think." });
        assert_eq!(delta_text(&empty_content), Some("Let me think."));
        let answer = json!({ "content": "The answer." });
        assert_eq!(delta_text(&answer), Some("The answer."));
        // Content wins when both fields are set.
        let both = json!({ "content": "A", "reasoning_content": "B" });
        assert_eq!(delta_text(&both), Some("A"));
        // The role, empty and final chunks must not count as a token.
        assert_eq!(delta_text(&json!({ "role": "assistant", "content": null })), None);
        assert_eq!(delta_text(&json!({ "content": "", "reasoning_content": "" })), None);
        assert_eq!(delta_text(&json!({})), None);
    }

    #[test]
    fn parses_stream_usage_without_inventing_zero() {
        let without = json!({ "choices": [] });
        assert_eq!(parse_usage(&without), (None, None, None));
        let with = json!({
            "choices": [],
            "usage": { "prompt_tokens": 44, "completion_tokens": 16, "total_tokens": 60 }
        });
        assert_eq!(parse_usage(&with), (Some(44), Some(16), None));
        let cached = json!({
            "choices": [],
            "usage": {
                "prompt_tokens": 44,
                "completion_tokens": 16,
                "prompt_tokens_details": { "cached_tokens": 40 }
            }
        });
        assert_eq!(parse_usage(&cached), (Some(44), Some(16), Some(40)));
    }

    #[test]
    fn load_identity_requires_registry_ids() {
        let mut extra = BTreeMap::new();
        assert!(LlamaCppBackend::load_identity(&ModelLoadConfig {
            model_path: "m.gguf".into(),
            extra: extra.clone(),
            ..Default::default()
        })
        .is_none());
        extra.insert("newton.model_id".into(), json!("model_1"));
        extra.insert("newton.artifact_id".into(), json!("sha256:abc"));
        extra.insert("newton.planned_vram_bytes".into(), json!(1024));
        let identity = LlamaCppBackend::load_identity(&ModelLoadConfig {
            model_path: "m.gguf".into(),
            extra,
            ..Default::default()
        })
        .unwrap();
        assert_eq!(identity.model_id.as_str(), "model_1");
        assert_eq!(identity.planned_vram_bytes, 1024);
    }

    #[test]
    fn role_serializes_for_openai() {
        let message = newton_core::ChatMessage {
            role: Role::User,
            content: "hi".into(),
            tool_call_id: None,
            tool_calls: None,
        };
        assert_eq!(serde_json::to_value(message).unwrap()["role"], "user");
    }
}
