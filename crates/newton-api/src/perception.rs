//! Phase 0 perception sidecar process.
//!
//! It is a sibling of a loaded LLM, not a backend in the model registry. Newton
//! owns the process, the port and the RAM claim. The Python script loads a CPU
//! encoder and serves `/embed`. Production is one process. The stop test adds a
//! real worker child, so every stop targets both PIDs.

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use axum::http::StatusCode;
use serde_json::{json, Value};
use tokio::io::{AsyncBufReadExt, BufReader};
use tokio::process::{Child, Command};
use tokio::sync::Mutex;
use tokio_util::sync::CancellationToken;

use crate::error::ApiError;

/// The claim table in RFC 0012. A size that is not here is not admitted.
pub const XTINY_CLAIM_BYTES: u64 = 800 * 1024 * 1024;
pub const TINY_CLAIM_BYTES: u64 = 1500 * 1024 * 1024;
const START_TIMEOUT: Duration = Duration::from_secs(180);
const EMBED_TIMEOUT: Duration = Duration::from_secs(120);
const STOP_TIMEOUT: Duration = Duration::from_secs(5);

/// Check the request against the encoder contract before a process starts.
/// `x` is `(windows, channels, samples)` and `channel_positions` is
/// `(channels, features)`, expanded to the window count. fMRI has no
/// positions. The spike tests skip the position requirement.
pub fn validate_embed_request(
    config: &PerceptionConfig,
    tensor_len: usize,
    shape: Option<&[usize]>,
    channel_positions: Option<&[Vec<f32>]>,
) -> Result<(), ApiError> {
    let mut channels = 1;
    if let Some(shape) = shape {
        if shape.is_empty() {
            return Err(ApiError::bad_request("shape must not be empty"));
        }
        if config.device == "fmri" {
            if shape.len() != 2 && shape.len() != 3 {
                return Err(ApiError::bad_request(
                    "fMRI shape must be [windows, grayordinates]",
                ));
            }
        } else if shape.len() != 3 {
            return Err(ApiError::bad_request(
                "shape must be [windows, channels, samples]",
            ));
        }
        let expected = shape
            .iter()
            .try_fold(1usize, |total, dim| total.checked_mul(*dim))
            .ok_or_else(|| ApiError::bad_request("shape is too large"))?;
        if expected != tensor_len {
            return Err(ApiError::bad_request(format!(
                "the tensor has {tensor_len} values; the shape needs {expected}"
            )));
        }
        if shape.len() >= 2 {
            channels = shape[1];
        }
    }
    if config.spike || config.device == "fmri" {
        return Ok(());
    }
    let positions = channel_positions.ok_or_else(|| {
        ApiError::bad_request(format!(
            "channel_positions is required for the {} input",
            config.device
        ))
    })?;
    if positions.is_empty() || positions[0].is_empty() {
        return Err(ApiError::bad_request("channel_positions is empty"));
    }
    let width = positions[0].len();
    if positions.len() != channels || positions.iter().any(|row| row.len() != width) {
        return Err(ApiError::bad_request(format!(
            "channel_positions must have {channels} rows with {width} values each"
        )));
    }
    Ok(())
}

/// Refuse a sidecar start without both user files. The Python side runs the
/// real `universal-brain` loader; this check gives a typed error before a
/// spawn. The weights path is a local UBM checkpoint: a folder with
/// `config.json` and `model.safetensors`, or a checkpoint file the loader
/// accepts.
pub fn validate_inputs(config: &PerceptionConfig) -> Result<(), ApiError> {
    if config.spike {
        return Ok(());
    }
    let weights = config.weights.as_ref().ok_or_else(|| {
        ApiError::new(
            StatusCode::SERVICE_UNAVAILABLE,
            "perception_weights_missing",
            "set NEWTON_PERCEPTION_WEIGHTS to the user-supplied weights file",
        )
    })?;
    if !weights.exists() {
        return Err(ApiError::new(
            StatusCode::SERVICE_UNAVAILABLE,
            "perception_weights_missing",
            format!(
                "the perception weights are missing: {}",
                weights.display()
            ),
        ));
    }
    if weights.is_file()
        && weights
            .extension()
            .and_then(|extension| extension.to_str())
            .is_some_and(|extension| extension.eq_ignore_ascii_case("json"))
    {
        return Err(ApiError::new(
            StatusCode::SERVICE_UNAVAILABLE,
            "perception_weights_invalid",
            "the weights path is a JSON file, not a UBM checkpoint; the JSON projection is a test fixture only",
        ));
    }
    if weights.is_dir() && !weights.join("config.json").is_file() {
        return Err(ApiError::new(
            StatusCode::SERVICE_UNAVAILABLE,
            "perception_weights_invalid",
            format!(
                "the UBM checkpoint folder has no config.json: {}",
                weights.display()
            ),
        ));
    }

    let license = config.license.as_ref().ok_or_else(|| {
        ApiError::new(
            StatusCode::SERVICE_UNAVAILABLE,
            "perception_license_missing",
            "set NEWTON_PERCEPTION_LICENSE to the license record for these weights",
        )
    })?;
    if !license.is_file() {
        return Err(ApiError::new(
            StatusCode::SERVICE_UNAVAILABLE,
            "perception_license_missing",
            format!(
                "the perception license record is missing: {}",
                license.display()
            ),
        ));
    }
    let text = std::fs::read_to_string(license).map_err(|error| {
        ApiError::new(
            StatusCode::SERVICE_UNAVAILABLE,
            "perception_license_invalid",
            format!("cannot read the license record: {error}"),
        )
    })?;
    let record: Value = serde_json::from_str(&text).map_err(|error| {
        ApiError::new(
            StatusCode::SERVICE_UNAVAILABLE,
            "perception_license_invalid",
            format!("the license record is not JSON: {error}"),
        )
    })?;
    let name = record.get("license").and_then(Value::as_str).unwrap_or("");
    if !name.to_lowercase().contains("cc by-nc") {
        return Err(ApiError::new(
            StatusCode::SERVICE_UNAVAILABLE,
            "perception_license_invalid",
            "the license record is not CC BY-NC",
        ));
    }
    for field in ["revision", "source_url"] {
        if record
            .get(field)
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim()
            .is_empty()
        {
            return Err(ApiError::new(
                StatusCode::SERVICE_UNAVAILABLE,
                "perception_license_invalid",
                format!("the license record has no {field}"),
            ));
        }
    }
    Ok(())
}

pub fn claim_bytes(model: &str) -> Option<u64> {
    match model {
        "xtiny" => Some(XTINY_CLAIM_BYTES),
        "tiny" => Some(TINY_CLAIM_BYTES),
        _ => None,
    }
}

/// The claim held for one sidecar. Its presence in `AppState` is the claim:
/// the tree must be dead before the state takes it out.
#[derive(Debug, Clone)]
pub struct PerceptionClaim {
    pub model: String,
}

/// Where the sidecar program lives. Tests and the desktop app can both use the
/// repo script; an installed build must ship `tools/perception_sidecar.py`.
#[derive(Debug, Clone)]
pub struct PerceptionConfig {
    pub python: PathBuf,
    pub script: PathBuf,
    /// The user's UBM checkpoint: a folder with `config.json` and
    /// `model.safetensors`, or a checkpoint file the loader accepts.
    pub weights: Option<PathBuf>,
    /// The license record for those exact weights. None refuses the start.
    pub license: Option<PathBuf>,
    /// One of `eeg`, `meg`, `ieeg`, `fmri` or `fnirs`.
    pub device: String,
    /// Test-only deterministic encoder. Never true in production.
    pub(crate) spike: bool,
    /// Test-only sleeping child. It gives the stop path a real tree. Never
    /// true in production.
    pub(crate) test_worker: bool,
    /// Test seam: make `/embed` slow enough that engine off lands inside it.
    pub embed_delay_ms: u64,
}

impl Default for PerceptionConfig {
    fn default() -> Self {
        Self {
            python: PathBuf::from("python"),
            script: PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("../../tools/perception_sidecar.py"),
            weights: std::env::var_os("NEWTON_PERCEPTION_WEIGHTS").map(PathBuf::from),
            license: std::env::var_os("NEWTON_PERCEPTION_LICENSE").map(PathBuf::from),
            device: std::env::var("NEWTON_PERCEPTION_DEVICE")
                .unwrap_or_else(|_| "eeg".to_string()),
            spike: false,
            test_worker: false,
            embed_delay_ms: 0,
        }
    }
}

/// One active `/embed` run. The first caller to `claim` owns the terminal row.
/// Engine off claims before it cancels, so a late success cannot rewrite the
/// off row.
pub struct ActiveEmbed {
    pub outcome_id: i64,
    pub token: CancellationToken,
    claimed: AtomicBool,
}

impl ActiveEmbed {
    pub fn new(outcome_id: i64) -> Self {
        Self {
            outcome_id,
            token: CancellationToken::new(),
            claimed: AtomicBool::new(false),
        }
    }

    pub fn claim(&self) -> bool {
        !self.claimed.swap(true, Ordering::SeqCst)
    }

    
}

pub struct PerceptionSidecar {
    pub claim: PerceptionClaim,
    pub pid: u32,
    pub child_pid: u32,
    pub port: u16,
    child: Mutex<Child>,
}

impl PerceptionSidecar {
    /// Start the Python process and wait for its READY line. A script that
    /// cannot start leaves no claim and no process.
    pub(crate) async fn spawn(
        config: &PerceptionConfig,
        model: &str,
        start: &CancellationToken,
    ) -> Result<Self, ApiError> {
        if !config.script.is_file() {
            return Err(ApiError::new(
                StatusCode::SERVICE_UNAVAILABLE,
                "perception_sidecar_missing",
                format!(
                    "the perception sidecar script is missing: {}",
                    config.script.display()
                ),
            ));
        }
        let port = free_port()?;
        let mut command = Command::new(&config.python);
        command
            .arg(&config.script)
            .arg("--model")
            .arg(model)
            .arg("--device")
            .arg(&config.device)
            .arg("--port")
            .arg(port.to_string())
            .arg("--embed-delay-ms")
            .arg(config.embed_delay_ms.to_string())
            .stdin(std::process::Stdio::null())
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped())
            .kill_on_drop(true);
        if config.spike {
            command
                .arg("--spike")
                .env("NEWTON_PERCEPTION_ALLOW_SPIKE", "1");
            if config.test_worker {
                command.arg("--test-worker");
            }
        } else if let (Some(weights), Some(license)) = (&config.weights, &config.license) {
            command
                .arg("--weights")
                .arg(weights)
                .arg("--license")
                .arg(license);
        } else {
            return Err(ApiError::new(
                StatusCode::SERVICE_UNAVAILABLE,
                "perception_weights_missing",
                "the perception weights or license record is missing",
            ));
        }
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            command.as_std_mut().creation_flags(0x0800_0000);
        }
        let mut child = command.spawn().map_err(|error| {
            ApiError::new(
                StatusCode::SERVICE_UNAVAILABLE,
                "perception_unavailable",
                format!("cannot start the perception sidecar: {error}"),
            )
        })?;
        let stdout = child.stdout.take().ok_or_else(|| {
            ApiError::internal("the perception sidecar has no stdout pipe")
        })?;
        let stderr = child.stderr.take();
        let mut lines = BufReader::new(stdout).lines();
        let child_pid = child.id();
        let line = tokio::select! {
            result = tokio::time::timeout(START_TIMEOUT, lines.next_line()) => result
                .map_err(|_| {
                    ApiError::new(
                        StatusCode::SERVICE_UNAVAILABLE,
                        "perception_unavailable",
                        format!(
                            "the perception sidecar did not print READY in {} s",
                            START_TIMEOUT.as_secs()
                        ),
                    )
                })?
                .map_err(|error| {
                    ApiError::new(
                        StatusCode::SERVICE_UNAVAILABLE,
                        "perception_unavailable",
                        format!("cannot read the perception READY line: {error}"),
                    )
                })?
                .ok_or_else(|| {
                    ApiError::new(
                        StatusCode::SERVICE_UNAVAILABLE,
                        "perception_unavailable",
                        "the perception sidecar exited before READY",
                    )
                })?,
            _ = start.cancelled() => {
                if let Some(pid) = child_pid {
                    let _ = stop_pid(pid);
                }
                let _ = child.kill().await;
                let _ = tokio::time::timeout(STOP_TIMEOUT, child.wait()).await;
                return Err(ApiError::new(
                    StatusCode::SERVICE_UNAVAILABLE,
                    "interrupted_by_engine_off",
                    "engine off stopped the sidecar load",
                ));
            }
        };
        if let Some(message) = line.strip_prefix("ERROR: ") {
            return Err(ApiError::new(
                StatusCode::SERVICE_UNAVAILABLE,
                "perception_unavailable",
                message.to_string(),
            ));
        }
        let ready = Ready::parse(&line).ok_or_else(|| {
            ApiError::new(
                StatusCode::SERVICE_UNAVAILABLE,
                "perception_unavailable",
                format!("the perception sidecar sent a bad READY line: {line}"),
            )
        })?;

        tokio::spawn(async move {
            while let Ok(Some(_)) = lines.next_line().await {}
        });
        if let Some(stderr) = stderr {
            tokio::spawn(async move {
                let mut lines = BufReader::new(stderr).lines();
                while let Ok(Some(line)) = lines.next_line().await {
                    tracing::debug!(target: "newton_perception", "{line}");
                }
            });
        }

        Ok(Self {
            claim: PerceptionClaim {
                model: model.to_string(),
            },
            pid: ready.pid,
            child_pid: ready.child_pid,
            port: ready.port,
            child: Mutex::new(child),
        })
    }

    /// True while either the parent or its worker is alive.
    pub fn process_alive(&self) -> bool {
        pid_alive(self.pid) || (self.child_pid != 0 && pid_alive(self.child_pid))
    }

    /// Kill the tree and wait until both PIDs are gone. An error keeps the
    /// claim: a live worker may still hold RAM.
    pub async fn force_stop(&self) -> Result<(), String> {
        if !self.process_alive() {
            return Ok(());
        }
        if self.pid != 0 {
            let _ = stop_pid(self.pid);
        }
        if self.child_pid != 0 {
            let _ = stop_pid(self.child_pid);
        }
        let deadline = Instant::now() + STOP_TIMEOUT;
        while self.process_alive() {
            if Instant::now() >= deadline {
                return Err(format!(
                    "the perception process tree ({} and {}) did not exit after a forced stop",
                    self.pid, self.child_pid
                ));
            }
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
        let mut child = self.child.lock().await;
        let _ = tokio::time::timeout(Duration::from_secs(1), child.wait()).await;
        Ok(())
    }

    /// POST a tensor to `/embed`. The reply carries the sidecar's own model
    /// name and mode, so the caller never guesses what ran.
    pub async fn embed(
        &self,
        tensor: &[f32],
        shape: Option<&[usize]>,
        channel_positions: Option<&[Vec<f32>]>,
    ) -> Result<Value, ApiError> {
        let client = reqwest::Client::builder()
            .timeout(EMBED_TIMEOUT)
            .build()
            .map_err(|error| ApiError::internal(error.to_string()))?;
        let mut body = json!({ "tensor": tensor });
        if let Some(shape) = shape {
            body["shape"] = json!(shape);
        }
        if let Some(positions) = channel_positions {
            body["channel_positions"] = json!(positions);
        }
        let response = client
            .post(format!("http://127.0.0.1:{}/embed", self.port))
            .json(&body)
            .send()
            .await
            .map_err(|error| {
                ApiError::new(
                    StatusCode::BAD_GATEWAY,
                    "backend_exited",
                    format!("the perception sidecar did not answer: {error}"),
                )
            })?;
        let status = response.status();
        let value: Value = response.json().await.map_err(|error| {
            ApiError::new(
                StatusCode::BAD_GATEWAY,
                "backend_exited",
                format!("the perception sidecar sent a bad reply: {error}"),
            )
        })?;
        if !status.is_success() {
            let message = value
                .get("error")
                .and_then(Value::as_str)
                .unwrap_or("the perception sidecar refused the request");
            return Err(ApiError::new(
                StatusCode::BAD_GATEWAY,
                "perception_embed_failed",
                message,
            ));
        }
        Ok(value)
    }
}

struct Ready {
    pid: u32,
    child_pid: u32,
    port: u16,
}

impl Ready {
    fn parse(line: &str) -> Option<Self> {
        let mut parts = line.split_whitespace();
        if parts.next() != Some("READY") {
            return None;
        }
        let mut pid = None;
        let mut child_pid = None;
        let mut port = None;
        for part in parts {
            if let Some(value) = part.strip_prefix("pid=") {
                pid = value.parse().ok();
            }
            if let Some(value) = part.strip_prefix("child_pid=") {
                child_pid = value.parse().ok();
            }
            if let Some(value) = part.strip_prefix("port=") {
                port = value.parse().ok();
            }
        }
        Some(Self {
            pid: pid?,
            child_pid: child_pid?,
            port: port?,
        })
    }
}

fn free_port() -> Result<u16, ApiError> {
    let listener = std::net::TcpListener::bind("127.0.0.1:0")
        .map_err(|error| ApiError::internal(format!("cannot find a free port: {error}")))?;
    listener
        .local_addr()
        .map(|address| address.port())
        .map_err(|error| ApiError::internal(format!("cannot read the free port: {error}")))
}

fn pid_alive(pid: u32) -> bool {
    #[cfg(windows)]
    {
        let output = std::process::Command::new("tasklist")
            .args(["/FI", &format!("PID eq {pid}"), "/NH", "/FO", "CSV"])
            .output();
        match output {
            Ok(output) => String::from_utf8_lossy(&output.stdout).contains(&format!("\"{pid}\"")),
            Err(_) => false,
        }
    }
    #[cfg(unix)]
    {
        std::process::Command::new("kill")
            .args(["-0", &pid.to_string()])
            .status()
            .map(|status| status.success())
            .unwrap_or(false)
    }
    #[cfg(not(any(windows, unix)))]
    {
        let _ = pid;
        false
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
            .args(["-9", &pid.to_string()])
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn claim_table_matches_the_rfc() {
        assert_eq!(claim_bytes("xtiny"), Some(800 * 1024 * 1024));
        assert_eq!(claim_bytes("tiny"), Some(1500 * 1024 * 1024));
        assert_eq!(claim_bytes("base"), None);
    }

    #[test]
    fn embed_request_checks_the_shape_and_positions() {
        let config = PerceptionConfig {
            device: "eeg".to_string(),
            ..Default::default()
        };
        let positions = vec![vec![0.0_f32, 0.0, 0.0], vec![0.0, 0.0, 0.0]];
        assert!(validate_embed_request(&config, 4, Some(&[1, 2, 2]), Some(&positions)).is_ok());
        assert!(validate_embed_request(&config, 3, Some(&[1, 2, 2]), Some(&positions)).is_err());
        assert!(validate_embed_request(&config, 4, Some(&[1, 2, 2]), None).is_err());
        assert!(validate_embed_request(&config, 8, Some(&[2, 4, 1]), Some(&positions)).is_err());
        assert!(validate_embed_request(&config, 4, Some(&[2, 2]), Some(&positions)).is_err());
        assert!(validate_embed_request(&config, 4, Some(&[]), Some(&positions)).is_err());
        let fmri = PerceptionConfig {
            device: "fmri".to_string(),
            ..Default::default()
        };
        assert!(validate_embed_request(&fmri, 4, Some(&[1, 4]), None).is_ok());
        assert!(validate_embed_request(&fmri, 4, Some(&[4]), None).is_err());
        assert!(validate_embed_request(&fmri, 4, Some(&[]), None).is_err());
        let spike = PerceptionConfig {
            spike: true,
            ..Default::default()
        };
        assert!(validate_embed_request(&spike, 3, None, None).is_ok());
    }

    #[test]
    fn a_json_file_is_not_a_checkpoint() {
        let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../target/test-tmp");
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join(format!(
            "newton-perception-json-{}.json",
            std::process::id()
        ));
        std::fs::write(&path, "{}").unwrap();
        let config = PerceptionConfig {
            weights: Some(path.clone()),
            ..Default::default()
        };
        let error = validate_inputs(&config).unwrap_err();
        assert_eq!(error.code, "perception_weights_invalid");
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn production_config_has_no_test_worker() {
        let config = PerceptionConfig::default();
        assert!(!config.spike);
        assert!(!config.test_worker);
    }

    #[test]
    fn ready_line_names_both_pids() {
        let ready = Ready::parse("READY pid=10 child_pid=11 port=9000 model=xtiny").unwrap();
        assert_eq!(ready.pid, 10);
        assert_eq!(ready.child_pid, 11);
        assert_eq!(ready.port, 9000);
        assert!(Ready::parse("not ready").is_none());
    }
}
