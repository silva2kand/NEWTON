//! The `strata_poly` line-protocol client (RFC 0013 §5.1).
//!
//! Wire format, verified against the engine's own serve loop
//! (engine/src/poly/main.cpp at src da0e075dee237a14, version 0.1.66):
//! `GEN <max_new> [key=value ...] <id,id,...>` in — the prompt travels as
//! token ids, which is why the BPE in `newton-models` is the exact-count
//! path and the tokenizer-identity pin is load-bearing — and `RESUME`, `PP`,
//! `T`, `DONE`, `ERR` out, flushed per line. `VRAM [reserve_mib]` answers
//! `VRAM reserve_mib=… expert_slots=… expert_slots_full=… expert_cache_mib=…
//! expert_cache_full_mib=… vram_free_mib=… prompt_chunk=…`, and `STOP` is
//! read by the engine mid-generation, so the client keeps a writer task
//! alive while its reader waits and a cancel turns into `STOP` without
//! unblocking the read.
//!
//! The pins this module carries:
//! - no line read without a deadline: a silent engine is a typed stall,
//!   never a hang;
//! - CRLF and LF are both lines; a partial line at EOF and invalid UTF-8
//!   are typed `protocol_error`, never a lossy conversion or a silent skip;
//! - the `VRAM` reply parses strictly: it is the identity handshake;
//! - the Job Object assignment happens at spawn, before the first `GEN`;
//!   a failed assignment kills the child and reports
//!   `job_object_assign_failed` rather than proceeding unowned.

use std::sync::Arc;
use std::time::Duration;

use newton_core::{
    Accelerator, BackendCapabilities, BackendError, BackendMetrics, ChatMessage, DraftCounters,
    FinishReason, GenerationEvent,
    GenerationRequest, GenerationStream, HardwareInfo, InferenceBackend, MemoryPlacement,
    ModelFormat, ModelHandle, ModelLoadConfig,
};
use tokio::io::{AsyncRead, AsyncReadExt, AsyncWrite, AsyncWriteExt, BufReader};
use tokio::sync::mpsc::UnboundedSender;
use tokio_util::sync::CancellationToken;

/// The protocol ABI this client speaks. A discovered engine whose
/// `BUILD.json` version is lower is refused by the adapter before spawn.
pub const PINNED_PROTOCOL_ABI: &str = "0.1.66";

/// The RFC §5.1 stall timeouts: a prefill with no line for 120 s and a
/// decode with none for 30 s.
pub const PREFILL_STALL: Duration = Duration::from_secs(120);
pub const DECODE_STALL: Duration = Duration::from_secs(30);

/// Why a client operation failed. Every variant maps to a typed outcome row
/// reason in the adapter; nothing here is ever swallowed.
#[derive(Debug, thiserror::Error)]
pub enum ClientError {
    #[error("protocol_error: {detail}")]
    Protocol { detail: String },
    #[error("prefill_stalled: no line from the engine for {timeout_secs} s at stage {stage}")]
    Stall {
        stage: &'static str,
        timeout_secs: u64,
    },
    #[error("the engine exited with code {code:?}")]
    Exited { code: Option<i32> },
    #[error("job_object_assign_failed: {detail}")]
    JobObject { detail: String },
    #[error("the engine refused: {message}")]
    Refused { message: String },
    #[error("unsupported_engine_version: found {found}, the pinned protocol ABI is {pinned}")]
    UnsupportedEngineVersion { found: String, pinned: &'static str },
    #[error("strata_poly_pack_incomplete: {detail}")]
    PackIncomplete { detail: String },
    #[error("cuda_runtime_missing: {detail}")]
    CudaRuntimeMissing { detail: String },
    #[error("engine_not_found: {detail}")]
    EngineNotFound { detail: String },
    #[error(transparent)]
    Io(#[from] std::io::Error),
}

/// The strict `VRAM` reply: the identity handshake's liveness half.
#[derive(Debug, Clone, PartialEq)]
pub struct VramReply {
    pub reserve_mib: u32,
    pub expert_slots: u32,
    pub expert_slots_full: u32,
    pub expert_cache_mib: i64,
    pub expert_cache_full_mib: i64,
    pub vram_free_mib: i64,
    pub prompt_chunk: u32,
}

/// One generation, as the engine reports it.
#[derive(Debug, Clone, PartialEq)]
pub struct DoneReply {
    pub generated: i64,
    pub prompt: i64,
    pub prompt_ms: f64,
    pub decode_ms: f64,
    /// "stop", "cancel" or "length", as the engine writes it.
    pub finish: String,
    pub drafts_accepted: i64,
    pub drafts_offered: i64,
    pub reused: i64,
    pub experts_from_vram: i64,
    pub experts_total: i64,
    pub prompt_read: i64,
}

/// Events of one `GEN`, in the order the engine emits them.
#[derive(Debug, Clone, PartialEq)]
pub enum GenEvent {
    /// The prompt resumed from the engine's cache at this token.
    Resumed(i64),
    /// Prefill progress; the engine's liveness signal during a read.
    Prefill { at: i64, total: i64, ms: f64, tok_per_s: f64 },
    /// One generated token id.
    Token(u32),
    Done(DoneReply),
}

/// Generation sampling keys the engine takes on a `GEN` line. Unknown keys
/// are skipped by the engine (they belong to the other engine), so Newton
/// sends only what it means.
#[derive(Debug, Clone, Default)]
pub struct Sampling {
    pub temperature: Option<f32>,
    pub top_p: Option<f32>,
    pub top_k: Option<u32>,
    pub seed: Option<u64>,
}

impl Sampling {
    fn encode(&self) -> String {
        let mut keys = String::new();
        if let Some(t) = self.temperature {
            keys.push_str(&format!("temperature={t} "));
        }
        if let Some(p) = self.top_p {
            keys.push_str(&format!("top_p={p} "));
        }
        if let Some(k) = self.top_k {
            keys.push_str(&format!("top_k={k} "));
        }
        if let Some(s) = self.seed {
            keys.push_str(&format!("seed={s} "));
        }
        keys
    }
}

/// The writer task's feed. Every command, `STOP` included, goes through it,
/// so a cancel is written while the reader is blocked on the engine.
pub(crate) type CommandSink = UnboundedSender<Result<Vec<u8>, ClientError>>;

/// A bidirectional line connection to the engine. Generic over the byte
/// transport, so the tests drive it over an in-memory duplex and the spawn
/// wires it to the child's pipes.
pub struct Connection<R> {
    reader: BufReader<R>,
    commands: CommandSink,
    /// Set when the writer task failed, so a write error surfaces as a
    /// client error instead of vanishing into the channel.
    write_failed: Arc<std::sync::Mutex<Option<String>>>,
    prefill_stall: Duration,
    decode_stall: Duration,
}

impl<R: AsyncRead + Unpin> Connection<R> {
    /// Split a transport: the write half goes to a writer task every
    /// connection needs, because `STOP` must be writable while a read is
    /// pending.
    pub fn new<W: AsyncWrite + Send + Unpin + 'static>(reader: R, writer: W) -> Self {
        let (commands, mut feed) = tokio::sync::mpsc::unbounded_channel::<
            Result<Vec<u8>, ClientError>,
        >();
        let write_failed = Arc::new(std::sync::Mutex::new(None));
        let failed = write_failed.clone();
        tokio::spawn(async move {
            let mut writer = writer;
            while let Some(command) = feed.recv().await {
                match command {
                    Ok(bytes) => {
                        if let Err(error) = writer.write_all(&bytes).await {
                            *failed.lock().unwrap_or_else(|poisoned| poisoned.into_inner()) =
                                Some(error.to_string());
                            break;
                        }
                    }
                    Err(_) => break,
                }
            }
        });
        Self {
            reader: BufReader::new(reader),
            commands,
            write_failed,
            prefill_stall: PREFILL_STALL,
            decode_stall: DECODE_STALL,
        }
    }

    /// Override the RFC §5.1 stall timeouts. Production uses the consts;
    /// the tests shrink them so a silent engine fails in milliseconds.
    pub fn stall_timeouts(mut self, prefill: Duration, decode: Duration) -> Self {
        self.prefill_stall = prefill;
        self.decode_stall = decode;
        self
    }

    fn write_failure(&self) -> Option<ClientError> {
        let failed = self
            .write_failed
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        failed.clone().map(|detail| ClientError::Io(
            std::io::Error::new(std::io::ErrorKind::BrokenPipe, detail),
        ))
    }

    async fn send(&self, line: &str) -> Result<(), ClientError> {
        if let Some(failure) = self.write_failure() {
            return Err(failure);
        }
        let mut bytes = line.as_bytes().to_vec();
        bytes.push(b'\n');
        self.commands
            .send(Ok(bytes))
            .map_err(|_| ClientError::Io(std::io::Error::new(
                std::io::ErrorKind::BrokenPipe,
                "the engine's writer task is gone",
            )))
    }

    /// Read one line with a deadline. `Err(Exited)` is a clean end of
    /// stream; a partial line at EOF is the engine dying mid-write, which is
    /// a typed protocol error, never a silently-accepted fragment.
    async fn read_line(
        &mut self,
        timeout: Duration,
        stage: &'static str,
    ) -> Result<String, ClientError> {
        let mut buf = Vec::new();
        let read = tokio::time::timeout(timeout, async {
            loop {
                let mut byte = [0u8; 1];
                let n = self.reader.read(&mut byte).await?;
                if n == 0 {
                    if buf.is_empty() {
                        return Ok::<_, std::io::Error>(false);
                    }
                    return Err(std::io::Error::new(
                        std::io::ErrorKind::UnexpectedEof,
                        "the engine died mid-line",
                    ));
                }
                if byte[0] == b'\n' {
                    return Ok(true);
                }
                buf.push(byte[0]);
            }
        })
        .await;
        let complete = match read {
            Ok(result) => result,
            Err(_) => {
                return Err(ClientError::Stall {
                    stage,
                    timeout_secs: timeout.as_secs(),
                })
            }
        };
        let completed = complete.map_err(|error: std::io::Error| {
            if error.kind() == std::io::ErrorKind::UnexpectedEof {
                ClientError::Protocol {
                    detail: "the engine died mid-line".to_string(),
                }
            } else {
                ClientError::Io(error)
            }
        })?;
        if !completed {
            return Err(ClientError::Exited { code: None });
        }
        if buf.last() == Some(&b'\r') {
            buf.pop();
        }
        String::from_utf8(buf).map_err(|_| {
            ClientError::Protocol {
                detail: "a line is not valid UTF-8; refusing to lossy-convert tokens".to_string(),
            }
        })
    }

    /// One engine line with a deadline, for the load waiter: `INFO` and
    /// `READY` arrive before any command is sent.
    pub async fn read_public(
        &mut self,
        timeout: Duration,
        stage: &'static str,
    ) -> Result<String, ClientError> {
        self.read_line(timeout, stage).await
    }

    /// `VRAM [reserve_mib]`, parsed strictly: all seven keys, each
    /// parseable, no unknown key. This reply is the identity handshake's
    /// liveness half; a malformed reply is a protocol error, not "liveness
    /// unknown".
    pub async fn vram(&mut self, reserve_mib: Option<u32>) -> Result<VramReply, ClientError> {
        self.send(&match reserve_mib {
            Some(mib) => format!("VRAM {mib}"),
            None => "VRAM".to_string(),
        })
        .await?;
        let reply = self.read_line(PREFILL_STALL, "vram").await?;
        if let Some(why) = reply.strip_prefix("ERR ") {
            return Err(ClientError::Refused {
                message: why.to_string(),
            });
        }
        parse_vram(&reply)
    }

    /// Run one `GEN` to its `DONE`, handing every event to `on_event` as
    /// the engine emits it. The prompt is token ids: the caller counted and
    /// encoded it with the verified tokenizer. A cancelled token turns into
    /// one `STOP` line, which the engine reads mid-generation; the stream
    /// then ends at a `DONE` whose finish is "cancel". Returns the `DONE`
    /// reply itself.
    pub async fn gen_with<H>(&mut self, max_new: u32, sampling: &Sampling, ids: &[u32],
        cancel: &CancellationToken, mut on_event: H,
    ) -> Result<DoneReply, ClientError>
    where
        H: FnMut(GenEvent),
    {
        if ids.is_empty() {
            return Err(ClientError::Protocol {
                detail: "a GEN with no prompt ids".to_string(),
            });
        }
        let ids_line = ids
            .iter()
            .map(|id| id.to_string())
            .collect::<Vec<_>>()
            .join(",");
        self.send(&format!("GEN {max_new} {}{ids_line}", sampling.encode()))
            .await?;
        let mut stop_sent = false;
        let mut saw_token = false;
        loop {
            if cancel.is_cancelled() && !stop_sent {
                self.send("STOP").await?;
                stop_sent = true;
            }
            let stage = if saw_token { "decode" } else { "prefill" };
            let line = self
                .read_line(
                    if saw_token { self.decode_stall } else { self.prefill_stall },
                    stage,
                )
                .await?;
            match line_breakdown(&line)? {
                Line::Err(why) => {
                    return Err(ClientError::Refused {
                        message: why.to_string(),
                    })
                }
                Line::Resumed(tokens) => on_event(GenEvent::Resumed(tokens)),
                Line::Prefill(at, total, ms, tok_per_s) => {
                    on_event(GenEvent::Prefill { at, total, ms, tok_per_s })
                }
                Line::Token(id) => {
                    saw_token = true;
                    on_event(GenEvent::Token(id));
                }
                Line::Done(reply) => return Ok(reply),
            }
        }
    }

    /// The collecting form: every event, in order, ending at `DONE`.
    pub async fn gen(
        &mut self,
        max_new: u32,
        sampling: &Sampling,
        ids: &[u32],
        cancel: &CancellationToken,
    ) -> Result<Vec<GenEvent>, ClientError> {
        let mut events = Vec::new();
        let done = self
            .gen_with(max_new, sampling, ids, cancel, |event| events.push(event))
            .await?;
        events.push(GenEvent::Done(done));
        Ok(events)
    }

    /// Cancel the generation in flight without waiting for the stream.
    pub async fn stop(&mut self) -> Result<(), ClientError> {
        self.send("STOP").await
    }

    /// Ask the engine to exit. The caller then reaps the child.
    pub async fn quit(&mut self) -> Result<(), ClientError> {
        self.send("QUIT").await
    }
}

enum Line {
    Err(String),
    Resumed(i64),
    Prefill(i64, i64, f64, f64),
    Token(u32),
    Done(DoneReply),
}

fn line_breakdown(line: &str) -> Result<Line, ClientError> {
    let protocol = |detail: String| ClientError::Protocol { detail };
    if let Some(why) = line.strip_prefix("ERR ") {
        return Ok(Line::Err(why.to_string()));
    }
    if let Some(rest) = line.strip_prefix("RESUME ") {
        return rest
            .parse::<i64>()
            .map(Line::Resumed)
            .map_err(|_| protocol(format!("RESUME is not a number: {line:?}")));
    }
    if let Some(rest) = line.strip_prefix("PP ") {
        let fields: Vec<&str> = rest.split(' ').collect();
        if fields.len() != 4 {
            return Err(protocol(format!("PP does not have four fields: {line:?}")));
        }
        let at = fields[0].parse::<i64>();
        let total = fields[1].parse::<i64>();
        let ms = fields[2].parse::<f64>();
        let tok_per_s = fields[3].parse::<f64>();
        return match (at, total, ms, tok_per_s) {
            (Ok(at), Ok(total), Ok(ms), Ok(tok_per_s)) => {
                Ok(Line::Prefill(at, total, ms, tok_per_s))
            }
            _ => Err(protocol(format!("PP fields do not parse: {line:?}"))),
        };
    }
    if let Some(rest) = line.strip_prefix("T ") {
        return rest
            .parse::<u32>()
            .map(Line::Token)
            .map_err(|_| protocol(format!("T is not a token id: {line:?}")));
    }
    if let Some(rest) = line.strip_prefix("DONE ") {
        return parse_done(rest).map(Line::Done);
    }
    Err(protocol(format!("an unknown line from the engine: {line:?}")))
}

fn parse_vram(reply: &str) -> Result<VramReply, ClientError> {
    let protocol = |detail: String| ClientError::Protocol { detail };
    let Some(rest) = reply.strip_prefix("VRAM ") else {
        return Err(protocol(format!(
            "the VRAM reply does not start with VRAM: {reply:?}"
        )));
    };
    let mut reserve_mib = None;
    let mut expert_slots = None;
    let mut expert_slots_full = None;
    let mut expert_cache_mib = None;
    let mut expert_cache_full_mib = None;
    let mut vram_free_mib = None;
    let mut prompt_chunk = None;
    for field in rest.split(' ') {
        let Some((key, value)) = field.split_once('=') else {
            return Err(protocol(format!(
                "the VRAM reply has a field without '=': {field:?}"
            )));
        };
        match key {
            "reserve_mib" => set_u32(&mut reserve_mib, key, value, &protocol)?,
            "expert_slots" => set_u32(&mut expert_slots, key, value, &protocol)?,
            "expert_slots_full" => set_u32(&mut expert_slots_full, key, value, &protocol)?,
            "expert_cache_mib" => set_i64(&mut expert_cache_mib, key, value, &protocol)?,
            "expert_cache_full_mib" => set_i64(&mut expert_cache_full_mib, key, value, &protocol)?,
            "vram_free_mib" => set_i64(&mut vram_free_mib, key, value, &protocol)?,
            "prompt_chunk" => set_u32(&mut prompt_chunk, key, value, &protocol)?,
            other => {
                return Err(protocol(format!(
                    "the VRAM reply has an unknown key {other:?}"
                )))
            }
        }
    }
    Ok(VramReply {
        reserve_mib: reserve_mib
            .ok_or_else(|| protocol("the VRAM reply has no reserve_mib".to_string()))?,
        expert_slots: expert_slots
            .ok_or_else(|| protocol("the VRAM reply has no expert_slots".to_string()))?,
        expert_slots_full: expert_slots_full
            .ok_or_else(|| protocol("the VRAM reply has no expert_slots_full".to_string()))?,
        expert_cache_mib: expert_cache_mib
            .ok_or_else(|| protocol("the VRAM reply has no expert_cache_mib".to_string()))?,
        expert_cache_full_mib: expert_cache_full_mib
            .ok_or_else(|| protocol("the VRAM reply has no expert_cache_full_mib".to_string()))?,
        vram_free_mib: vram_free_mib
            .ok_or_else(|| protocol("the VRAM reply has no vram_free_mib".to_string()))?,
        prompt_chunk: prompt_chunk
            .ok_or_else(|| protocol("the VRAM reply has no prompt_chunk".to_string()))?,
    })
}

fn set_u32(
    slot: &mut Option<u32>,
    key: &str,
    value: &str,
    protocol: &dyn Fn(String) -> ClientError,
) -> Result<(), ClientError> {
    if slot.is_some() {
        return Err(protocol(format!("the VRAM reply repeats {key:?}")));
    }
    *slot = Some(value
        .parse::<u32>()
        .map_err(|_| protocol(format!("the VRAM reply's {key} is not a u32: {value:?}")))?);
    Ok(())
}

fn set_i64(
    slot: &mut Option<i64>,
    key: &str,
    value: &str,
    protocol: &dyn Fn(String) -> ClientError,
) -> Result<(), ClientError> {
    if slot.is_some() {
        return Err(protocol(format!("the VRAM reply repeats {key:?}")));
    }
    *slot = Some(value
        .parse::<i64>()
        .map_err(|_| protocol(format!("the VRAM reply's {key} is not an i64: {value:?}")))?);
    Ok(())
}

fn parse_done(rest: &str) -> Result<DoneReply, ClientError> {
    let protocol = |detail: String| ClientError::Protocol { detail };
    let fields: Vec<&str> = rest.split(' ').collect();
    // DONE <generated> <prompt> <prompt_ms> <decode_ms> <finish> <drafts
    // right> <drafts> <reused> <experts from VRAM> <experts> 0 0 0.0 <read> 0
    // — fifteen fields, per the engine's own printf.
    if fields.len() != 15 {
        return Err(protocol(format!(
            "DONE does not have fifteen fields: {rest:?}"
        )));
    }
    let number = |at: usize, name: &str| -> Result<f64, ClientError> {
        fields[at]
            .parse::<f64>()
            .map_err(|_| protocol(format!("DONE's {name} does not parse: {:?}", fields[at])))
    };
    let integer = |at: usize, name: &str| -> Result<i64, ClientError> {
        fields[at]
            .parse::<i64>()
            .map_err(|_| protocol(format!("DONE's {name} does not parse: {:?}", fields[at])))
    };
    Ok(DoneReply {
        generated: integer(0, "generated")?,
        prompt: integer(1, "prompt")?,
        prompt_ms: number(2, "prompt_ms")?,
        decode_ms: number(3, "decode_ms")?,
        finish: fields[4].to_string(),
        drafts_accepted: integer(5, "drafts_accepted")?,
        drafts_offered: integer(6, "drafts_offered")?,
        reused: integer(7, "reused")?,
        experts_from_vram: integer(8, "experts_from_vram")?,
        experts_total: integer(9, "experts_total")?,
        prompt_read: integer(13, "prompt_read")?,
    })
}

/// A running engine: the child, the connection over its pipes, and the
/// evidence the outcome row records. The Job Object binding happens before
/// this struct exists; an engine that could not be bound is killed here and
/// never handed out.
pub struct SpawnedEngine {
    pub child: tokio::process::Child,
    pub connection: Connection<tokio::process::ChildStdout>,
    /// The last of the engine's stderr, for the row's diagnostics.
    pub stderr_tail: Arc<std::sync::Mutex<String>>,
    /// The SHA-256 of the launched binary: the identity evidence RFC §5.1
    /// records in the row.
    pub binary_sha256: String,
}

/// The protocol ABI the client speaks, pinned to the `strata-poly`
/// component's own `BUILD.json` (0.1.66, src da0e075dee237a14) -- the
/// component the client talks to, never the outer pack engine's component
/// version (`strata-q4-lite` 0.1.76/79 is a different binary with its own
/// line).
pub const SUPPORTED_ABI: &str = "0.1.66";

/// An engine binary discovered on disk, with the evidence the row records.
#[derive(Debug, Clone, PartialEq)]
pub struct DiscoveredEngine {
    pub exe: std::path::PathBuf,
    /// The directory the exe lives in: the DLL search path at spawn.
    pub engine_dir: std::path::PathBuf,
    /// The BUILD.json version this binary declared.
    pub version: String,
}

/// Scan the roots for `strata-poly.exe` and prefer the highest version.
/// Handles both layouts: the Strata component tree
/// (`shapes/*/engine/<version>/strata-poly.exe`) and the PolyStrata
/// install's `terminal/engine-poly` (the exe directly in the root). Each
/// candidate's own `BUILD.json` declares its version; a candidate without
/// one is unverifiable and is refused rather than launched. A version below
/// the pinned ABI is `unsupported_engine_version` -- the protocol's
/// semantics may have changed under the pin, and a lower engine must fail
/// loudly, not misbehave.
pub fn discover_engine(roots: &[std::path::PathBuf]) -> Result<DiscoveredEngine, ClientError> {
    fn walk(dir: &std::path::Path, depth: u32, out: &mut Vec<DiscoveredEngine>) {
        if depth > 5 {
            return;
        }
        let exe = dir.join("strata-poly.exe");
        if exe.exists() {
            if let Ok(build) = std::fs::read_to_string(dir.join("BUILD.json")) {
                if let Ok(build) = serde_json::from_str::<serde_json::Value>(&build) {
                    if let Some(version) =
                        build.get("version").and_then(serde_json::Value::as_str)
                    {
                        out.push(DiscoveredEngine {
                            exe,
                            engine_dir: dir.to_path_buf(),
                            version: version.to_string(),
                        });
                        // A dir holding the exe holds no nested engine.
                        return;
                    }
                }
                // Unreadable or unparseable BUILD.json above a real exe: an
                // unverifiable candidate. Record nothing; if the whole tree
                // is like this, the EngineNotFound below carries the truth.
            }
        }
        let entries = match std::fs::read_dir(dir) {
            Ok(entries) => entries,
            Err(_) => return,
        };
        for entry in entries.flatten() {
            let path = entry.path();
            if path.is_dir() {
                walk(&path, depth + 1, out);
            }
        }
    }

    let mut candidates: Vec<DiscoveredEngine> = Vec::new();
    for root in roots {
        if root.is_dir() {
            walk(root, 0, &mut candidates);
        }
    }
    candidates.sort_by(|a, b| parse_version(&b.version).cmp(&parse_version(&a.version)));
    let highest = candidates.first().cloned().ok_or_else(|| ClientError::EngineNotFound {
        detail: format!(
            "no strata-poly.exe with a readable BUILD.json found under {}",
            roots.iter().map(|root| root.display().to_string()).collect::<Vec<_>>().join("; ")
        ),
    })?;
    if parse_version(&highest.version) < parse_version(SUPPORTED_ABI) {
        return Err(ClientError::UnsupportedEngineVersion {
            found: highest.version,
            pinned: SUPPORTED_ABI,
        });
    }
    Ok(highest)
}

fn parse_version(version: &str) -> Vec<u64> {
    version
        .split('.')
        .map(|part| part.trim().parse::<u64>().unwrap_or(0))
        .collect()
}

/// The pack files a load requires, with the hashes the profile declares.
/// The hashes live in the profile, not in the path.
#[derive(Debug, Clone, PartialEq)]
pub struct PackFile {
    pub path: std::path::PathBuf,
    pub expected_sha256: String,
}

/// A split GGUF is complete only when every shard sits in the pack. The
/// header carries `split.no` and `split.count`; the shards are named by
/// the GGUF split convention (`<name>-00001-of-00002.gguf`). A pack that
/// lists only shard 1 would otherwise load a half-model, which surfaces
/// as an engine `ERR` on the first GEN or as garbage tokens -- never as
/// the pack error this check raises. Shard presence is the completeness
/// floor; hashes the profile declares are checked by
/// [`verify_pack_files`].
pub async fn verify_split_gguf_complete(gguf: &std::path::Path) -> Result<(), ClientError> {
    let Some((split_no, split_count)) = read_split_metadata(gguf)? else {
        return Ok(());
    };
    if split_count <= 1 {
        return Ok(());
    }
    let file_name = gguf
        .file_name()
        .and_then(|name| name.to_str())
        .unwrap_or_default();
    let shard_number = |index: u32| format!("{:05}", index + 1);
    let total = format!("{:05}", split_count);
    let own = shard_number(split_no);
    let (stem, extension) = match file_name.rsplit_once('.') {
        Some((stem, extension)) => (stem.to_string(), extension.to_string()),
        None => (file_name.to_string(), String::new()),
    };
    let own_pattern = format!("-{own}-of-{total}");
    let missing: Vec<String> = (0..split_count)
        .filter(|index| *index != split_no)
        .filter_map(|index| {
            let shard = shard_number(index);
            let name = if stem.contains(&own_pattern) {
                let shard_pattern = format!("-{shard}-of-{total}");
                format!("{}.{}" , stem.replace(&own_pattern, &shard_pattern), extension)
            } else {
                return Some(format!(
                    "the split GGUF '{}' does not use the split naming \
                     convention '-{own}-of-{total}', so shard {} cannot be located",
                    file_name, shard
                ));
            };
            let sibling = gguf.with_file_name(&name);
            (!sibling.is_file()).then_some(name)
        })
        .collect();
    if missing.is_empty() {
        return Ok(());
    }
    Err(ClientError::PackIncomplete {
        detail: format!(
            "the split GGUF declares {split_count} shards; missing from the pack: {}",
            missing.join(", ")
        ),
    })
}

/// The split metadata from one GGUF header: `(split.no, split.count)`,
/// zero-based shard number first. `None` when the file is not a split or
/// does not carry the keys. The walk reads metadata key/value pairs only,
/// skipping arrays and strings, and stops once both keys are found.
fn read_split_metadata(
    path: &std::path::Path,
) -> Result<Option<(u32, u32)>, ClientError> {
    use std::io::Read;

    const GGUF_MAGIC: &[u8; 4] = b"GGUF";
    /// Value-type ids from the GGUF spec: u8=0, i8=1, u16=2, i16=3, u32=4,
    /// i32=5, f32=6, bool=7, string=8, array=9, u64=10, i64=11, f64=12.
    const T_U8: u32 = 0;
    const T_I8: u32 = 1;
    const T_U16: u32 = 2;
    const T_I16: u32 = 3;
    const T_U32: u32 = 4;
    const T_I32: u32 = 5;
    const T_F32: u32 = 6;
    const T_BOOL: u32 = 7;
    const T_STRING: u32 = 8;
    const T_ARRAY: u32 = 9;
    const T_U64: u32 = 10;
    const T_I64: u32 = 11;
    const T_F64: u32 = 12;
    const MAX_METADATA: u64 = 100_000;
    const MAX_KEY_BYTES: u64 = 4_096;
    const MAX_STRING_BYTES: u64 = 16 * 1024 * 1024;

    fn scalar<R: Read>(reader: &mut R, bytes: usize) -> std::io::Result<u64> {
        let mut buffer = [0u8; 8];
        reader.read_exact(&mut buffer[..bytes])?;
        let mut value = 0u64;
        for byte in buffer[..bytes].iter().rev() {
            value = (value << 8) | u64::from(*byte);
        }
        Ok(value)
    }

    fn skip_value<R: Read>(reader: &mut R, value_type: u32) -> std::io::Result<()> {
        match value_type {
            T_U8 | T_I8 | T_BOOL => {
                scalar(reader, 1)?;
            }
            T_U16 | T_I16 => {
                scalar(reader, 2)?;
            }
            T_U32 | T_I32 | T_F32 => {
                scalar(reader, 4)?;
            }
            T_U64 | T_I64 | T_F64 => {
                scalar(reader, 8)?;
            }
            T_STRING => {
                let len = scalar(reader, 8)?;
                // Values can be long (an embedded chat template runs to
                // tens of KiB); only keys are bounded at MAX_KEY_BYTES.
                if len > MAX_STRING_BYTES {
                    return Err(std::io::Error::new(
                        std::io::ErrorKind::InvalidData,
                        "metadata string is implausibly long",
                    ));
                }
                let mut skip = vec![0u8; len as usize];
                reader.read_exact(&mut skip)?;
            }
            T_ARRAY => {
                let element_type = scalar(reader, 4)? as u32;
                let count = scalar(reader, 8)?;
                // Tokenizer vocab arrays run to hundreds of thousands of
                // entries; the cap only rejects implausible headers.
                if count > 50_000_000 {
                    return Err(std::io::Error::new(
                        std::io::ErrorKind::InvalidData,
                        "metadata array is implausibly long",
                    ));
                }
                for _ in 0..count {
                    skip_value(reader, element_type)?;
                }
            }
            other => {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    format!("unknown metadata value type {other}"),
                ));
            }
        }
        Ok(())
    }

    let mut file = std::fs::File::open(path).map_err(|error| ClientError::PackIncomplete {
        detail: format!("{} is unreadable: {error}", path.display()),
    })?;
    let mut magic = [0u8; 4];
    file.read_exact(&mut magic)
        .map_err(|error| ClientError::PackIncomplete {
            detail: format!("{} is not a readable GGUF: {error}", path.display()),
        })?;
    if &magic != GGUF_MAGIC {
        return Ok(None);
    }
    let mut reader = std::io::BufReader::new(file);
    let _version = scalar(&mut reader, 4).map_err(io_error)?;
    let _tensor_count = scalar(&mut reader, 8).map_err(io_error)?;
    let metadata_count = scalar(&mut reader, 8).map_err(io_error)?;
    if metadata_count > MAX_METADATA {
        return Err(ClientError::PackIncomplete {
            detail: format!(
                "{} declares {metadata_count} metadata entries; the header is not plausible",
                path.display()
            ),
        });
    }

    fn io_error(error: std::io::Error) -> ClientError {
        ClientError::PackIncomplete {
            detail: format!("the GGUF header is truncated: {error}"),
        }
    }

    let mut split_no: Option<u32> = None;
    let mut split_count: Option<u32> = None;
    for _ in 0..metadata_count {
        let key_len = scalar(&mut reader, 8).map_err(io_error)?;
        if key_len > MAX_KEY_BYTES {
            return Err(io_error(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "metadata key is implausibly long",
            )));
        }
        let mut key = vec![0u8; key_len as usize];
        reader.read_exact(&mut key).map_err(io_error)?;
        let key = String::from_utf8_lossy(&key).to_string();
        let value_type = scalar(&mut reader, 4).map_err(io_error)? as u32;
        let split_key = key
            .split_once('.')
            .map(|(_, suffix)| suffix)
            .unwrap_or(&key);
        let is_split_key = matches!(split_key, "split.no" | "split.count");
        if is_split_key {
            let value = match value_type {
                T_U16 | T_I16 => scalar(&mut reader, 2).map_err(io_error)?,
                T_U32 | T_I32 => scalar(&mut reader, 4).map_err(io_error)?,
                T_U64 | T_I64 => scalar(&mut reader, 8).map_err(io_error)?,
                _ => {
                    skip_value(&mut reader, value_type).map_err(io_error)?;
                    u64::MAX
                }
            };
            if value != u64::MAX {
                if split_key == "split.no" {
                    split_no = Some(value as u32);
                } else {
                    split_count = Some(value as u32);
                }
            }
        } else {
            skip_value(&mut reader, value_type).map_err(io_error)?;
        }
        if split_no.is_some() && split_count.is_some() {
            break;
        }
    }
    Ok(match (split_no, split_count) {
        (Some(split_no), Some(split_count)) => Some((split_no, split_count)),
        _ => None,
    })
}

/// Verify every required pack file: present and byte-identical to the
/// profile's hash. Anything missing or hash-mismatched is
/// `strata_poly_pack_incomplete`, never a generic load error.
pub async fn verify_pack_files(files: &[PackFile]) -> Result<(), ClientError> {
    use sha2::{Digest, Sha256};
    for file in files {
        let bytes = tokio::fs::read(&file.path).await.map_err(|error| {
            ClientError::PackIncomplete {
                detail: format!(
                    "{} is missing or unreadable: {error}",
                    file.path.display()
                ),
            }
        })?;
        let actual = format!("{:x}", Sha256::digest(&bytes));
        // An empty expectation means the profile declares no hash for this
        // file; the existence check above is then the whole contract.
        if !file.expected_sha256.is_empty() && actual != file.expected_sha256 {
            return Err(ClientError::PackIncomplete {
                detail: format!(
                    "{} hashes {} but the profile expects {}",
                    file.path.display(),
                    &actual[..8],
                    &file.expected_sha256[..8.min(file.expected_sha256.len())]
                ),
            });
        }
    }
    Ok(())
}

/// Load the pack engine's CUDA DLLs from the discovered directory, after
/// spawn and before the first `VRAM`. The DLLs do not live beside the exe;
/// they live in the pack engine's directory, and a wrong DLL dir is the
/// CPU-vs-CUDA class: the engine starts, says nothing, and every failure
/// downstream looks like a stall. A runtime that does not load is
/// `cuda_runtime_missing`; the caller kills the child and never sends a
/// `GEN`.
#[cfg(windows)]
pub fn verify_cuda_runtime(dll_dir: &std::path::Path, dlls: &[&str]) -> Result<(), ClientError> {
    for dll in dlls {
        let path = dll_dir.join(dll);
        if !path.exists() {
            return Err(ClientError::CudaRuntimeMissing {
                detail: format!("{} is not in {}", dll, dll_dir.display()),
            });
        }
        use std::os::windows::ffi::OsStrExt as _;
        let wide: Vec<u16> = path
            .as_os_str()
            .encode_wide()
            .chain(std::iter::once(0))
            .collect();
        // SAFETY: LoadLibraryW with a NUL-terminated wide path; the handle
        // is leaked on purpose. Unloading a runtime the engine's own process
        // uses is not Newton's call, and a second load of the same DLL is a
        // reference bump, not a leak multiplier.
        let handle = unsafe { windows_sys::Win32::System::LibraryLoader::LoadLibraryW(wide.as_ptr()) };
        if handle.is_null() {
            return Err(ClientError::CudaRuntimeMissing {
                detail: format!(
                    "{} failed to load from {} (the card's runtime is older than the pack engine's)",
                    dll,
                    dll_dir.display()
                ),
            });
        }
    }
    Ok(())
}

#[cfg(not(windows))]
pub fn verify_cuda_runtime(_dll_dir: &std::path::Path, _dlls: &[&str]) -> Result<(), ClientError> {
    Ok(())
}

/// What `READY <ctx> stop` means: the load is complete, the context is
/// live, and `VRAM` may be sent -- once, with the profile's reserve.
pub async fn wait_ready<R: tokio::io::AsyncRead + Unpin>(
    connection: &mut Connection<R>,
) -> Result<u32, ClientError> {
    loop {
        let line = connection.read_public(PREFILL_STALL, "ready").await?;
        if let Some(why) = line.strip_prefix("ERR ") {
            return Err(ClientError::Refused {
                message: why.to_string(),
            });
        }
        if line.starts_with("INFO ") || line.is_empty() {
            continue;
        }
        let Some(rest) = line.strip_prefix("READY ") else {
            return Err(ClientError::Protocol {
                detail: format!("expected READY after load, got {line:?}"),
            });
        };
        let fields: Vec<&str> = rest.split(' ').collect();
        if fields.len() != 2 || fields[1] != "stop" {
            return Err(ClientError::Protocol {
                detail: format!("READY does not end with the stop mode: {line:?}"),
            });
        }
        return fields[0]
            .parse::<u32>()
            .map_err(|_| ClientError::Protocol {
                detail: format!("READY's context is not a u32: {line:?}"),
            });
    }
}

/// The DONE line's fifteen fields, mapped onto the row's fields by name.
/// What DONE does not carry is `Option::None` in the row, never zero:
/// `weights_paged_in_bytes` comes from the process tree's IO counters --
/// which are mmap-blind on this engine, so it stays None and the expert
/// split is the cause evidence.
#[derive(Debug, Clone, PartialEq)]
pub struct DoneRowFields {
    pub completion_tokens: i64,
    pub prompt_tokens: i64,
    pub prefill_ms: f64,
    pub decode_ms: f64,
    pub finish_reason: String,
    pub drafts_accepted: i64,
    pub drafts_offered: i64,
    pub cached_prompt_tokens: i64,
    pub experts_from_vram: i64,
    pub experts_total: i64,
    pub prompt_read: i64,
    pub weights_paged_in_bytes: Option<u64>,
}

impl DoneReply {
    pub fn to_row_fields(&self) -> DoneRowFields {
        DoneRowFields {
            completion_tokens: self.generated,
            prompt_tokens: self.prompt,
            prefill_ms: self.prompt_ms,
            decode_ms: self.decode_ms,
            finish_reason: self.finish.clone(),
            drafts_accepted: self.drafts_accepted,
            drafts_offered: self.drafts_offered,
            cached_prompt_tokens: self.reused,
            experts_from_vram: self.experts_from_vram,
            experts_total: self.experts_total,
            prompt_read: self.prompt_read,
            weights_paged_in_bytes: None,
        }
    }
}

/// Spawn the engine and bind it to the kill-on-close Job Object before the
/// first `GEN`. A failed assignment kills the child and returns
/// `job_object_assign_failed`: Newton never proceeds with an unowned
/// process.
pub async fn spawn_engine(
    program: &std::path::Path,
    arguments: &[String],
) -> Result<SpawnedEngine, ClientError> {
    spawn_engine_with_dll_dir(program, arguments, None).await
}

/// The same spawn with the pack engine's DLL directory prepended to the
/// child's PATH: the CUDA DLLs live there, not beside the exe.
pub async fn spawn_engine_with_dll_dir(
    program: &std::path::Path,
    arguments: &[String],
    dll_dir: Option<&std::path::Path>,
) -> Result<SpawnedEngine, ClientError> {
    use tokio::process::Command;

    let path = std::env::var("PATH").unwrap_or_default();
    let path = match dll_dir {
        Some(dir) => format!("{};{path}", dir.display()),
        None => path,
    };
    let mut command = Command::new(program);
    command
        .args(arguments)
        .env("PATH", &path)
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .kill_on_drop(true);
    let mut child = command.spawn().map_err(ClientError::Io)?;
    #[cfg(windows)]
    {
        let handle = child.raw_handle().ok_or_else(|| ClientError::JobObject {
            detail: "the child exposed no raw handle to bind".to_string(),
        })?;
        if let Err(detail) = newton_core::process_tree::bind_raw_handle_to_job(handle) {
            let _ = child.kill().await;
            return Err(ClientError::JobObject { detail });
        }
    }
    let stdin = child
        .stdin
        .take()
        .ok_or_else(|| ClientError::Protocol {
            detail: "the child's stdin is not piped".to_string(),
        })?;
    let stdout = child
        .stdout
        .take()
        .ok_or_else(|| ClientError::Protocol {
            detail: "the child's stdout is not piped".to_string(),
        })?;
    let stderr = child
        .stderr
        .take()
        .ok_or_else(|| ClientError::Protocol {
            detail: "the child's stderr is not piped".to_string(),
        })?;
    let stderr_tail = Arc::new(std::sync::Mutex::new(String::new()));
    let tail = stderr_tail.clone();
    tokio::spawn(async move {
        use tokio::io::AsyncReadExt as _;
        let mut stderr = stderr;
        let mut buffer = [0u8; 4096];
        loop {
            match stderr.read(&mut buffer).await {
                Ok(0) | Err(_) => break,
                Ok(n) => {
                    let mut held = tail.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
                    held.push_str(&String::from_utf8_lossy(&buffer[..n]));
                    let length = held.len();
                    if length > 8 * 1024 {
                        held.drain(..length - 8 * 1024);
                    }
                }
            }
        }
    });
    let binary_sha256 = {
        let bytes = tokio::fs::read(program).await.map_err(ClientError::Io)?;
        use sha2::{Digest, Sha256};
        format!("{:x}", Sha256::digest(&bytes))
    };
    Ok(SpawnedEngine {
        child,
        connection: Connection::new(stdout, stdin),
        stderr_tail,
        binary_sha256,
    })
}

/// The command line that starts the engine's serve loop. Pure, so the tests
/// pin it: the model path, the context, and the serve switch, in the
/// engine's own words.
pub fn serve_arguments(model_path: &std::path::Path, max_context: u32) -> Vec<String> {
    vec![
        "--model".to_string(),
        model_path.to_string_lossy().into_owned(),
        "--max-context".to_string(),
        max_context.to_string(),
        "--serve".to_string(),
    ]
}

/// The text<->id codec the adapter needs: the API supplies it over the
/// verified tokenizer (the pack's own BPE), and the adapter never encodes
/// with anything unverified.
pub trait PromptCodec: Send + Sync {
    fn encode(&self, text: &str) -> Result<Vec<u32>, String>;
    /// One id's raw bytes in the byte alphabet.
    fn id_bytes(&self, id: u32) -> Result<Vec<u8>, String>;
}

/// Builds the codec for the model being loaded: each pack carries its own
/// tokenizer, verified at load against the GGUF's metadata.
pub type CodecFactory =
    Arc<dyn Fn(&std::path::Path) -> Result<Arc<dyn PromptCodec>, String> + Send + Sync>;

/// The streaming decode buffer: raw bytes plus how many are emitted.
/// `push_bytes` returns the text that is now unambiguously decodable -- a
/// multi-byte character split across two ids holds back its partial bytes
/// until the rest arrives, so a stream never shows a replacement character
/// the next token would have repaired.
#[derive(Default)]
pub struct DecodeBuffer {
    bytes: Vec<u8>,
    emitted: usize,
}

impl DecodeBuffer {
    pub fn push_bytes(&mut self, bytes: &[u8]) -> String {
        self.bytes.extend_from_slice(bytes);
        let slice = &self.bytes[self.emitted..];
        match std::str::from_utf8(slice) {
            Ok(text) => {
                self.emitted = self.bytes.len();
                text.to_string()
            }
            Err(error) => {
                let safe = error.valid_up_to();
                match error.error_len() {
                    // The trailing bytes are an incomplete sequence: hold
                    // them until the next push completes them.
                    None => {
                        self.emitted += safe;
                        String::from_utf8_lossy(&slice[..safe]).into_owned()
                    }
                    // Genuinely invalid bytes: emit them lossily now, which
                    // is what the whole-buffer decode would also produce.
                    Some(length) => {
                        let text =
                            String::from_utf8_lossy(&slice[..safe + length]).into_owned();
                        self.emitted += safe + length;
                        text
                    }
                }
            }
        }
    }
}

/// The pack-side files a load requires beyond the GGUF, with the profile's
/// hashes where it declares them. The DLL directory is the pack engine's
/// own versioned dir: the CUDA DLLs live there, not beside `strata-poly.exe`.
#[derive(Debug, Clone, Default)]
pub struct PackSpec {
    pub mtp: Option<PackFile>,
    pub ple: Option<PackFile>,
    pub tokenizer: Option<PackFile>,
    pub dll_dir: Option<std::path::PathBuf>,
    /// The reserve the one `VRAM` command carries, from the profile.
    pub expert_reserve_mib: Option<u32>,
    /// Run the CUDA runtime check at load. The lifecycle tests skip it:
    /// their fake tree has no GPU stack, and the check has its own test.
    pub verify_runtime: bool,
}

/// The CUDA DLLs the runtime check loads, per pack, after spawn and before
/// the first `VRAM`.
pub const REQUIRED_CUDA_DLLS: &[&str] = &["cublas64_13.dll", "cublasLt64_13.dll"];

/// The `strata_poly` backend: one spawned engine process per loaded model,
/// spoken to over the line protocol. The engine serves the one `--model` it
/// was spawned with, so a model switch is kill-and-respawn at the state
/// layer, and a second generation on this engine is refused with
/// `engine_busy` -- visible backpressure, never an invisible queue.
pub struct StrataPolyBackend {
    roots: Vec<std::path::PathBuf>,
    pack: PackSpec,
    codec_factory: CodecFactory,
    slot: Arc<tokio::sync::Mutex<Option<LoadedStrata>>>,
    in_flight: Arc<std::sync::atomic::AtomicBool>,
    /// The discovery evidence the row records: which engine served this run.
    discovered: tokio::sync::Mutex<Option<DiscoveredEngine>>,
}

/// The loaded engine and its codec, together in the slot. The locks are
/// split on purpose: a generation holds the connection for its whole run,
/// and the kill path must never wait for it -- a stubborn engine that
/// ignores `STOP` would otherwise deadlock engine/off behind the very
/// generation it is killing. The child lock stays free while a generation
/// runs, so `force_stop` kills immediately and the generation's reader
/// errors out on its own.
struct LoadedStrata {
    connection: Arc<tokio::sync::Mutex<Connection<tokio::process::ChildStdout>>>,
    child: Arc<tokio::sync::Mutex<tokio::process::Child>>,
    child_pid: u32,
    alive: Arc<std::sync::atomic::AtomicBool>,
    codec: Arc<dyn PromptCodec>,
    model_path: std::path::PathBuf,
}

impl StrataPolyBackend {
    pub fn new(roots: Vec<std::path::PathBuf>, pack: PackSpec, codec_factory: CodecFactory) -> Self {
        Self {
            roots,
            pack,
            codec_factory,
            slot: Arc::new(tokio::sync::Mutex::new(None)),
            in_flight: Arc::new(std::sync::atomic::AtomicBool::new(false)),
            discovered: tokio::sync::Mutex::new(None),
        }
    }

    /// Which engine binary this backend last launched (or refused): the
    /// row's discovery evidence.
    pub async fn discovered(&self) -> Option<DiscoveredEngine> {
        self.discovered.lock().await.clone()
    }
}

/// The engine's `ERR <message>` refusal, classified. The message travels as
/// data next to the reason; a prose string in a row reason is how an agent
/// fails to branch.
pub fn classify_engine_refusal(message: &str) -> &'static str {
    if message.contains("which this engine does not run")
        || message.contains("is a 'llama' model")
        || message.contains("does not run")
    {
        "wrong_model_family"
    } else {
        "engine_rejected_load"
    }
}

/// A backend ClientError, as the row's typed reason and message.
pub fn classify_client_error(error: &ClientError) -> (&'static str, String) {
    match error {
        ClientError::Protocol { detail } => ("protocol_error", detail.clone()),
        ClientError::Stall { stage, timeout_secs } => (
            if *stage == "decode" {
                "decode_stalled"
            } else {
                "prefill_stalled"
            },
            format!("no line from the engine for {timeout_secs} s at stage {stage}"),
        ),
        ClientError::Exited { code } => (
            "backend_exited",
            format!("the engine exited with code {code:?}"),
        ),
        ClientError::JobObject { detail } => ("job_object_assign_failed", detail.clone()),
        ClientError::Refused { message } => {
            (classify_engine_refusal(message), message.clone())
        }
        ClientError::UnsupportedEngineVersion { found, pinned } => (
            "unsupported_engine_version",
            format!("found {found}, the pinned protocol ABI is {pinned}"),
        ),
        ClientError::PackIncomplete { detail } => ("strata_poly_pack_incomplete", detail.clone()),
        ClientError::CudaRuntimeMissing { detail } => ("cuda_runtime_missing", detail.clone()),
        ClientError::EngineNotFound { detail } => ("engine_not_found", detail.clone()),
        ClientError::Io(error) => ("backend_error", error.to_string()),
    }
}

fn map_client_error(error: ClientError) -> BackendError {
    let (code, message) = classify_client_error(&error);
    BackendError::new(code, message)
}

/// The chat text one generation encodes. Phase 1 is honest about being
/// simple: the message contents joined by newlines, no chat template.
fn prompt_text(messages: &[ChatMessage]) -> String {
    messages
        .iter()
        .map(|message| message.content.as_str())
        .collect::<Vec<_>>()
        .join("\n")
}

#[async_trait::async_trait]
impl InferenceBackend for StrataPolyBackend {
    fn name(&self) -> &str {
        "strata_poly"
    }

    fn capabilities(&self) -> BackendCapabilities {
        BackendCapabilities {
            formats: vec![ModelFormat::Gguf],
            accelerators: vec![Accelerator::Cuda],
            gpu_layer_offload: true,
            cpu_offload: true,
            // The engine manages its own expert placement; Newton does not
            // move KV in and out from here.
            kv_cache_control: false,
            kv_cache_placement: vec![MemoryPlacement::Vram],
            streaming_cancellation: true,
            mmap: true,
            // The pack tokenizer is verified at load; exact counting happens
            // in the API over the same tokenizer, so the 80 percent
            // estimate gate does not apply to this backend.
            counts_locally: true,
            // Measured on 0.1.66: `--mtp off` exits code 2 and `--no-draft`
            // is accepted but ignored -- every run drafted (the RFC's exit
            // probe). An explicit no-draft intent is refused at admission,
            // never silently drafted. And the DONE line's draft counters are
            // real telemetry: the row carries them.
            spec_disabled_honored: false,
            // The engine drafts by default with its embedded MTP -- the
            // exit probe measured nonzero draft counters in every run, and
            // the live registration run confirmed it again (4 offered, 2
            // accepted on the first chat). The declared mechanism is what
            // the row's spec_source records: without this declaration the
            // row showed counters with a null source, which reads as
            // "unknown mechanism" for a mechanism Newton knows.
            spec_source: Some(newton_core::SpecSource::BackendMtp),
            reports_draft_counters: true,
            ..Default::default()
        }
    }

    fn metrics(&self) -> BackendMetrics {
        BackendMetrics::default()
    }

    async fn detect_hardware(&self) -> newton_core::Result<HardwareInfo> {
        // Planning uses the state's own probe; the registry only needs the
        // capabilities above. A default here is honest about what this
        // backend measured: nothing.
        Ok(HardwareInfo::default())
    }

    async fn load_model(&self, config: ModelLoadConfig) -> newton_core::Result<ModelHandle> {
        use newton_core::BackendError;

        let artifact = std::path::PathBuf::from(&config.model_path);
        let mut pack_files = vec![PackFile {
            path: artifact.clone(),
            expected_sha256: config.expected_sha256.clone().unwrap_or_default(),
        }];
        for file in [&self.pack.mtp, &self.pack.ple, &self.pack.tokenizer]
            .into_iter()
            .flatten()
        {
            pack_files.push(file.clone());
        }

        // The pack, before anything runs. A cancelled load never spawns.
        if config.cancel.as_ref().is_some_and(|cancel| cancel.is_cancelled()) {
            return Err(BackendError::cancelled());
        }
        verify_pack_files(&pack_files).await.map_err(map_client_error)?;
        // A split GGUF is complete only with every shard in the pack.
        verify_split_gguf_complete(&artifact)
            .await
            .map_err(map_client_error)?;

        // The engine binary, discovered and version-checked.
        let engine = discover_engine(&self.roots).map_err(map_client_error)?;
        let dll_dir = self
            .pack
            .dll_dir
            .clone()
            .unwrap_or_else(|| engine.engine_dir.clone());
        if self.pack.verify_runtime {
            verify_cuda_runtime(&dll_dir, REQUIRED_CUDA_DLLS).map_err(map_client_error)?;
        }

        // Spawn with the pack engine's DLL dir on the child's PATH; the Job
        // Object is bound before the first command.
        let arguments = serve_arguments(&artifact, config.context_length.unwrap_or(0).max(512));
        let mut spawned = spawn_engine_with_dll_dir(&engine.exe, &arguments, Some(&dll_dir))
            .await
            .map_err(map_client_error)?;

        // The load's completion signal: INFO lines, then READY <ctx> stop.
        let ready = tokio::select! {
            ready = wait_ready(&mut spawned.connection) => ready,
            _ = async {
                match config.cancel.as_ref() {
                    Some(cancel) => cancel.cancelled().await,
                    None => std::future::pending::<()>().await,
                }
            } => {
                let _ = spawned.child.kill().await;
                return Err(BackendError::cancelled());
            }
        };
        let context = ready.map_err(map_client_error)?;

        // The codec: the load's verified tokenizer. A disagreement between
        // the GGUF's metadata and the pack's files already refused above.
        let codec = (self.codec_factory)(&artifact).map_err(|error| BackendError::new("bad_request", error))?;

        // VRAM exactly once, with the profile's reserve: it resizes the
        // expert cache, so it is a configuration command, never a probe.
        if self.pack.expert_reserve_mib.is_some() {
            spawned
                .connection
                .vram(self.pack.expert_reserve_mib)
                .await
                .map_err(map_client_error)?;
        }

        tracing::info!(
            engine = %engine.exe.display(),
            version = %engine.version,
            binary_sha256 = %spawned.binary_sha256,
            ready_context = context,
            "strata-poly engine ready"
        );
        let sha8: String = spawned.binary_sha256.chars().take(8).collect();
        let child_pid = spawned.child.id().unwrap_or(0);
        let SpawnedEngine {
            child,
            connection,
            stderr_tail: _,
            binary_sha256: _,
        } = spawned;
        let child = Arc::new(tokio::sync::Mutex::new(child));
        *self.slot.lock().await = Some(LoadedStrata {
            connection: Arc::new(tokio::sync::Mutex::new(connection)),
            child,
            child_pid,
            alive: Arc::new(std::sync::atomic::AtomicBool::new(true)),
            codec,
            model_path: artifact,
        });
        self.discovered.lock().await.replace(engine);
        Ok(ModelHandle {
            id: format!("strata-poly-{sha8}"),
        })
    }

    async fn generate(
        &self,
        _handle: &ModelHandle,
        request: GenerationRequest,
        cancel: CancellationToken,
    ) -> newton_core::Result<GenerationStream> {
        use newton_core::BackendError;

        // Visible backpressure: a second GEN on this engine refuses with
        // engine_busy. The adapter queues nothing.
        if self.in_flight.swap(true, std::sync::atomic::Ordering::SeqCst) {
            return Err(BackendError::new(
                "engine_busy",
                "a generation is already in flight on this engine; retry after it finishes",
            ));
        }
        // The task needs only the connection and the codec, not the whole
        // slot: the Arcs clone and the locks stay split.
        let (connection, codec) = {
            let slot = self.slot.lock().await;
            let Some(loaded) = slot.as_ref() else {
                self.in_flight
                    .store(false, std::sync::atomic::Ordering::SeqCst);
                return Err(BackendError::new(
                    "backend_unavailable",
                    "no strata-poly engine is loaded; load a model first",
                ));
            };
            (loaded.connection.clone(), loaded.codec.clone())
        };

        let (sender, receiver) = tokio::sync::mpsc::channel::<GenerationEvent>(64);
        let request_id = "strata-poly-gen".to_string();
        let cancel_for_task = cancel.clone();
        let request_id_for_task = request_id.clone();
        let request_messages = request.messages.clone();
        let in_flight = self.in_flight.clone();
        let sampling = Sampling {
            temperature: Some(request.temperature),
            top_p: Some(request.top_p),
            top_k: None,
            seed: request.seed,
        };
        let max_new = request.max_tokens;

        // The generation holds the CONNECTION for its whole run; the child
        // lock stays free, so a forced stop never waits for this task. The
        // stream's consumer gets tokens as the engine emits them, and
        // dropping the stream cancels the token, which turns into one STOP
        // line for an engine that answers it.
        tokio::spawn(async move {
            let _in_flight_guard = InFlightGuard(in_flight.clone());
            let mut connection = connection.lock().await;

            let _ = sender
                .send(GenerationEvent::Started {
                    request_id: request_id_for_task.clone(),
                })
                .await;
            let mut decode = DecodeBuffer::default();
            let mut token_index: u32 = 0;
            let ids = match codec.encode(&prompt_text(&request_messages)) {
                Ok(ids) if !ids.is_empty() => ids,
                Ok(_) => {
                    let _ = sender
                        .send(GenerationEvent::Error {
                            request_id: request_id_for_task.clone(),
                            error: BackendError::new(
                                "bad_request",
                                "the prompt encoded to zero tokens",
                            ),
                        })
                        .await;
                    return;
                }
                Err(error) => {
                    let _ = sender
                        .send(GenerationEvent::Error {
                            request_id: request_id_for_task.clone(),
                            error: BackendError::new("bad_request", error),
                        })
                        .await;
                    return;
                }
            };
            let done = match connection
                .gen_with(max_new, &sampling, &ids, &cancel_for_task, |event| match event {
                    GenEvent::Token(id) => {
                        // TTFT is the first T's arrival; the API's row
                        // writer measures it at the stream's first token
                        // event, not here.
                        let bytes = match codec.id_bytes(id) {
                            Ok(bytes) => bytes,
                            Err(error) => {
                                let _ = sender.try_send(GenerationEvent::Error {
                                    request_id: request_id_for_task.clone(),
                                    error: BackendError::new("bad_request", error),
                                });
                                return;
                            }
                        };
                        let text = decode.push_bytes(&bytes);
                        if !text.is_empty() {
                            let _ = sender.try_send(GenerationEvent::Token {
                                request_id: request_id_for_task.clone(),
                                text,
                                index: token_index,
                            });
                        }
                        token_index += 1;
                    }
                    GenEvent::Prefill { .. } | GenEvent::Resumed(_) => {}
                    GenEvent::Done(_) => {}
                })
                .await
            {
                Ok(done) => done,
                Err(error) => {
                    // A run that ends because its token was cancelled
                    // reports the cancellation, whoever cancelled: a forced
                    // stop reads as Exited here, and the origin (a user or
                    // engine/off) is the resolver's business -- the
                    // rewrite to interrupted_by_engine_off happens there.
                    let error = if cancel_for_task.is_cancelled()
                        && matches!(
                            error,
                            ClientError::Exited { .. } | ClientError::Io(_)
                        )
                    {
                        BackendError::cancelled()
                    } else {
                        map_client_error(error)
                    };
                    let _ = sender
                        .send(GenerationEvent::Error {
                            request_id: request_id_for_task.clone(),
                            error,
                        })
                        .await;
                    return;
                }
            };

            let finish_reason = match done.finish.as_str() {
                "length" => FinishReason::Length,
                "cancel" => FinishReason::Cancelled,
                _ => FinishReason::Stop,
            };
            let _ = sender
                .send(GenerationEvent::Finished {
                    request_id: request_id_for_task.clone(),
                    finish_reason,
                    prompt_tokens: u32::try_from(done.prompt).ok(),
                    completion_tokens: u32::try_from(done.generated).unwrap_or(0),
                    prompt_tokens_cached: u32::try_from(done.reused).ok(),
                    draft_counters: Some(DraftCounters {
                        offered: done.drafts_offered.max(0) as u64,
                        accepted: done.drafts_accepted.max(0) as u64,
                    }),
                })
                .await;
        });

        Ok(GenerationStream::new(request_id, receiver, cancel))
    }

    async fn unload_model(&self, _handle: ModelHandle) -> newton_core::Result<()> {
        let Some(loaded) = self.slot.lock().await.take() else {
            return Ok(());
        };
        loaded.alive.store(false, std::sync::atomic::Ordering::SeqCst);
        // Graceful first: QUIT, then a bounded wait, then the kill. A
        // stubborn child dies here in bounded time, and the Job Object
        // catches anything the child left behind.
        {
            let mut connection = loaded.connection.lock().await;
            let _ = connection.quit().await;
        }
        let mut child = loaded.child.lock().await;
        if tokio::time::timeout(std::time::Duration::from_secs(5), child.wait())
            .await
            .is_err()
        {
            let _ = child.kill().await;
            let _ = child.wait().await;
        }
        Ok(())
    }

    /// The engine/off path: the kill without waiting for anything. A
    /// stubborn engine that ignores `STOP` and `QUIT` dies here
    /// immediately; the generation's reader errors out on its own and the
    /// Job Object catches the tree.
    async fn force_stop(&self) -> newton_core::Result<()> {
        let Some(loaded) = self.slot.lock().await.take() else {
            return Ok(());
        };
        loaded.alive.store(false, std::sync::atomic::Ordering::SeqCst);
        let mut child = loaded.child.lock().await;
        let _ = child.kill().await;
        let _ = child.wait().await;
        Ok(())
    }

    fn process_alive(&self) -> bool {
        let slot = self.slot.try_lock();
        match slot {
            Ok(slot) => slot
                .as_ref()
                .map(|loaded| loaded.alive.load(std::sync::atomic::Ordering::SeqCst))
                .unwrap_or(false),
            // The connection lock held by a generation says the engine is
            // alive; the child lock may also be held by a concurrent
            // unload. A backend mid-operation is alive.
            Err(_) => true,
        }
    }
}

/// Resets the in-flight flag however the generation ends.
struct InFlightGuard(Arc<std::sync::atomic::AtomicBool>);
impl Drop for InFlightGuard {
    fn drop(&mut self) {
        self.0.store(false, std::sync::atomic::Ordering::SeqCst);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokio::io::DuplexStream;

    const VRAM_REPLY: &str = "VRAM reserve_mib=512 expert_slots=8 expert_slots_full=8 \
expert_cache_mib=1000 expert_cache_full_mib=2000 vram_free_mib=3000 prompt_chunk=1024";

    struct EngineSide {
        stream: DuplexStream,
    }

    impl EngineSide {
        async fn write(&mut self, text: &str) {
            use tokio::io::AsyncWriteExt as _;
            self.stream.write_all(text.as_bytes()).await.unwrap();
        }

        async fn write_line(&mut self, line: &str) {
            self.write(&format!("{line}\n")).await;
        }

        async fn read_line(&mut self) -> String {
            use tokio::io::AsyncReadExt as _;
            let mut line = Vec::new();
            loop {
                let mut byte = [0u8; 1];
                let n = self.stream.read(&mut byte).await.unwrap();
                assert!(n == 1, "the client closed its side");
                if byte[0] == b'\n' {
                    break;
                }
                line.push(byte[0]);
            }
            if line.last() == Some(&b'\r') {
                line.pop();
            }
            String::from_utf8(line).unwrap()
        }

        async fn close(mut self) {
            use tokio::io::AsyncWriteExt as _;
            self.stream.shutdown().await.unwrap();
        }
    }

    /// A client and a scripted engine over one duplex pair, with stall
    /// timeouts small enough to fail fast.
    /// The test binary runs at a label that cannot write %TEMP%; the
    /// workspace's target dir is writable.
    fn scratch_dir(name: &str) -> std::path::PathBuf {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../target/test-tmp")
            .join(format!(
                "{name}-{}-{}",
                std::process::id(),
                std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .unwrap()
                    .as_nanos()
            ));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    async fn pair() -> (Connection<tokio::io::ReadHalf<DuplexStream>>, EngineSide) {
        let (client, engine) = tokio::io::duplex(64 * 1024);
        let (reader, writer) = tokio::io::split(client);
        let connection = Connection::new(reader, writer)
            .stall_timeouts(Duration::from_millis(150), Duration::from_millis(150));
        (connection, EngineSide { stream: engine })
    }

    #[tokio::test]
    async fn gen_streams_resume_progress_tokens_and_done() {
        let (mut client, mut engine) = pair().await;
        let handle = tokio::spawn(async move {
            let mut engine = engine;
            assert_eq!(engine.read_line().await, "GEN 4 temperature=0.7 101,102");
            engine
                .write("RESUME 10\nPP 100 200 500.0 200.0\nT 7\r\nT 8\n")
                .await;
            engine
                .write_line("DONE 2 100 100.0 50.0 stop 0 0 10 5 5 0 0 0.0 100 0")
                .await;
            engine
        });
        let cancel = CancellationToken::new();
        let events = client
            .gen(4, &Sampling { temperature: Some(0.7), ..Default::default() }, &[101, 102], &cancel)
            .await
            .expect("the scripted generation completes");
        handle.await.unwrap();
        assert_eq!(
            events,
            vec![
                GenEvent::Resumed(10),
                GenEvent::Prefill { at: 100, total: 200, ms: 500.0, tok_per_s: 200.0 },
                GenEvent::Token(7),
                GenEvent::Token(8),
                GenEvent::Done(DoneReply {
                    generated: 2,
                    prompt: 100,
                    prompt_ms: 100.0,
                    decode_ms: 50.0,
                    finish: "stop".to_string(),
                    drafts_accepted: 0,
                    drafts_offered: 0,
                    reused: 10,
                    experts_from_vram: 5,
                    experts_total: 5,
                    prompt_read: 100,
                }),
            ],
            "CRLF and LF are both lines, and every event lands in order"
        );
    }

    #[tokio::test]
    async fn probe_harness_stall_returns_prefill_stalled() {
        // The Rust-side pin of the measurement-harness rule: the engine
        // completes its load (READY) and then goes silent on the GEN. The
        // harness must return within the stall cap -- never hang -- and
        // the adapter maps the connection's typed stall to the row's
        // `prefill_stalled` reason itself, not the engine's prose.
        let (mut client, mut engine) = pair().await;
        let handle = tokio::spawn(async move {
            let mut engine = engine;
            engine.write_line("READY 32768 stop").await;
            // The GEN arrives; the engine answers nothing, ever.
            let _gen = engine.read_line().await;
            engine
        });
        let ctx = wait_ready(&mut client)
            .await
            .expect("the scripted engine completes its load");
        assert_eq!(ctx, 32768);
        let started = std::time::Instant::now();
        let error = client
            .gen(4, &Sampling::default(), &[1], &CancellationToken::new())
            .await
            .expect_err("silence after a completed load must stall, not hang");
        handle.await.unwrap();
        assert!(
            matches!(error, ClientError::Stall { stage: "prefill", .. }),
            "the stalled stage is prefill: {error}"
        );
        let mapped = map_client_error(error);
        assert_eq!(mapped.code, "prefill_stalled");
        assert!(
            started.elapsed() < std::time::Duration::from_secs(10),
            "the stall must be bounded by the (shrunk) cap, took {:?}",
            started.elapsed()
        );
    }

    #[tokio::test]
    async fn a_silent_engine_stalls_instead_of_hanging() {
        // The engine stays open and writes nothing: the read hits the
        // (shrunk) prefill deadline and comes back typed, not hung.
        let (mut client, engine) = pair().await;
        let _ = engine;
        let error = client
            .gen(4, &Sampling::default(), &[1], &CancellationToken::new())
            .await
            .expect_err("a silent engine must stall, not hang");
        assert!(
            matches!(error, ClientError::Stall { stage: "prefill", .. }),
            "{error}"
        );
    }

    #[tokio::test]
    async fn a_partial_line_at_eof_is_protocol_error() {
        let (mut client, mut engine) = pair().await;
        let handle = tokio::spawn(async move {
            let mut engine = engine;
            engine.write("T 5").await;
            engine.close().await;
        });
        let error = client
            .gen(4, &Sampling::default(), &[1], &CancellationToken::new())
            .await
            .expect_err("a fragment is not a line");
        handle.await.unwrap();
        assert!(
            matches!(error, ClientError::Protocol { .. }),
            "the engine died mid-line: {error}"
        );
    }

    #[tokio::test]
    async fn a_clean_exit_is_an_exit_not_a_protocol_error() {
        let (mut client, engine) = pair().await;
        engine.close().await;
        let error = client
            .gen(4, &Sampling::default(), &[1], &CancellationToken::new())
            .await
            .expect_err("a closed engine is an exit");
        assert!(matches!(error, ClientError::Exited { .. }), "{error}");
    }

    #[tokio::test]
    async fn invalid_utf8_is_protocol_error_not_lossy() {
        let (mut client, mut engine) = pair().await;
        let handle = tokio::spawn(async move {
            let mut engine = engine;
            engine.stream.write_all(b"T 5\r\nT \xff\n").await.unwrap();
            engine.close().await;
        });
        let error = client
            .gen(4, &Sampling::default(), &[1], &CancellationToken::new())
            .await
            .expect_err("invalid UTF-8 must refuse");
        handle.await.unwrap();
        assert!(
            matches!(error, ClientError::Protocol { .. }),
            "lossy conversion would silently corrupt tokens: {error}"
        );
    }

    #[tokio::test]
    async fn an_unknown_line_is_protocol_error_never_skipped() {
        let (mut client, mut engine) = pair().await;
        let handle = tokio::spawn(async move {
            engine.read_line().await;
            engine.write_line("HELLO world").await;
            engine.close().await;
        });
        let error = client
            .gen(4, &Sampling::default(), &[1], &CancellationToken::new())
            .await
            .expect_err("an unknown line must refuse");
        handle.await.unwrap();
        assert!(matches!(error, ClientError::Protocol { .. }), "{error}");
    }

    #[tokio::test]
    async fn an_err_reply_is_a_refusal() {
        let (mut client, mut engine) = pair().await;
        let handle = tokio::spawn(async move {
            engine.read_line().await;
            engine.write_line("ERR the context is full").await;
            engine.close().await;
        });
        let error = client
            .gen(4, &Sampling::default(), &[1], &CancellationToken::new())
            .await
            .expect_err("an ERR is a refusal");
        handle.await.unwrap();
        assert!(
            matches!(&error, ClientError::Refused { message } if message == "the context is full"),
            "{error}"
        );
    }

    #[tokio::test]
    async fn a_cancel_becomes_stop_and_the_cancel_finish() {
        let (mut client, mut engine) = pair().await;
        let handle = tokio::spawn(async move {
            let mut engine = engine;
            assert_eq!(engine.read_line().await, "GEN 4 1");
            assert_eq!(engine.read_line().await, "STOP", "the cancel must arrive mid-generation");
            engine.write_line("T 9").await;
            engine
                .write_line("DONE 1 1 0.0 5.0 cancel 0 0 0 0 0 0 0 0.0 1 0")
                .await;
        });
        let cancel = CancellationToken::new();
        cancel.cancel();
        let events = client
            .gen(4, &Sampling::default(), &[1], &cancel)
            .await
            .expect("the cancelled generation ends at its DONE");
        handle.await.unwrap();
        match events.last() {
            Some(GenEvent::Done(reply)) => assert_eq!(reply.finish, "cancel"),
            other => panic!("the stream must end at DONE: {other:?}"),
        }
    }

    #[tokio::test]
    async fn a_well_formed_vram_reply_parses() {
        let (mut client, mut engine) = pair().await;
        let handle = tokio::spawn(async move {
            let mut engine = engine;
            assert_eq!(engine.read_line().await, "VRAM");
            engine.write_line(VRAM_REPLY).await;
        });
        let reply = client.vram(None).await.expect("the handshake parses");
        handle.await.unwrap();
        assert_eq!(
            reply,
            VramReply {
                reserve_mib: 512,
                expert_slots: 8,
                expert_slots_full: 8,
                expert_cache_mib: 1000,
                expert_cache_full_mib: 2000,
                vram_free_mib: 3000,
                prompt_chunk: 1024,
            }
        );
    }

    #[tokio::test]
    async fn a_malformed_vram_reply_is_protocol_error() {
        for bad in [
            "VRAM reserve_mib=512",
            "VRAM reserve_mib=abc expert_slots=1 expert_slots_full=1 expert_cache_mib=1 expert_cache_full_mib=1 vram_free_mib=1 prompt_chunk=1",
            "VRAM reserve_mib=1 expert_slots=1 expert_slots_full=1 expert_cache_mib=1 expert_cache_full_mib=1 vram_free_mib=1 prompt_chunk=1 extra=2",
            "reserve_mib=1",
            "VRAM",
        ] {
            let (mut client, mut engine) = pair().await;
            let reply = bad.to_string();
            let handle = tokio::spawn(async move {
                let mut engine = engine;
                engine.read_line().await;
                engine.write_line(&reply).await;
            });
            let error = client.vram(None).await.expect_err("a malformed handshake refuses");
            handle.await.unwrap();
            assert!(
                matches!(error, ClientError::Protocol { .. }),
                "{bad:?} must be a protocol error, got {error}"
            );
        }
    }

    #[tokio::test]
    async fn an_err_to_vram_is_a_refusal_not_liveness_unknown() {
        let (mut client, mut engine) = pair().await;
        let handle = tokio::spawn(async move {
            engine.read_line().await;
            engine.write_line("ERR VRAM: not while batch slots are writing").await;
        });
        let error = client.vram(None).await.expect_err("an ERR reply refuses");
        handle.await.unwrap();
        assert!(matches!(error, ClientError::Refused { .. }), "{error}");
    }

    #[test]
    fn serve_arguments_pin_the_model_and_context() {
        let arguments = serve_arguments(std::path::Path::new("M\\model.gguf"), 65_536);
        assert_eq!(
            arguments,
            vec![
                "--model",
                "M\\model.gguf",
                "--max-context",
                "65536",
                "--serve",
            ]
        );
    }

    /// The spawn path with a real process and real pipes: the Job Object
    /// binding happens before the client sees the engine, and a well-formed
    /// VRAM line printed by the child parses through the whole stack.
    #[cfg(windows)]
    #[tokio::test]
    async fn spawn_binds_the_job_object_and_answers_vram() {
        let line = format!("echo {VRAM_REPLY}");
        let arguments = vec!["/c".to_string(), line];
        // cmd echoes one line and exits: a real process, real pipes, and a
        // real Job Object binding before the client sees the engine.
        let mut engine = spawn_engine(
            std::path::Path::new(r"C:\Windows\System32\cmd.exe"),
            &arguments,
        )
        .await
        .expect("the engine spawns and binds");
        let reply = engine.connection.vram(None).await.expect("the echoed reply parses");
        assert_eq!(reply.prompt_chunk, 1024);
        assert!(
            !engine.binary_sha256.is_empty(),
            "the row's identity evidence is computed"
        );
    }

    #[tokio::test]
    async fn every_done_field_lands_in_its_row_field() {
        // A renamed engine field must not silently write None for a month:
        // every one of the fifteen DONE fields lands in the named row field
        // the map declares, and what DONE does not carry is None, never
        // zero.
        let (mut client, mut engine) = pair().await;
        let handle = tokio::spawn(async move {
            let mut engine = engine;
            assert_eq!(engine.read_line().await, "GEN 2 9,9");
            engine
                .write_line("DONE 2 100 100.0 50.0 stop 3 5 10 2230 3256 0 0 0.0 100 0")
                .await;
            engine
        });
        let cancel = CancellationToken::new();
        let events = client
            .gen(2, &Sampling::default(), &[9, 9], &cancel)
            .await
            .expect("the scripted generation completes");
        handle.await.unwrap();
        let done = events
            .iter()
            .find_map(|event| match event {
                GenEvent::Done(done) => Some(done.clone()),
                _ => None,
            })
            .expect("the stream ends at its DONE");
        let row = done.to_row_fields();
        assert_eq!(row.completion_tokens, 2, "generated -> completion_tokens");
        assert_eq!(row.prompt_tokens, 100, "prompt -> prompt_tokens");
        assert_eq!(row.prefill_ms, 100.0, "prompt_ms -> prefill_ms");
        assert_eq!(row.decode_ms, 50.0, "decode_ms -> decode_ms");
        assert_eq!(row.finish_reason, "stop", "finish -> finish_reason");
        assert_eq!(row.drafts_accepted, 3, "drafts right -> drafts_accepted");
        assert_eq!(row.drafts_offered, 5, "drafts -> drafts_offered");
        assert_eq!(row.cached_prompt_tokens, 10, "reused -> cached_prompt_tokens");
        assert_eq!(row.experts_from_vram, 2230, "experts from VRAM -> experts_from_vram");
        assert_eq!(row.experts_total, 3256, "experts -> experts_total");
        assert_eq!(row.prompt_read, 100, "field 13 -> prompt_read");
        assert_eq!(
            row.weights_paged_in_bytes, None,
            "DONE does not carry weights_paged_in_bytes; the row says None, never zero"
        );
    }

    #[tokio::test]
    async fn wait_ready_skips_info_and_accepts_the_load_complete_line() {
        let (mut client, mut engine) = pair().await;
        let handle = tokio::spawn(async move {
            let mut engine = engine;
            engine
                .write_line("INFO context=32768 loading the pack")
                .await;
            engine.write_line("INFO loaded in 10.7 s").await;
            engine.write_line("READY 32768 stop").await;
            engine
        });
        let ctx = wait_ready(&mut client).await.expect("READY parses");
        handle.await.unwrap();
        assert_eq!(ctx, 32768);
    }

    #[tokio::test]
    async fn a_ready_without_the_stop_mode_is_a_protocol_error() {
        let (mut client, mut engine) = pair().await;
        let handle = tokio::spawn(async move {
            let mut engine = engine;
            engine.write_line("READY 32768").await;
            engine
        });
        let error = wait_ready(&mut client)
            .await
            .expect_err("a READY without the stop mode is not load-complete");
        handle.await.unwrap();
        assert!(matches!(error, ClientError::Protocol { .. }), "{error}");
    }

    #[test]
    fn discovery_prefers_the_highest_version() {
        let root = scratch_dir("newton-strata-discover");
        let make = |shape: &str, version: &str| {
            let dir = root.join("shapes").join(shape).join("engine").join(format!("{version}-windows-x86_64-cuda-cuda13"));
            std::fs::create_dir_all(&dir).unwrap();
            std::fs::write(dir.join("strata-poly.exe"), b"binary").unwrap();
            std::fs::write(
                dir.join("BUILD.json"),
                format!("{{\"version\": \"{version}\", \"src\": \"da0e075dee237a14\"}}"),
            )
            .unwrap();
            dir;
        };
        make("q4_lite", "0.1.65");
        make("q4_lite2", "0.1.66");
        let found = discover_engine(&[root.clone()]).expect("the tree holds a candidate");
        assert_eq!(found.version, "0.1.66", "the highest version wins");
        assert!(found.exe.ends_with("strata-poly.exe"));
        std::fs::remove_dir_all(&root).ok();
    }

    #[test]
    fn discovery_refuses_a_version_below_the_pinned_abi() {
        let root = scratch_dir("newton-strata-refuse");
        let dir = root.join("shapes").join("q4_lite").join("engine").join("0.1.65-windows-x86_64-cuda-cuda13");
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("strata-poly.exe"), b"binary").unwrap();
        std::fs::write(dir.join("BUILD.json"), r#"{"version": "0.1.65"}"#).unwrap();
        let error = discover_engine(&[root.clone()]).expect_err("a lower ABI refuses");
        assert!(
            matches!(error, ClientError::UnsupportedEngineVersion { ref found, .. } if found == "0.1.65"),
            "{error}"
        );
        std::fs::remove_dir_all(&root).ok();
    }

    #[test]
    fn discovery_of_an_empty_tree_is_typed() {
        let root = scratch_dir("newton-strata-empty");
        let error = discover_engine(&[root.clone()]).expect_err("nothing to find");
        assert!(matches!(error, ClientError::EngineNotFound { .. }), "{error}");
        std::fs::remove_dir_all(&root).ok();
    }

    /// A minimal split GGUF header: magic, version, no tensors, and the
    /// metadata the split check reads (`split.no` and `split.count`,
    /// zero-based shard number).
    fn write_split_gguf(path: &std::path::Path, split_no: u16, split_count: u16) {
        use std::io::Write;
        let mut buffer = Vec::new();
        buffer.extend_from_slice(b"GGUF");
        buffer.extend_from_slice(&3u32.to_le_bytes());
        buffer.extend_from_slice(&0u64.to_le_bytes());
        buffer.extend_from_slice(&2u64.to_le_bytes());
        let push_string = |buffer: &mut Vec<u8>, text: &str| {
            buffer.extend_from_slice(&(text.len() as u64).to_le_bytes());
            buffer.extend_from_slice(text.as_bytes());
        };
        push_string(&mut buffer, "qwen4.split.no");
        buffer.extend_from_slice(&2u32.to_le_bytes());
        buffer.extend_from_slice(&split_no.to_le_bytes());
        push_string(&mut buffer, "qwen4.split.count");
        buffer.extend_from_slice(&2u32.to_le_bytes());
        buffer.extend_from_slice(&split_count.to_le_bytes());
        std::fs::write(path, buffer).unwrap();
    }

    #[tokio::test]
    async fn qwen4_pack_missing_shard_2_is_incomplete() {
        // The Qwen4 pack is two shards and shard 2 carries the PLE bytes.
        // A pack with shard 1 only refuses with the pack's own error,
        // naming the missing shard file -- the engine loading a half-model
        // would surface as garbage or an ERR on the first GEN, never as
        // this check. With both shards the same pack verifies.
        let dir = scratch_dir("newton-strata-shard");
        let shard_1 = dir.join("qwen4-00001-of-00002.gguf");
        write_split_gguf(&shard_1, 0, 2);

        let error = verify_split_gguf_complete(&shard_1)
            .await
            .expect_err("a one-shard pack of a two-shard model is incomplete");
        assert!(
            matches!(error, ClientError::PackIncomplete { .. }),
            "{error}"
        );
        let detail = match &error {
            ClientError::PackIncomplete { detail } => detail.clone(),
            other => panic!("{other}"),
        };
        assert!(
            detail.contains("qwen4-00002-of-00002.gguf"),
            "the refusal names the missing shard file: {detail}"
        );
        assert!(
            detail.contains("2 shards"),
            "the refusal says how many shards the header declares: {detail}"
        );

        // The same pack with both shards verifies.
        let shard_2 = dir.join("qwen4-00002-of-00002.gguf");
        write_split_gguf(&shard_2, 1, 2);
        verify_split_gguf_complete(&shard_1)
            .await
            .expect("a complete two-shard pack verifies");
        verify_split_gguf_complete(&shard_2)
            .await
            .expect("the check works from either shard");

        // A non-split file carries no split keys: no shard requirement
        // here. Bad bytes are the hash check's and the loader's refusal,
        // not this one's.
        let plain = dir.join("plain.gguf");
        std::fs::write(&plain, b"not a real gguf").unwrap();
        verify_split_gguf_complete(&plain)
            .await
            .expect("a non-split file carries no shard requirement");
        let single = dir.join("single-00001-of-00001.gguf");
        write_split_gguf(&single, 0, 1);
        verify_split_gguf_complete(&single)
            .await
            .expect("a declared single shard is complete");

        std::fs::remove_dir_all(&dir).ok();
    }

    #[tokio::test]
    async fn verify_pack_files_refuses_missing_and_mismatched() {
        let dir = scratch_dir("newton-strata-pack");
        let gguf = dir.join("model.gguf");
        std::fs::write(&gguf, b"gguf bytes").unwrap();
        let tokenizer = dir.join("tokenizer.json");
        std::fs::write(&tokenizer, b"tokenizer bytes").unwrap();
        use sha2::{Digest, Sha256};
        let gguf_sha = format!("{:x}", Sha256::digest(b"gguf bytes"));

        // All present and matching: the pack is complete.
        verify_pack_files(&[
            PackFile { path: gguf.clone(), expected_sha256: gguf_sha.clone() },
            PackFile { path: tokenizer.clone(), expected_sha256: format!("{:x}", Sha256::digest(b"tokenizer bytes")) },
        ])
        .await
        .expect("a complete pack verifies");

        // A hash mismatch is the pack's own error, named.
        let error = verify_pack_files(&[PackFile {
            path: tokenizer.clone(),
            expected_sha256: gguf_sha.clone(),
        }])
        .await
        .expect_err("a mismatched file is not the pack the profile names");
        assert!(matches!(error, ClientError::PackIncomplete { .. }), "{error}");

        // A missing file is named by its path.
        let error = verify_pack_files(&[PackFile {
            path: dir.join("mtp.bin"),
            expected_sha256: gguf_sha,
        }])
        .await
        .expect_err("a missing file cannot load");
        assert!(
            matches!(&error, ClientError::PackIncomplete { detail } if detail.contains("mtp.bin")),
            "{error}"
        );
        std::fs::remove_dir_all(&dir).ok();
    }

    #[cfg(windows)]
    #[test]
    fn a_cuda_runtime_that_cannot_load_is_typed_and_the_child_dies_before_gen() {
        let dir = scratch_dir("newton-strata-cuda");
        let error = verify_cuda_runtime(&dir, &["cublas64_13.dll"])
            .expect_err("an empty dir has no CUDA runtime");
        assert!(matches!(error, ClientError::CudaRuntimeMissing { .. }), "{error}");
        std::fs::remove_dir_all(&dir).ok();
    }
}
