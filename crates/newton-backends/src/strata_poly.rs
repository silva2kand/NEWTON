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

    /// Run one `GEN` to its `DONE`. The prompt is token ids: the caller
    /// counted and encoded it with the verified tokenizer. A cancelled
    /// token turns into one `STOP` line, which the engine reads
    /// mid-generation; the stream then ends at a `DONE` whose finish is
    /// "cancel".
    pub async fn gen(
        &mut self,
        max_new: u32,
        sampling: &Sampling,
        ids: &[u32],
        cancel: &CancellationToken,
    ) -> Result<Vec<GenEvent>, ClientError> {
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
        let mut events = Vec::new();
        let mut stop_sent = false;
        loop {
            if cancel.is_cancelled() && !stop_sent {
                self.send("STOP").await?;
                stop_sent = true;
            }
            let in_decode = events.iter().any(|event| matches!(event, GenEvent::Token(_)));
            let line = self
                .read_line(
                    if in_decode { self.decode_stall } else { self.prefill_stall },
                    if in_decode { "decode" } else { "prefill" },
                )
                .await?;
            match line_breakdown(&line)? {
                Line::Err(why) => {
                    return Err(ClientError::Refused {
                        message: why.to_string(),
                    })
                }
                Line::Resumed(tokens) => events.push(GenEvent::Resumed(tokens)),
                Line::Prefill(at, total, ms, tok_per_s) => {
                    events.push(GenEvent::Prefill { at, total, ms, tok_per_s })
                }
                Line::Token(id) => events.push(GenEvent::Token(id)),
                Line::Done(reply) => {
                    events.push(GenEvent::Done(reply));
                    return Ok(events);
                }
            }
        }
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

/// Spawn the engine and bind it to the kill-on-close Job Object before the
/// first `GEN`. A failed assignment kills the child and returns
/// `job_object_assign_failed`: Newton never proceeds with an unowned
/// process.
pub async fn spawn_engine(
    program: &std::path::Path,
    arguments: &[String],
) -> Result<SpawnedEngine, ClientError> {
    use tokio::process::Command;

    let mut command = Command::new(program);
    command
        .args(arguments)
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .kill_on_drop(true);
    let mut child = command.spawn().map_err(ClientError::Io)?;
    #[cfg(windows)]
    {
        use std::os::windows::io::AsRawHandle;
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
}
