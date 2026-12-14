//! Test helper: a backend process tree that ignores SIGTERM.
//!
//! The parent serves `/health` and an endless chat stream. It spawns a child
//! that holds a second port. On Unix the parent re-execs itself through a
//! shell that ignores SIGTERM, and the child inherits that disposition. Only a
//! process group kill or a Windows tree kill removes them.
//!
//! Readiness is deterministic. The child binds its port and writes a child
//! ready file. The parent binds its port, waits for the child file, then writes
//! one `READY` line with both PIDs and both ports. The test never guesses with
//! a sleep.

use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::process::Command;
use std::thread;
use std::time::{Duration, Instant};

fn main() {
    ensure_sigterm_ignored();
    let args: Vec<String> = std::env::args().collect();
    // The version probe the DFlash2 build gate runs before any argv is
    // sent. The stub reports a LOW build so a configured minimum refuses.
    if args.iter().any(|argument| argument == "--version") {
        println!("version: 1000 (stub) built for x86_64-pc-windows-msvc");
        return;
    }
    // The strata_poly lifecycle mode: the engine's serve-loop shape on
    // stdio. Prints the load's INFO + READY lines, then streams `T` tokens
    // forever on a `GEN` and ignores `STOP` and `QUIT` -- the stubborn
    // engine whose only end is the Job Object kill. It also spawns a real
    // child (a second copy of itself holding nothing), so the tree kill has
    // a tree to kill.
    if args.iter().any(|argument| argument == "--serve") {
        serve_lines();
        return;
    }
    if args.iter().any(|argument| argument == "--child") {
        let port = arg_value(&args, "--port")
            .and_then(|value| value.parse::<u16>().ok())
            .expect("--child needs --port");
        let parent_port = arg_value(&args, "--parent-port")
            .and_then(|value| value.parse::<u16>().ok())
            .expect("--child needs --parent-port");
        hold_port(port, parent_port);
        return;
    }

    let port = arg_value(&args, "--port")
        .and_then(|value| value.parse::<u16>().ok())
        .expect("--port is required");

    let executable = std::env::current_exe().expect("current executable");
    let child = Command::new(executable)
        .arg("--child")
        .arg("--port")
        .arg("0")
        .arg("--parent-port")
        .arg(port.to_string())
        .spawn()
        .expect("spawn the stubborn child");

    let Some(child_port) = wait_for_child_ready(port) else {
        eprintln!("the stubborn child did not bind its port");
        std::process::exit(1);
    };

    let alias = arg_value(&args, "--alias").unwrap_or_default();
    serve(port, child.id(), child_port, alias);
}

fn arg_value(args: &[String], name: &str) -> Option<String> {
    args.iter()
        .position(|argument| argument == name)
        .and_then(|index| args.get(index + 1))
        .cloned()
}

fn helper_dir() -> std::path::PathBuf {
    std::env::current_exe()
        .expect("current executable")
        .parent()
        .expect("executable directory")
        .to_path_buf()
}

fn ready_file(port: u16) -> std::path::PathBuf {
    helper_dir().join(format!("newton-stubborn-{port}.ready"))
}

fn child_ready_file(parent_port: u16) -> std::path::PathBuf {
    helper_dir().join(format!("newton-stubborn-child-{parent_port}.ready"))
}

fn wait_for_child_ready(parent_port: u16) -> Option<u16> {
    let path = child_ready_file(parent_port);
    let deadline = Instant::now() + Duration::from_secs(5);
    while Instant::now() < deadline {
        if let Ok(text) = std::fs::read_to_string(&path) {
            for part in text.split_whitespace() {
                if let Some(value) = part.strip_prefix("child_port=") {
                    if let Ok(port) = value.parse::<u16>() {
                        return Some(port);
                    }
                }
            }
        }
        thread::sleep(Duration::from_millis(10));
    }
    None
}

/// On Unix, re-exec through `sh` with SIGTERM ignored. The ignored disposition
/// survives `exec`, so the helper and its child cannot be stopped by SIGTERM.
#[cfg(unix)]
fn ensure_sigterm_ignored() {
    if std::env::var_os("NEWTON_STUBBORN_IGNORE_TERM").is_some() {
        return;
    }
    let executable = std::env::current_exe().expect("current executable");
    let mut command = Command::new("sh");
    command
        .arg("-c")
        .arg("trap '' TERM; exec \"$0\" \"$@\"")
        .arg(executable);
    for argument in std::env::args().skip(1) {
        command.arg(argument);
    }
    command.env("NEWTON_STUBBORN_IGNORE_TERM", "1");
    let status = command.status();
    std::process::exit(status.ok().and_then(|status| status.code()).unwrap_or(1));
}

#[cfg(not(unix))]
fn ensure_sigterm_ignored() {}

fn hold_port(port: u16, parent_port: u16) {
    let listener = TcpListener::bind(("127.0.0.1", port)).expect("bind the child port");
    let child_port = listener.local_addr().expect("child address").port();
    let _ = std::fs::write(
        child_ready_file(parent_port),
        format!(
            "child_pid={} child_port={child_port}\n",
            std::process::id()
        ),
    );
    for stream in listener.incoming() {
        if let Ok(mut stream) = stream {
            thread::spawn(move || {
                let mut buffer = [0u8; 1024];
                let _ = stream.read(&mut buffer);
                let _ = stream.write_all(
                    b"HTTP/1.1 200 OK\r\ncontent-length: 2\r\nconnection: close\r\n\r\nok",
                );
            });
        }
    }
}

fn serve(port: u16, child_pid: u32, child_port: u16, alias: String) {
    let listener = TcpListener::bind(("127.0.0.1", port)).expect("bind the backend port");
    let alias = std::sync::Arc::new(alias);
    // The argv rides on the ready file so a test can prove which flags the
    // spawner actually sent -- the measurement-harness rule, engine side.
    let _ = std::fs::write(
        ready_file(port),
        format!(
            "READY parent_pid={} child_pid={} parent_port={} child_port={}\nargs {:?}\n",
            std::process::id(),
            child_pid,
            port,
            child_port,
            std::env::args().skip(1).collect::<Vec<_>>()
        ),
    );
    for stream in listener.incoming() {
        if let Ok(stream) = stream {
            let alias = std::sync::Arc::clone(&alias);
            thread::spawn(move || handle(stream, &alias));
        }
    }
}

fn handle(mut stream: TcpStream, alias: &str) {
    let mut buffer = [0u8; 8192];
    let read = stream.read(&mut buffer).unwrap_or(0);
    let request = String::from_utf8_lossy(&buffer[..read]);
    if request.starts_with("GET /health") {
        let _ = stream.write_all(
            b"HTTP/1.1 200 OK\r\ncontent-length: 2\r\nconnection: close\r\n\r\nok",
        );
    } else if request.starts_with("GET /v1/models") {
        // Echo the alias, like llama-server does with `--alias`.
        let body = format!(
            "{{\"object\":\"list\",\"models\":[{{\"name\":\"{alias}\"}}],\"data\":[{{\"id\":\"{alias}\",\"object\":\"model\"}}]}}"
        );
        let _ = write!(
            stream,
            "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{}",
            body.len(),
            body
        );
    } else if request.starts_with("POST /v1/chat/completions") {
        let _ = stream.write_all(
            b"HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\ntransfer-encoding: chunked\r\n\r\n",
        );
        loop {
            let data =
                "data: {\"choices\":[{\"delta\":{\"content\":\"x\"},\"finish_reason\":null}]}\n\n";
            if write!(stream, "{:x}\r\n{}\r\n", data.len(), data).is_err() {
                break;
            }
            if stream.flush().is_err() {
                break;
            }
            thread::sleep(Duration::from_millis(50));
        }
    } else {
        let _ = stream.write_all(
            b"HTTP/1.1 404 Not Found\r\ncontent-length: 0\r\nconnection: close\r\n\r\n",
        );
    }
}

/// The strata_poly lifecycle mode: the engine's line protocol, badly. A
/// `GEN` streams `T` lines forever and never answers `STOP` or `QUIT`, so
/// only the Job Object's kill ends it. A grandchild holds a second port so
/// the kill has a tree to catch.
fn serve_lines() {
    use std::io::{BufRead, Write};
    let stdin = std::io::stdin();
    let mut stdout = std::io::stdout();
    let _ = writeln!(stdout, "INFO context=512 the stubborn engine loads");
    let _ = stdout.flush();
    let _ = writeln!(stdout, "READY 512 stop");
    let _ = stdout.flush();
    // The one crash the engine owns: a GEN whose prompt ids carry the
    // bytes of "crash" (99,114,97,115,104) kills the process mid-decode.
    // This is a genuine engine death -- no cancel, no kill -- the case
    // `backend_exited` exists for. STOP and QUIT stay ignored.
    const CRASH_IDS: &str = "99,114,97,115,104";
    for line in stdin.lock().lines() {
        let Ok(line) = line else { break };
        if line.starts_with("GEN ") {
            if line.contains(CRASH_IDS) {
                std::process::exit(3);
            }
            // An endless decode that ignores every cancel: the stalled
            // prefill and the polite STOP both do nothing here.
            loop {
                let _ = writeln!(stdout, "T 9");
                let _ = stdout.flush();
                thread::sleep(Duration::from_millis(50));
            }
        }
        // STOP, QUIT, everything else: ignored. The process only dies by
        // the kill or by its own crash.
    }
}
