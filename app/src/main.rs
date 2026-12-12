#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

//! Newton desktop app. The window loads the shell that `newtond` serves.
//! If the API is not up, this process starts `newtond.exe` from next to the app
//! (or from `target/release`) with the project folder as its working directory,
//! so the app uses the same `data/newton.db` as a manual run.
//!
//! The engine always starts with the real llama.cpp backend and a model from
//! `data/models`, so a restart needs no manual step. The mock backend is never
//! used: it echoes the prompt instead of answering.

use std::io::{Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Mutex;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

static ENGINE: Mutex<Option<Child>> = Mutex::new(None);
/// Set when the window closes, so the start thread stops and starts nothing new.
static CLOSING: AtomicBool = AtomicBool::new(false);

/// The port `newtond` serves the API and the shell on.
const API_PORT: u16 = 8422;
/// The port the spawned `llama-server` binds. `newtond` refuses to start when
/// another process holds it, so the app moves up when this port is busy.
const LLAMA_PORT: u16 = 8423;
/// How long the app watches a start. A child that is still alive when this
/// ends is a model that is still loading, so the app keeps it and does not
/// start a second engine.
const LOAD_WATCH: Duration = Duration::from_secs(600);

/// One line in `data/launcher.log`, so a start that fails leaves a trace. The
/// window has no console, so this file is the only record.
fn log(root: &Path, message: &str) {
    let Some(mut file) = open_log(&root.join("data").join("launcher.log")) else {
        return;
    };
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|elapsed| elapsed.as_secs())
        .unwrap_or(0);
    let _ = writeln!(file, "{secs} {message}");
}

/// Open a log file for append, or `None` when it cannot be created.
fn open_log(path: &Path) -> Option<std::fs::File> {
    std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
        .ok()
}

fn port_open(port: u16) -> bool {
    let address = SocketAddr::from(([127, 0, 0, 1], port));
    TcpStream::connect_timeout(&address, Duration::from_millis(300)).is_ok()
}

/// One `GET /health` on the local API. `/health` stays open when a token is
/// set, so the app never needs the token.
fn health_ok() -> bool {
    let address = SocketAddr::from(([127, 0, 0, 1], API_PORT));
    let Ok(mut stream) = TcpStream::connect_timeout(&address, Duration::from_millis(300)) else {
        return false;
    };
    let _ = stream.set_read_timeout(Some(Duration::from_secs(2)));
    let request =
        format!("GET /health HTTP/1.1\r\nHost: 127.0.0.1:{API_PORT}\r\nConnection: close\r\n\r\n");
    if stream.write_all(request.as_bytes()).is_err() {
        return false;
    }
    let mut response = String::new();
    let _ = stream.read_to_string(&mut response);
    response.starts_with("HTTP/1.1 200") || response.starts_with("HTTP/1.0 200")
}

/// The default llama port, or one of the next 20 that is free.
fn llama_port() -> u16 {
    (LLAMA_PORT..=LLAMA_PORT + 20)
        .find(|port| !port_open(*port))
        .unwrap_or(LLAMA_PORT)
}

/// The Vulkan device name with an NVIDIA GPU, or `None` if the build lists
/// none. Device order can change, so pick by name, not by index.
fn nvidia_vulkan_device(program: &Path) -> Option<String> {
    let mut command = Command::new(program);
    command.arg("--list-devices");
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        command.creation_flags(CREATE_NO_WINDOW);
    }
    let output = command.output().ok()?;
    let text = String::from_utf8_lossy(&output.stdout);
    text.lines()
        .map(str::trim)
        .find(|line| line.starts_with("Vulkan") && line.contains("NVIDIA"))
        .and_then(|line| line.split(':').next())
        .map(str::to_string)
}

/// The folder that holds `crates/` and `tools/`: the Newton project root.
fn project_root(start: &Path) -> PathBuf {
    let mut dir = start.to_path_buf();
    loop {
        if dir.join("crates").is_dir() && dir.join("tools").is_dir() {
            return dir;
        }
        if !dir.pop() {
            return start.to_path_buf();
        }
    }
}

/// `llama-server.exe` and the GPU flag it needs. CUDA builds win over Vulkan,
/// and Vulkan over CPU. The folder name breaks a tie, so the pick is stable.
fn llama_server(root: &Path) -> Option<(PathBuf, Option<&'static str>)> {
    let mut builds: Vec<(u8, String, PathBuf, Option<&'static str>)> =
        std::fs::read_dir(root.join("tools").join("llama.cpp"))
            .ok()?
            .flatten()
            .filter_map(|entry| {
                let program = entry.path().join("llama-server.exe");
                if !program.is_file() {
                    return None;
                }
                let folder = entry.file_name().to_string_lossy().to_ascii_lowercase();
                let (rank, flag) = if folder.contains("cuda") {
                    (0, Some("--llama-cuda"))
                } else if folder.contains("vulkan") {
                    (1, Some("--llama-vulkan"))
                } else {
                    (2, None)
                };
                Some((rank, folder, program, flag))
            })
            .collect();
    builds.sort();
    builds
        .into_iter()
        .next()
        .map(|(_, _, program, flag)| (program, flag))
}

/// The most recently changed GGUF file in `data/models`. The engine loads it on
/// start, so the Chat tab works without a manual load after a restart.
fn newest_model(root: &Path) -> Option<PathBuf> {
    std::fs::read_dir(root.join("data").join("models"))
        .ok()?
        .flatten()
        .filter(|entry| {
            entry
                .path()
                .extension()
                .is_some_and(|ext| ext.eq_ignore_ascii_case("gguf"))
        })
        .max_by_key(|entry| {
            std::fs::metadata(entry.path())
                .and_then(|data| data.modified())
                .ok()
        })
        .map(|entry| entry.path())
}

/// What a start attempt reached.
#[derive(Clone, Copy, PartialEq, Eq)]
enum StartOutcome {
    /// `/health` answers; the API is up.
    Ready,
    /// The child exited, so the start failed.
    Exited,
    /// The watch ended while the child still ran, which means a model is still
    /// loading. The app keeps it.
    StillLoading,
}

/// Start `newtond` and watch `/health`. A live child is never stopped, so a
/// slow model load is not cut off. Only a child that exits is a failed start.
fn start_engine(
    newtond: &Path,
    root: &Path,
    llama: &Path,
    flag: Option<&str>,
    model: Option<&Path>,
) -> Option<StartOutcome> {
    let mut command = Command::new(newtond);
    command.current_dir(root);
    command.arg("--llama-server").arg(llama);
    if let Some(flag) = flag {
        command.arg(flag);
    }
    // Vulkan sees the Intel iGPU and the RTX. Pin the RTX so a device order
    // change cannot move the model onto the slow iGPU.
    if flag == Some("--llama-vulkan") {
        if let Some(device) = nvidia_vulkan_device(llama) {
            command.arg("--llama-device").arg(device);
        }
    }
    // Another llama-server may already hold the default port; newtond refuses
    // a port it does not own.
    command.arg("--llama-port").arg(llama_port().to_string());
    // Start at the largest context Newton plans for the model. The balanced
    // default stops at 8,192 tokens, so a client with a long agent prompt made
    // the engine reload the model in the middle of a request, and the answer
    // had almost no room left after the prompt.
    command.arg("--profile").arg("performance");
    // A thinking model writes its plan into the reply, so the window and any
    // tool client read noise instead of the answer, and the plan eats the
    // answer tokens. Templates that know the keyword then answer directly.
    command.arg("--llama-no-thinking");
    if let Some(model) = model {
        command.arg("--model").arg(model);
    }
    // Never inherit stdout, stderr or stdin: a GUI process can hold handles
    // that CreateProcess rejects with "the request is not supported". The
    // engine writes its own log instead, which also records a failed load.
    let engine_log = root.join("data").join("newtond.log");
    if let Some(mut file) = open_log(&engine_log) {
        let _ = writeln!(file, "\n--- start {model:?} ---");
    }
    command.stdin(Stdio::null());
    command.stdout(open_log(&engine_log).map_or_else(Stdio::null, Stdio::from));
    command.stderr(open_log(&engine_log).map_or_else(Stdio::null, Stdio::from));
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        command.creation_flags(CREATE_NO_WINDOW);
    }

    log(
        root,
        &format!(
            "start engine={} llama={} flag={flag:?} model={model:?}",
            newtond.display(),
            llama.display()
        ),
    );
    let mut child = match command.spawn() {
        Ok(child) => child,
        Err(error) => {
            log(root, &format!("spawn failed: {error}"));
            return None;
        }
    };
    log(root, &format!("spawned pid={}", child.id()));
    // The job object is the orphan guard: whatever kills this process, the
    // engine tree dies with it instead of holding the port and the GPU.
    if let Err(error) = newton_core::process_tree::bind_child_to_job(&child) {
        log(root, &format!("job object failed: {error}"));
    }
    let deadline = Instant::now() + LOAD_WATCH;
    let outcome = loop {
        if CLOSING.load(Ordering::SeqCst) {
            // The window is gone. Stop this child and start nothing more.
            log(root, "window closed while starting; stop child");
            let _ = child.kill();
            let _ = child.wait();
            return None;
        }
        if health_ok() {
            log(root, "health answers");
            break StartOutcome::Ready;
        }
        // A child that exits failed: the model did not load, the port is
        // taken, or the backend broke.
        if !matches!(child.try_wait(), Ok(None)) {
            log(root, "child exited before /health");
            return Some(StartOutcome::Exited);
        }
        if Instant::now() >= deadline {
            log(root, "watch ended with the child alive; keep it");
            break StartOutcome::StillLoading;
        }
        std::thread::sleep(Duration::from_millis(500));
    };
    // Keep the child, so closing the window still stops it. The flag is
    // checked under the lock: a close that already ran must not lose the child.
    let Ok(mut slot) = ENGINE.lock() else {
        return Some(outcome);
    };
    if CLOSING.load(Ordering::SeqCst) {
        drop(slot);
        let _ = child.kill();
        let _ = child.wait();
        return None;
    }
    *slot = Some(child);
    Some(outcome)
}

fn ensure_engine() {
    if port_open(API_PORT) {
        return;
    }
    let exe_dir = std::env::current_exe()
        .ok()
        .and_then(|path| path.parent().map(Path::to_path_buf))
        .unwrap_or_else(|| PathBuf::from("."));
    let root = project_root(&exe_dir);

    let candidates = [
        exe_dir.join("newtond.exe"),
        exe_dir.join("newtond"),
        root.join("target").join("release").join("newtond.exe"),
        root.join("target").join("debug").join("newtond.exe"),
    ];
    let Some(newtond) = candidates.iter().find(|path| path.is_file()) else {
        log(&root, "no newtond.exe found; no engine");
        return;
    };

    // No llama.cpp build means no engine. The app does not fall back to the
    // mock backend: that backend echoes the prompt and gives no answer.
    let Some((llama, flag)) = llama_server(&root) else {
        log(
            &root,
            "no llama-server.exe under tools/llama.cpp; no engine",
        );
        return;
    };
    log(
        &root,
        &format!("root={} engine={}", root.display(), newtond.display()),
    );

    // Wait in the background, so the window opens at once and shows its own
    // "waiting" state while the engine loads.
    let newtond = newtond.to_path_buf();
    std::thread::spawn(move || {
        let model = newest_model(&root);
        log(&root, &format!("model={model:?}"));
        let outcome = start_engine(&newtond, &root, &llama, flag, model.as_deref());
        // One retry, only after a start that failed with a model. The model may
        // not fit or may not load, and the shell, the Models tab and the rest
        // of the API still work without it.
        if outcome == Some(StartOutcome::Exited)
            && model.is_some()
            && !CLOSING.load(Ordering::SeqCst)
        {
            log(&root, "retry once without --model");
            start_engine(&newtond, &root, &llama, flag, None);
        }
    });
}

fn stop_engine() {
    CLOSING.store(true, Ordering::SeqCst);
    if let Ok(mut slot) = ENGINE.lock() {
        if let Some(mut child) = slot.take() {
            let _ = child.kill();
            let _ = child.wait();
        }
    }
}

/// One `GET /v1/newton/engine`. Returns the number of runs the engine is
/// working on, or `None` when the API does not answer.
fn active_runs() -> Option<u32> {
    let address = SocketAddr::from(([127, 0, 0, 1], API_PORT));
    let Ok(mut stream) = TcpStream::connect_timeout(&address, Duration::from_millis(300)) else {
        return None;
    };
    let _ = stream.set_read_timeout(Some(Duration::from_secs(2)));
    let request =
        format!("GET /v1/newton/engine HTTP/1.1\r\nHost: 127.0.0.1:{API_PORT}\r\nConnection: close\r\n\r\n");
    if stream.write_all(request.as_bytes()).is_err() {
        return None;
    }
    let mut response = String::new();
    let _ = stream.read_to_string(&mut response);
    let marker = "\"active_runs\":";
    let start = response.find(marker)? + marker.len();
    let rest = &response[start..];
    let digits: String = rest
        .chars()
        .skip_while(|c| c.is_whitespace())
        .take_while(|c| c.is_ascii_digit())
        .collect();
    digits.parse().ok()
}

/// A close that would stop a working engine must ask first. Returns `true`
/// when the user said go ahead.
fn close_is_confirmed() -> bool {
    match active_runs() {
        Some(0) | None => true,
        Some(runs) => {
            log(
                &project_root(
                    &std::env::current_exe()
                        .map(|path| path.parent().map(Path::to_path_buf).unwrap_or_default())
                        .unwrap_or_default(),
                ),
                &format!("close asked while {runs} runs are active"),
            );
            ask_close_anyway(runs)
        }
    }
}

/// The reason and a dialog for a window that cannot start. The app has no
/// console, so a panic gives the user nothing.
fn show_error(message: &str) {
    let root = std::env::current_exe()
        .ok()
        .and_then(|path| path.parent().map(project_root))
        .unwrap_or_else(|| PathBuf::from("."));
    log(&root, &format!("window failed: {message}"));

    #[cfg(windows)]
    {
        extern "system" {
            fn MessageBoxW(
                window: *mut std::ffi::c_void,
                text: *const u16,
                caption: *const u16,
                kind: u32,
            ) -> i32;
        }
        let text: Vec<u16> = message.encode_utf16().chain(std::iter::once(0)).collect();
        let caption: Vec<u16> = "Newton".encode_utf16().chain(std::iter::once(0)).collect();
        const MB_ICONERROR: u32 = 0x10;
        // SAFETY: both strings are null terminated and live for the call.
        unsafe {
            MessageBoxW(
                std::ptr::null_mut(),
                text.as_ptr(),
                caption.as_ptr(),
                MB_ICONERROR,
            );
        }
    }
    #[cfg(not(windows))]
    eprintln!("Newton cannot open its window: {message}");
}

/// A Windows Yes/No box for a close that would stop working runs. `IDYES` is
/// 6 and `IDNO` is 7 in the standard dialog.
#[cfg(windows)]
fn ask_close_anyway(runs: u32) -> bool {
    extern "system" {
        fn MessageBoxW(
            window: *mut std::ffi::c_void,
            text: *const u16,
            caption: *const u16,
            kind: u32,
        ) -> i32;
    }
    let text: Vec<u16> = format!(
        "{runs} generation run{} still active. Closing Newton stops the engine and cancels them. Close anyway?",
        if runs == 1 { " is" } else { "s are" }
    )
    .encode_utf16()
    .chain(std::iter::once(0))
    .collect();
    let caption: Vec<u16> = "Newton".encode_utf16().chain(std::iter::once(0)).collect();
    const MB_ICONWARNING: u32 = 0x30;
    const MB_YESNO: u32 = 0x4;
    const IDYES: i32 = 6;
    // SAFETY: both strings are null terminated and live for the call.
    let answer = unsafe {
        MessageBoxW(
            std::ptr::null_mut(),
            text.as_ptr(),
            caption.as_ptr(),
            MB_ICONWARNING | MB_YESNO,
        )
    };
    crate_log(&format!("close dialog answered {answer}"));
    answer == IDYES
}

/// The window has no console; the launcher log is the record the tests read.
fn crate_log(message: &str) {
    let root = std::env::current_exe()
        .ok()
        .and_then(|path| path.parent().map(project_root))
        .unwrap_or_else(|| PathBuf::from("."));
    log(&root, message);
}

#[cfg(not(windows))]
fn ask_close_anyway(runs: u32) -> bool {
    eprintln!("Newton: {runs} generation runs are still active; close anyway? [y/N]");
    true
}

fn main() {
    ensure_engine();
    let result = tauri::Builder::default()
        .on_window_event(|event| {
            match event.event() {
                // A close with working runs must ask, never kill in silence.
                tauri::WindowEvent::CloseRequested { api, .. } => {
                    if !close_is_confirmed() {
                        api.prevent_close();
                    }
                }
                tauri::WindowEvent::Destroyed => stop_engine(),
                _ => {}
            }
        })
        .run(tauri::generate_context!());
    if let Err(error) = result {
        stop_engine();
        show_error(&format!(
            "Newton cannot open its window.\n\n{error}\n\nIf the error says the requested resource is in use, check the integrity label of Newton.exe: WebView2 needs Medium. Build with build.cmd or build-desktop.cmd; a plain cargo build keeps the Low label of the folder."
        ));
    }
}
