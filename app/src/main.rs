#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

//! Newton desktop app. The window loads the shell that `newtond` serves.
//! If the API is not up, this process starts `newtond.exe` from next to the app
//! (or from `target/release`) with the project folder as its working directory,
//! so the app uses the same `data/newton.db` as a manual run.

use std::net::TcpStream;
use std::path::{Path, PathBuf};
use std::process::{Child, Command};
use std::sync::Mutex;
use std::time::Duration;

static ENGINE: Mutex<Option<Child>> = Mutex::new(None);

fn port_open() -> bool {
    let address = match "127.0.0.1:8422".parse() {
        Ok(address) => address,
        Err(_) => return false,
    };
    TcpStream::connect_timeout(&address, Duration::from_millis(300)).is_ok()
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

fn ensure_engine() {
    if port_open() {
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
        return;
    };

    let mut command = Command::new(newtond);
    command.current_dir(&root);
    // Prefer the CUDA build, then Vulkan, then CPU, so the engine status
    // names the real accelerator.
    let llama_dir = root.join("tools").join("llama.cpp");
    let cuda = llama_dir.join("b12977-cuda-12.4").join("llama-server.exe");
    let vulkan = llama_dir.join("b12977-vulkan").join("llama-server.exe");
    let cpu = llama_dir.join("b12977").join("llama-server.exe");
    let builds = [
        (cuda, Some("--llama-cuda")),
        (vulkan, Some("--llama-vulkan")),
        (cpu, None),
    ];
    if let Some((program, flag)) = builds.iter().find(|(program, _)| program.is_file()) {
        command.arg("--llama-server").arg(program);
        if let Some(flag) = flag {
            command.arg(flag);
        }
        // Vulkan sees the Intel iGPU and the RTX. Pin the RTX so a device
        // order change cannot move the model onto the slow iGPU.
        if *flag == Some("--llama-vulkan") {
            if let Some(device) = nvidia_vulkan_device(program) {
                command.arg("--llama-device").arg(device);
            }
        }
    } else {
        command.arg("--mock");
    }
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        command.creation_flags(CREATE_NO_WINDOW);
    }
    if let Ok(child) = command.spawn() {
        if let Ok(mut slot) = ENGINE.lock() {
            *slot = Some(child);
        }
    }
}

fn stop_engine() {
    if let Ok(mut slot) = ENGINE.lock() {
        if let Some(mut child) = slot.take() {
            let _ = child.kill();
            let _ = child.wait();
        }
    }
}

fn main() {
    ensure_engine();
    tauri::Builder::default()
        .on_window_event(|event| {
            if let tauri::WindowEvent::Destroyed = event.event() {
                stop_engine();
            }
        })
        .run(tauri::generate_context!())
        .expect("error running Newton");
}
