//! Local hardware detection.
//!
//! Phase 1 covers CPU and RAM on every platform and NVIDIA VRAM through
//! `nvidia-smi`. AMD ROCm, Intel and Apple GPUs are detected by later
//! backends, not guessed here.

use std::time::Duration;

use newton_core::{Accelerator, CpuInfo, DiskInfo, GpuInfo, GpuVendor, HardwareInfo, MemoryInfo};
use sysinfo::{Disks, System};
use tokio::process::Command;
use tokio::time::timeout;

pub async fn detect() -> HardwareInfo {
    let snapshot = tokio::task::spawn_blocking(system_snapshot)
        .await
        .unwrap_or_default();
    let gpus = detect_nvidia().await;

    HardwareInfo {
        cpu: snapshot.cpu,
        memory: snapshot.memory,
        gpus,
        disks: snapshot.disks,
        os: format!("{} {}", std::env::consts::OS, std::env::consts::ARCH),
    }
}

#[derive(Default)]
struct SystemSnapshot {
    cpu: CpuInfo,
    memory: MemoryInfo,
    disks: Vec<DiskInfo>,
}

fn system_snapshot() -> SystemSnapshot {
    let mut system = System::new_all();
    system.refresh_all();

    let logical_cores = system.cpus().len();
    let cpu = CpuInfo {
        brand: system
            .cpus()
            .first()
            .map(|cpu| cpu.brand().trim().to_string())
            .unwrap_or_default(),
        logical_cores,
        physical_cores: system.physical_core_count().unwrap_or(logical_cores),
        arch: std::env::consts::ARCH.to_string(),
    };

    let memory = MemoryInfo {
        total_bytes: system.total_memory(),
        available_bytes: system.available_memory(),
    };

    let disks = Disks::new_with_refreshed_list()
        .iter()
        .map(|disk| {
            let mount = disk.mount_point().to_string_lossy().to_string();
            DiskInfo {
                name: mount.clone(),
                mount_point: mount,
                total_bytes: disk.total_space(),
                available_bytes: disk.available_space(),
                removable: disk.is_removable(),
                likely_ssd: None,
            }
        })
        .collect();

    SystemSnapshot { cpu, memory, disks }
}

async fn detect_nvidia() -> Vec<GpuInfo> {
    let output = run_with_timeout(
        "nvidia-smi",
        &[
            "--query-gpu=name,memory.total,memory.free,driver_version",
            "--format=csv,noheader,nounits",
        ],
        Duration::from_secs(4),
    )
    .await;

    output
        .as_deref()
        .map(parse_nvidia_smi)
        .unwrap_or_default()
}

async fn run_with_timeout(program: &str, args: &[&str], wait: Duration) -> Option<String> {
    let mut command = Command::new(program);
    command.args(args);
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        command.as_std_mut().creation_flags(0x0800_0000);
    }

    match timeout(wait, command.output()).await {
        Ok(Ok(output)) if output.status.success() => {
            Some(String::from_utf8_lossy(&output.stdout).to_string())
        }
        Ok(Ok(output)) => {
            tracing::debug!(
                program,
                status = ?output.status.code(),
                "hardware probe returned a failure status"
            );
            None
        }
        Ok(Err(err)) => {
            tracing::debug!(program, error = %err, "hardware probe is not available");
            None
        }
        Err(_) => {
            tracing::debug!(program, "hardware probe timed out");
            None
        }
    }
}

fn parse_nvidia_smi(text: &str) -> Vec<GpuInfo> {
    text.lines()
        .filter_map(|line| {
            let parts: Vec<&str> = line.split(',').map(str::trim).collect();
            if parts.len() < 4 {
                return None;
            }
            let name = parts[0].to_string();
            if name.is_empty() {
                return None;
            }
            let total_mib = parts[1].parse::<f64>().ok();
            let free_mib = parts[2].parse::<f64>().ok();
            let driver = if parts[3].is_empty() {
                None
            } else {
                Some(parts[3].to_string())
            };
            Some(GpuInfo {
                vendor: GpuVendor::Nvidia,
                name,
                vram_total_bytes: total_mib.map(mib_to_bytes),
                vram_free_bytes: free_mib.map(mib_to_bytes),
                driver,
                accelerators: vec![Accelerator::Cuda, Accelerator::Vulkan],
            })
        })
        .collect()
}

fn mib_to_bytes(mib: f64) -> u64 {
    (mib * 1024.0 * 1024.0) as u64
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_nvidia_smi_csv() {
        let gpus = parse_nvidia_smi(
            "NVIDIA GeForce RTX 4070, 12282, 11000, 566.36\nNVIDIA RTX A4000, 16376, 9000, 566.36\n",
        );
        assert_eq!(gpus.len(), 2);
        assert_eq!(gpus[0].name, "NVIDIA GeForce RTX 4070");
        assert_eq!(gpus[0].vram_total_bytes, Some(12_282 * 1024 * 1024));
        assert_eq!(
            gpus[0].accelerators,
            vec![Accelerator::Cuda, Accelerator::Vulkan]
        );
        assert_eq!(gpus[1].driver.as_deref(), Some("566.36"));
    }

    #[test]
    fn ignores_short_lines() {
        assert!(parse_nvidia_smi("no gpu here\n").is_empty());
    }
}
