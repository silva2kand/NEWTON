use serde::{Deserialize, Serialize};

use crate::capabilities::Accelerator;

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct CpuInfo {
    pub brand: String,
    pub logical_cores: usize,
    pub physical_cores: usize,
    pub arch: String,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct MemoryInfo {
    pub total_bytes: u64,
    pub available_bytes: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GpuVendor {
    Nvidia,
    Amd,
    Apple,
    Intel,
    #[default]
    Other,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GpuInfo {
    pub vendor: GpuVendor,
    pub name: String,
    pub vram_total_bytes: Option<u64>,
    pub vram_free_bytes: Option<u64>,
    pub driver: Option<String>,
    #[serde(default)]
    pub accelerators: Vec<Accelerator>,
}

impl Default for GpuInfo {
    fn default() -> Self {
        Self {
            vendor: GpuVendor::Other,
            name: String::new(),
            vram_total_bytes: None,
            vram_free_bytes: None,
            driver: None,
            accelerators: Vec::new(),
        }
    }
}

impl GpuInfo {
    /// Free VRAM when reported, else total VRAM. None when the backend or
    /// driver does not expose a memory size.
    pub fn usable_vram_bytes(&self) -> Option<u64> {
        self.vram_free_bytes.or(self.vram_total_bytes)
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DiskInfo {
    pub name: String,
    pub mount_point: String,
    pub total_bytes: u64,
    pub available_bytes: u64,
    pub removable: bool,
    /// None means Newton could not determine the disk technology.
    pub likely_ssd: Option<bool>,
}

impl Default for DiskInfo {
    fn default() -> Self {
        Self {
            name: String::new(),
            mount_point: String::new(),
            total_bytes: 0,
            available_bytes: 0,
            removable: false,
            likely_ssd: None,
        }
    }
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct HardwareInfo {
    pub cpu: CpuInfo,
    pub memory: MemoryInfo,
    #[serde(default)]
    pub gpus: Vec<GpuInfo>,
    #[serde(default)]
    pub disks: Vec<DiskInfo>,
    pub os: String,
}

impl HardwareInfo {
    pub fn total_vram_bytes(&self) -> u64 {
        self.gpus
            .iter()
            .map(|gpu| gpu.usable_vram_bytes().unwrap_or(0))
            .sum()
    }

    /// The best accelerator Newton can use for this machine.
    pub fn best_accelerator(&self) -> Accelerator {
        let available: Vec<Accelerator> = self
            .gpus
            .iter()
            .flat_map(|gpu| gpu.accelerators.iter().copied())
            .collect();
        for candidate in [
            Accelerator::Cuda,
            Accelerator::Rocm,
            Accelerator::Metal,
            Accelerator::Vulkan,
        ] {
            if available.contains(&candidate) {
                return candidate;
            }
        }
        Accelerator::Cpu
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn picks_cuda_before_cpu() {
        let hardware = HardwareInfo {
            gpus: vec![GpuInfo {
                vendor: GpuVendor::Nvidia,
                name: "test".into(),
                vram_total_bytes: Some(8 * 1024 * 1024 * 1024),
                vram_free_bytes: Some(6 * 1024 * 1024 * 1024),
                driver: None,
                accelerators: vec![Accelerator::Cuda],
            }],
            ..Default::default()
        };
        assert_eq!(hardware.best_accelerator(), Accelerator::Cuda);
        assert_eq!(hardware.total_vram_bytes(), 6 * 1024 * 1024 * 1024);
    }
}
