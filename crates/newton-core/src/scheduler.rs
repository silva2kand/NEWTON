use serde::{Deserialize, Serialize};
use std::fmt;

use crate::backend::KvCacheType;
use crate::capabilities::BackendCapabilities;
use crate::claims::{CombinedClaim, DraftClaim, StreamingClaim};
use crate::hardware::HardwareInfo;

pub const MIB: u64 = 1024 * 1024;

/// A point-in-time view used for planning. Utilization values are 0 when the
/// platform probe does not provide them; they must not be treated as measured.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct HardwareSnapshot {
    pub ram_total: u64,
    pub ram_available: u64,
    pub vram_total: u64,
    pub vram_free: u64,
    pub gpu_util: f32,
    pub cpu_util: f32,
    pub ssd_read_mbps: Option<f32>,
    pub uma: bool,
    pub cpu_physical_cores: usize,
    pub cpu_logical_cores: usize,
}

impl HardwareSnapshot {
    pub fn from_hardware(info: &HardwareInfo) -> Self {
        Self {
            ram_total: info.memory.total_bytes,
            ram_available: info.memory.available_bytes,
            vram_total: info.gpus.iter().filter_map(|gpu| gpu.vram_total_bytes).sum(),
            vram_free: info
                .gpus
                .iter()
                .filter_map(|gpu| gpu.usable_vram_bytes())
                .sum(),
            gpu_util: 0.0,
            cpu_util: 0.0,
            ssd_read_mbps: None,
            uma: false,
            cpu_physical_cores: info.cpu.physical_cores,
            cpu_logical_cores: info.cpu.logical_cores,
        }
    }
}

/// What a model needs before any placement decision is made.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModelRequirements {
    pub weights_bytes: u64,
    pub kv_cache_bytes: u64,
    pub context_tokens: u32,
    pub total_layers: u32,
    pub needs_vision: bool,
    pub needs_audio: bool,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ResourceClaim {
    /// Total VRAM claim, including `expert_cache_bytes` when reserved.
    pub vram_bytes: u64,
    pub ram_bytes: u64,
    /// Part of `vram_bytes` reserved for an enforceable expert cache. It is
    /// zero for an advisory or disabled plan.
    #[serde(default)]
    pub expert_cache_bytes: u64,
}

impl ResourceClaim {
    pub fn total(&self) -> u64 {
        self.vram_bytes.saturating_add(self.ram_bytes)
    }
}

/// How a backend routes MoE expert weights. `Direct` keeps the default path,
/// `Mmap` file-backs the expert tensors, and `PleDirect` requires the
/// backend's `ple_routing` capability — a request naming it against a backend
/// that does not declare the capability is rejected at admission, never
/// downgraded to a quieter policy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExpertRoutingPolicy {
    Direct,
    Mmap,
    PleDirect,
}

/// Cold KV tiers the backend moves itself. `Auto` means the backend decides
/// what to spill and reports it in the resource delta; `kv_on_ssd_bytes`
/// stays zero because Newton never plans a live cache onto SSD itself.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum KvOffload {
    Auto,
}

/// The placement switches a load may request. Admission checks each one
/// against the backend's declared capabilities and rejects a request the
/// backend cannot honor; nothing is downgraded silently.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PlacementRequest {
    pub expert_routing: Option<ExpertRoutingPolicy>,
    pub kv_offload: Option<KvOffload>,
    /// The smallest context the caller can use. A chat-driven load names the
    /// prompt's own size, so the fit check rejects with
    /// `context_exceeds_memory` instead of planning a context that cannot
    /// hold the prompt. `None` leaves the reduction floor at the scheduler's
    /// minimum.
    pub required_context_tokens: Option<u32>,
}

/// The decision the scheduler produces. The backend still has to validate and
/// apply it. Newton never assumes that a plan was honored.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PlacementPlan {
    pub backend: String,
    pub model_id: i64,
    /// Registry variant that selected the exact artifact, if any.
    #[serde(default)]
    pub variant_id: Option<String>,
    pub profile_id: Option<String>,
    pub gpu_layers: u32,
    pub total_layers: u32,
    pub context_tokens: u32,
    pub threads: u32,
    pub mmap: bool,
    pub managed_memory: bool,
    pub speculative_decoding: bool,
    pub kv_cache_bytes: u64,
    /// KV bytes this plan expects in host RAM under `kv_offload`. The rest of
    /// `kv_cache_bytes` stays in VRAM. Zero until a backend that declared
    /// `kv_offload` reports or plans the split; Newton never invents one.
    #[serde(default)]
    pub kv_host_bytes: u64,
    /// The KV cache format this plan was built for. F16 unless the context
    /// only fit quantized and the load allowed the trade.
    #[serde(default)]
    pub kv_cache_type: KvCacheType,
    /// Must stay zero for an active KV cache. SSD is for weights and archives,
    /// not for a live KV cache.
    pub kv_on_ssd_bytes: u64,
    pub claim: ResourceClaim,
    /// Draft model claim. Separate from `claim.expert_cache_bytes`. Expert
    /// eviction must not be able to touch these bytes.
    #[serde(default)]
    pub draft_claim: Option<DraftClaim>,
    /// SSD streaming slot. `None` when the load does not stream.
    #[serde(default)]
    pub streaming_claim: Option<StreamingClaim>,
    /// Expert-weight routing the load asked for. `None` keeps the backend's
    /// default path.
    #[serde(default)]
    pub expert_routing: Option<ExpertRoutingPolicy>,
    /// Cold KV offload the load asked for. `None` keeps everything resident
    /// by Newton's own accounting.
    #[serde(default)]
    pub kv_offload: Option<KvOffload>,
    pub warnings: Vec<String>,
}

impl PlacementPlan {
    pub fn fits(&self, claim: ResourceClaim) -> bool {
        self.total_vram_bytes() <= claim.vram_bytes && self.total_ram_bytes() <= claim.ram_bytes
    }

    /// Target plus draft VRAM. Draft bytes are never part of
    /// `claim.expert_cache_bytes`.
    pub fn total_vram_bytes(&self) -> u64 {
        self.claim.vram_bytes.saturating_add(
            self.draft_claim
                .map(|draft| draft.vram_bytes)
                .unwrap_or(0),
        )
    }

    /// The KV bytes this plan keeps in VRAM: the cache minus the host split.
    pub fn kv_vram_bytes(&self) -> u64 {
        self.kv_cache_bytes.saturating_sub(self.kv_host_bytes)
    }

    /// Target plus draft RAM.
    pub fn total_ram_bytes(&self) -> u64 {
        self.claim.ram_bytes.saturating_add(
            self.draft_claim
                .map(|draft| draft.ram_bytes)
                .unwrap_or(0),
        )
    }

    /// Stable label for plan-outcome learning. It uses only placement fields,
    /// so the same decision gets the same signature across runs.
    pub fn signature(&self) -> String {
        format!(
            "{}:model{}:layers{}/{}:ctx{}:mmap{}:threads{}",
            self.backend,
            self.model_id,
            self.gpu_layers,
            self.total_layers,
            self.context_tokens,
            self.mmap,
            self.threads
        )
    }
}

/// Add the whole old combined claim back to the available bytes for a swap.
/// `DraftClaim.vram_bytes` already includes its KV cache, so do not add
/// `kv_cache_bytes` again. The streaming slot has no byte claim.
pub fn available_with_released(
    available: &ResourceClaim,
    old: &CombinedClaim,
) -> ResourceClaim {
    let mut out = *available;
    out.vram_bytes = out.vram_bytes.saturating_add(old.target.vram_bytes);
    out.ram_bytes = out.ram_bytes.saturating_add(old.target.ram_bytes);
    out.expert_cache_bytes = out
        .expert_cache_bytes
        .saturating_add(old.target.expert_cache_bytes);
    if let Some(draft) = old.draft {
        out.vram_bytes = out.vram_bytes.saturating_add(draft.vram_bytes);
        out.ram_bytes = out.ram_bytes.saturating_add(draft.ram_bytes);
    }
    out
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Reservation {
    pub id: String,
    pub plan: PlacementPlan,
    pub created_at: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReservationSummary {
    pub id: String,
    pub backend: String,
    pub model_id: i64,
    #[serde(default)]
    pub variant_id: Option<String>,
    pub profile_id: Option<String>,
    pub gpu_layers: u32,
    pub total_layers: u32,
    pub context_tokens: u32,
    pub claim: ResourceClaim,
    #[serde(default)]
    pub draft_claim: Option<DraftClaim>,
    #[serde(default)]
    pub streaming_claim: Option<StreamingClaim>,
    pub created_at: u64,
}

impl From<&Reservation> for ReservationSummary {
    fn from(reservation: &Reservation) -> Self {
        Self {
            id: reservation.id.clone(),
            backend: reservation.plan.backend.clone(),
            model_id: reservation.plan.model_id,
            variant_id: reservation.plan.variant_id.clone(),
            profile_id: reservation.plan.profile_id.clone(),
            gpu_layers: reservation.plan.gpu_layers,
            total_layers: reservation.plan.total_layers,
            context_tokens: reservation.plan.context_tokens,
            claim: reservation.plan.claim,
            draft_claim: reservation.plan.draft_claim,
            streaming_claim: reservation.plan.streaming_claim,
            created_at: reservation.created_at,
        }
    }
}

#[derive(Debug, Clone)]
pub struct BackendCandidate {
    pub name: String,
    pub capabilities: BackendCapabilities,
}

#[derive(Debug, Clone)]
pub struct ScheduleRequest {
    pub model_id: i64,
    pub variant_id: Option<String>,
    pub profile_id: Option<String>,
    pub requirements: ModelRequirements,
    pub backend: BackendCandidate,
    /// Expert-weight routing the load asked for. Checked against the
    /// backend's capabilities before any plan is built.
    pub expert_routing: Option<ExpertRoutingPolicy>,
    /// Cold KV offload the load asked for. Checked against the backend's
    /// capabilities before any plan is built.
    pub kv_offload: Option<KvOffload>,
    /// The load accepts a q8_0 KV cache when the f16 plan would have to
    /// reduce the context to fit. The scheduler still requires the backend
    /// to declare `kv_quant_q8_0`, and the plan and its warnings record the
    /// choice; answers may differ slightly and that is never silent.
    pub kv_quant_allowed: bool,
    /// The smallest context the caller can actually use. A chat-driven load
    /// names the prompt's own size: a plan below it cannot hold the prompt,
    /// so the fit check rejects with `context_exceeds_memory` instead of
    /// silently planning a context that would overflow on the first turn.
    /// `None` leaves the reduction floor at the scheduler's own minimum.
    pub required_context_tokens: Option<u32>,
}

/// The arithmetic behind a memory-driven admission rejection. Every field
/// is what the decision saw, so a client can act without re-deriving it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VramFit {
    /// Weights + KV at the context the rejection is about, plus overhead.
    pub required_bytes: u64,
    /// What the ledger would have spent: free VRAM at admission, minus
    /// headroom, minus what Newton already reserved.
    pub available_bytes: u64,
    /// The raw free-VRAM reading the admission probe took.
    pub free_vram_bytes: u64,
    pub weights_bytes: u64,
    /// KV bytes at `context_tokens`.
    pub kv_bytes: u64,
    pub headroom_bytes: u64,
    /// The context the rejection is about: the requested context for
    /// `insufficient_vram`, the required (prompt-driven) context for
    /// `context_exceeds_memory`.
    pub context_tokens: u32,
    /// The largest context the same placement could hold. Below
    /// `context_tokens` for `context_exceeds_memory`; equal to it for
    /// `insufficient_vram`.
    pub largest_fitting_tokens: u32,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ScheduleError {
    UnsupportedCapability(String),
    InvalidPlacement(String),
    InsufficientVram { required: u64, available: u64 },
    /// Weights and KV cannot be held even at the smallest usable context.
    /// Admission-only: nothing was reserved and nothing was loaded.
    VramFitExceeded(VramFit),
    /// The context is the driver: a smaller context would fit, but the
    /// caller's required context would not. Admission-only.
    ContextExceedsMemory(VramFit),
    InsufficientRam { required: u64, available: u64 },
    InsufficientResources {
        required: ResourceClaim,
        available: ResourceClaim,
    },
    Internal(String),
}

impl fmt::Display for ScheduleError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnsupportedCapability(message) => {
                write!(f, "backend cannot place the model: {message}")
            }
            Self::InvalidPlacement(message) => write!(f, "invalid placement: {message}"),
            Self::InsufficientVram {
                required,
                available,
            } => write!(
                f,
                "not enough free VRAM: need {} MiB, have {} MiB",
                required / MIB,
                available / MIB
            ),
            Self::VramFitExceeded(fit) => write!(
                f,
                "not enough free VRAM at admission: the model needs {} MiB for weights and a {}-token KV cache, {} MiB is available",
                fit.required_bytes / MIB,
                fit.context_tokens,
                fit.available_bytes / MIB
            ),
            Self::ContextExceedsMemory(fit) => write!(
                f,
                "the required {}-token context does not fit the {} MiB available; the largest context memory holds is {} tokens",
                fit.context_tokens,
                fit.available_bytes / MIB,
                fit.largest_fitting_tokens
            ),
            Self::InsufficientRam {
                required,
                available,
            } => write!(
                f,
                "not enough free RAM: need {} MiB, have {} MiB",
                required / MIB,
                available / MIB
            ),
            Self::InsufficientResources {
                required,
                available,
            } => write!(
                f,
                "reservation does not fit: need {} MiB VRAM / {} MiB RAM, have {} MiB / {} MiB",
                required.vram_bytes / MIB,
                required.ram_bytes / MIB,
                available.vram_bytes / MIB,
                available.ram_bytes / MIB
            ),
            Self::Internal(message) => write!(f, "scheduler error: {message}"),
        }
    }
}

impl std::error::Error for ScheduleError {}

/// Admission-controlled planning. `plan` is a proposal; `admit` reserves the
/// claim; `release` returns it. A backend may still fail to honor a plan, and
/// the caller must release the reservation when the load fails.
pub trait ResourceScheduler: Send + Sync {
    fn plan(
        &self,
        request: &ScheduleRequest,
        hardware: &HardwareSnapshot,
    ) -> Result<PlacementPlan, ScheduleError>;

    fn admit(
        &self,
        plan: PlacementPlan,
        hardware: &HardwareSnapshot,
    ) -> Result<Reservation, ScheduleError>;

    /// Plan as if `replace` were already released. The old model is still
    /// loaded; the caller unloads it only after admission.
    fn plan_replacing(
        &self,
        request: &ScheduleRequest,
        hardware: &HardwareSnapshot,
        replace: Option<&str>,
    ) -> Result<PlacementPlan, ScheduleError> {
        let _ = replace;
        self.plan(request, hardware)
    }

    /// Admit a plan that replaces `replace`. The old reservation stays until
    /// the caller releases it after a successful unload. A failed swap leaves
    /// both reservations in place, and the caller releases the new one.
    fn admit_replacing(
        &self,
        plan: PlacementPlan,
        replace: Option<&str>,
        hardware: &HardwareSnapshot,
    ) -> Result<Reservation, ScheduleError> {
        let _ = replace;
        self.admit(plan, hardware)
    }

    fn release(&self, reservation_id: &str);

    fn reservations(&self) -> Vec<ReservationSummary>;

    /// Memory that is still free inside the scheduler budgets. Callers use it
    /// for optional work such as an expert cache; it is not a reservation.
    fn available(&self, hardware: &HardwareSnapshot) -> ResourceClaim;

    /// Available bytes when `exclude` is treated as already released. A swap
    /// uses this so the old model does not block its own replacement.
    fn available_excluding(
        &self,
        hardware: &HardwareSnapshot,
        exclude: &str,
    ) -> ResourceClaim {
        let _ = exclude;
        self.available(hardware)
    }

    /// Add enforceable expert-cache bytes to an existing reservation. The
    /// scheduler checks headroom and updates the same reservation. It returns
    /// an error when the bytes do not fit; the caller must not send an active
    /// plan in that case.
    fn reserve_expert_cache(
        &self,
        reservation_id: &str,
        bytes: u64,
        hardware: &HardwareSnapshot,
    ) -> Result<ResourceClaim, ScheduleError>;
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hardware::{CpuInfo, GpuInfo, GpuVendor, MemoryInfo};
    use crate::{Accelerator, ModelFormat};

    fn hardware() -> HardwareInfo {
        HardwareInfo {
            cpu: CpuInfo {
                brand: "test".into(),
                logical_cores: 16,
                physical_cores: 8,
                arch: "x86_64".into(),
            },
            memory: MemoryInfo {
                total_bytes: 64 * 1024 * 1024 * 1024,
                available_bytes: 48 * 1024 * 1024 * 1024,
            },
            gpus: vec![GpuInfo {
                vendor: GpuVendor::Nvidia,
                name: "test".into(),
                vram_total_bytes: Some(16 * 1024 * 1024 * 1024),
                vram_free_bytes: Some(14 * 1024 * 1024 * 1024),
                driver: None,
                accelerators: vec![Accelerator::Cuda],
            }],
            disks: vec![],
            os: "test".into(),
        }
    }

    #[test]
    fn snapshot_uses_free_vram() {
        let snapshot = HardwareSnapshot::from_hardware(&hardware());
        assert_eq!(snapshot.vram_free, 14 * 1024 * 1024 * 1024);
        assert_eq!(snapshot.cpu_physical_cores, 8);
    }

    #[test]
    fn released_swap_claim_adds_target_and_draft_once() {
        let available = ResourceClaim {
            vram_bytes: 1000,
            ram_bytes: 2000,
            expert_cache_bytes: 0,
        };
        let old = CombinedClaim {
            target: ResourceClaim {
                vram_bytes: 400,
                ram_bytes: 300,
                expert_cache_bytes: 100,
            },
            draft: Some(DraftClaim {
                vram_bytes: 250,
                ram_bytes: 50,
                kv_cache_bytes: 100,
            }),
            streaming: Some(StreamingClaim {
                ssd_stream: true,
                slot: crate::claims::StreamSlot::Single,
            }),
        };
        let out = available_with_released(&available, &old);
        assert_eq!(out.vram_bytes, 1650, "target plus draft, KV not added twice");
        assert_eq!(out.ram_bytes, 2350);
        assert_eq!(out.expert_cache_bytes, 100);
    }

    #[test]
    fn capabilities_serialize_new_flags_with_defaults() {
        let caps: crate::BackendCapabilities =
            serde_json::from_str(r#"{"formats":["gguf"],"accelerators":["cpu"]}"#).unwrap();
        assert!(!caps.cpu_offload);
        assert!(!caps.managed_memory);
        assert!(!caps.kv_cache_control);
        assert!(!caps.moe_expert_cache_accounting);
        assert!(caps.supports_format(ModelFormat::Gguf));
    }
}
