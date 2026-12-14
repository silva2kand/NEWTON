use std::fmt;
use std::str::FromStr;

use newton_core::{HardwareInfo, ModelRequirements};
use serde::{Deserialize, Serialize};

use crate::gguf::GgufInfo;
use crate::store::ModelRecord;

const MIB: u64 = 1024 * 1024;
const GIB: u64 = 1024 * MIB;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Profile {
    Performance,
    Balanced,
    Capacity,
}

impl Profile {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Performance => "performance",
            Self::Balanced => "balanced",
            Self::Capacity => "capacity",
        }
    }
}

impl Default for Profile {
    fn default() -> Self {
        Self::Balanced
    }
}

impl fmt::Display for Profile {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for Profile {
    type Err = String;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value.to_ascii_lowercase().as_str() {
            "performance" => Ok(Self::Performance),
            "balanced" => Ok(Self::Balanced),
            "capacity" => Ok(Self::Capacity),
            other => Err(format!(
                "unknown profile '{other}'; use performance, balanced or capacity"
            )),
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct Recommendation {
    pub profile: Profile,
    pub gpu_layers: u32,
    pub context_length: u32,
    pub threads: u32,
    pub kv_cache_bytes: u64,
    pub estimated_total_bytes: u64,
    pub vram_budget_bytes: u64,
    pub fits_vram: bool,
    pub fits_ram: bool,
    pub reasons: Vec<String>,
}

/// One token of f16 K and V cache from GGUF metadata. This is the value the
/// draft claim uses; it is never trusted from the request.
pub fn estimate_kv_per_token_bytes_from_info(info: &GgufInfo) -> u64 {
    let layers = u64::from(info.block_count.unwrap_or(0).min(1024).max(1));
    let heads = info.head_count.unwrap_or(32).max(1);
    let embedding = info.embedding_length.unwrap_or(4096).max(1);
    let kv_heads = info.head_count_kv.unwrap_or(heads).max(1);
    let default_head_dim = (embedding / heads).max(1);
    let key_dim = info.key_length.unwrap_or(default_head_dim).max(1);
    let value_dim = info.value_length.unwrap_or(default_head_dim).max(1);

    layers
        .saturating_mul(u64::from(kv_heads))
        .saturating_mul(u64::from(key_dim) + u64::from(value_dim))
        .saturating_mul(2)
}

/// Strict draft KV cost. Every declared field must be present. A missing
/// field is unknown, not zero. The caller must reject the draft.
pub fn draft_kv_per_token_bytes_from_info(info: &GgufInfo) -> Option<u64> {
    let layers = u64::from(info.block_count?);
    let heads = u64::from(info.head_count?);
    let embedding = u64::from(info.embedding_length?);
    let kv_heads = u64::from(info.head_count_kv?);
    if info.context_length.is_none() || layers == 0 || heads == 0 || embedding == 0 || kv_heads == 0
    {
        return None;
    }
    let default_head_dim = (embedding / heads) as u32;
    let key_dim = u64::from(info.key_length.unwrap_or(default_head_dim));
    let value_dim = u64::from(info.value_length.unwrap_or(default_head_dim));
    if key_dim == 0 || value_dim == 0 {
        return None;
    }
    let bytes = layers
        .saturating_mul(kv_heads)
        .saturating_mul(key_dim.saturating_add(value_dim))
        .saturating_mul(2);
    (bytes > 0).then_some(bytes)
}

pub fn estimate_kv_bytes_from_info(info: &GgufInfo, context_length: u32) -> u64 {
    estimate_kv_per_token_bytes_from_info(info)
        .saturating_mul(u64::from(context_length.max(512)))
}

/// Estimate a load configuration. It is a recommendation, not a guarantee:
/// the desktop UI must show it and let the user override every value.
pub fn estimate_kv_bytes(model: &ModelRecord, context_length: u32) -> u64 {
    let layers = u64::from(model.block_count.unwrap_or(0).min(1024).max(1));
    let heads = model.head_count.unwrap_or(32).max(1);
    let embedding = model.embedding_length.unwrap_or(4096).max(1);
    let kv_heads = model.head_count_kv.unwrap_or(heads).max(1);
    let default_head_dim = (embedding / heads).max(1);
    let key_dim = model.key_length.unwrap_or(default_head_dim).max(1);
    let value_dim = model.value_length.unwrap_or(default_head_dim).max(1);

    // K and V tensors, f16 (2 bytes) by default.
    layers
        .saturating_mul(u64::from(kv_heads))
        .saturating_mul(u64::from(key_dim) + u64::from(value_dim))
        .saturating_mul(u64::from(context_length.max(512)))
        .saturating_mul(2)
}

pub fn target_context(model: &ModelRecord, profile: Profile) -> u32 {
    let model_context = model.context_length.unwrap_or(4096).max(512);
    match profile {
        // 65,536, not a smaller magic number: agent loops carry tens of
        // thousands of tokens of system prompt, and the scheduler derives
        // what memory actually holds from here — reducing the context or,
        // when the load allows it and the backend declares it, keeping the
        // full context on a q8_0 KV cache. The plan and its warnings always
        // record that trade.
        Profile::Performance => model_context.min(65_536),
        Profile::Balanced => model_context.min(8192),
        Profile::Capacity => model_context.min(4096),
    }
    .max(512)
}

pub fn requirements(model: &ModelRecord, profile: Profile) -> ModelRequirements {
    let context_tokens = target_context(model, profile);
    // The fit input is the whole artifact across verified shards, never
    // the imported file's own size: a two-shard Qwen4 pack is 24.4 GB, and
    // a fit computed against shard 1's 13.0 GB undercounts by the sibling.
    // Rows written before the field fall back to `size_bytes`.
    let weights_bytes = model.total_artifact_bytes.unwrap_or(model.size_bytes);
    ModelRequirements {
        weights_bytes,
        kv_cache_bytes: estimate_kv_bytes(model, context_tokens),
        context_tokens,
        total_layers: model.block_count.unwrap_or(0),
        needs_vision: false,
        needs_audio: false,
    }
}

pub fn recommend(
    model: &ModelRecord,
    hardware: &HardwareInfo,
    profile: Profile,
) -> Recommendation {
    let layers = model.block_count.unwrap_or(0).min(1024);
    let layer_count = u64::from(layers.max(1));
    let model_context = model.context_length.unwrap_or(4096).max(512);
    let context_length = target_context(model, profile);
    let kv_cache_bytes = estimate_kv_bytes(model, context_length);

    let backend_overhead = (model.size_bytes / 20).max(256 * MIB);
    let safety_margin = 512 * MIB;
    let estimated_total_bytes = model
        .size_bytes
        .saturating_add(kv_cache_bytes)
        .saturating_add(backend_overhead)
        .saturating_add(safety_margin);

    let vram_bytes: u64 = hardware
        .gpus
        .iter()
        .filter_map(|gpu| gpu.usable_vram_bytes())
        .sum();
    let vram_budget_bytes = vram_bytes.saturating_mul(9) / 10;

    let mut reasons = Vec::new();
    let mut gpu_layers = 0u32;
    let fits_vram = vram_budget_bytes > 0 && estimated_total_bytes <= vram_budget_bytes;

    if vram_budget_bytes > 0 {
        if fits_vram {
            gpu_layers = layers;
            reasons.push(format!(
                "the full model, KV cache and overhead fit in {:.1} GiB of usable VRAM",
                gib(vram_budget_bytes)
            ));
        } else {
            let reserve = match profile {
                Profile::Performance => 512 * MIB,
                Profile::Balanced => GIB,
                Profile::Capacity => 2 * GIB,
            };
            let usable = vram_budget_bytes.saturating_sub(reserve);
            let cost_per_layer = (model.size_bytes / layer_count)
                .saturating_add(kv_cache_bytes / layer_count)
                .max(1);
            if profile != Profile::Capacity {
                gpu_layers = (usable / cost_per_layer).min(u64::from(layers)) as u32;
                reasons.push(format!(
                    "the full model does not fit; {gpu_layers} of {layers} layers fit after a {:.1} GiB reserve",
                    gib(reserve)
                ));
            } else {
                reasons.push(
                    "capacity profile keeps all layers in RAM because full VRAM residency is not possible"
                        .to_string(),
                );
            }
        }
    } else {
        reasons.push("no GPU memory size was reported; using CPU".to_string());
    }

    let fits_ram = if hardware.memory.available_bytes > 0 {
        estimated_total_bytes <= hardware.memory.available_bytes
    } else {
        estimated_total_bytes <= hardware.memory.total_bytes
    };
    if !fits_ram {
        reasons.push(
            "WARNING: the estimate exceeds available RAM; loading may fail or swap heavily"
                .to_string(),
        );
    }

    reasons.push(format!(
        "{profile} profile: context {context_length} of model maximum {model_context}, KV cache {:.2} GiB, total requirement {:.2} GiB",
        gib(kv_cache_bytes),
        gib(estimated_total_bytes)
    ));
    reasons.push(
        "KV cache assumes f16 K and V tensors; reduce context or use a quantized KV cache if memory is tight"
            .to_string(),
    );

    let physical_cores = hardware.cpu.physical_cores.max(1);
    let threads = physical_cores.min(32) as u32;

    Recommendation {
        profile,
        gpu_layers,
        context_length,
        threads,
        kv_cache_bytes,
        estimated_total_bytes,
        vram_budget_bytes,
        fits_vram,
        fits_ram,
        reasons,
    }
}

fn gib(bytes: u64) -> f64 {
    bytes as f64 / GIB as f64
}

#[cfg(test)]
mod tests {
    use super::*;
    use newton_core::{Accelerator, CpuInfo, GpuInfo, GpuVendor, MemoryInfo};
    use newton_core::ModelFormat;

    fn model() -> ModelRecord {
        ModelRecord {
            id: 1,
            path: "model.gguf".into(),
            name: "test".into(),
            format: ModelFormat::Gguf,
            architecture: Some("llama".into()),
            parameter_count: Some(8_000_000_000),
            ple_params: None,
            latent_width: None,
            shared_expert: None,
            per_layer_input_width: None,
            total_artifact_bytes: None,
            quantization: Some("Q4_K_M".into()),
            context_length: Some(8192),
            block_count: Some(32),
            embedding_length: Some(4096),
            head_count: Some(32),
            head_count_kv: Some(8),
            key_length: None,
            value_length: None,
            size_bytes: 4 * GIB,
            license: None,
            imported_at: 0,
            sha256: String::new(),
            expert_count: None,
            expert_used_count: None,
            moe_layer_count: None,
            expert_bytes_min: None,
            expert_bytes_max: None,
            tokenizer: None,
            tokenizer_warnings: Vec::new(),
            archived: false,
        }
    }

    fn hardware(vram: Option<u64>) -> HardwareInfo {
        HardwareInfo {
            cpu: CpuInfo {
                brand: "test".into(),
                logical_cores: 16,
                physical_cores: 8,
                arch: "x86_64".into(),
            },
            memory: MemoryInfo {
                total_bytes: 32 * GIB,
                available_bytes: 24 * GIB,
            },
            gpus: vram
                .map(|bytes| GpuInfo {
                    vendor: GpuVendor::Nvidia,
                    name: "test gpu".into(),
                    vram_total_bytes: Some(bytes),
                    vram_free_bytes: Some(bytes),
                    driver: None,
                    accelerators: vec![Accelerator::Cuda],
                })
                .into_iter()
                .collect(),
            disks: vec![],
            os: "test".into(),
        }
    }

    #[test]
    fn computes_kv_cache() {
        let result = recommend(&model(), &hardware(Some(12 * GIB)), Profile::Balanced);
        // 32 layers * 8 KV heads * (128 + 128) * 8192 tokens * 2 bytes = 1 GiB
        assert_eq!(result.kv_cache_bytes, GIB);
        assert_eq!(result.context_length, 8192);
        assert_eq!(result.gpu_layers, 32);
        assert!(result.fits_vram);
        assert_eq!(result.threads, 8);
    }

    #[test]
    fn no_gpu_means_cpu_only() {
        let result = recommend(&model(), &hardware(None), Profile::Balanced);
        assert_eq!(result.gpu_layers, 0);
        assert!(!result.fits_vram);
        assert!(result.fits_ram);
    }

    #[test]
    fn ple_params_does_not_double_count_weights_bytes() {
        // The Qwen4 artifact's file size includes the PLE shard (the PLE
        // tensor lives in shard 2), so the fit sum uses `size_bytes` once
        // and `ple_params` stays documentation for the row. A fit
        // arithmetic that added the PLE count on top would refuse a model
        // that actually fits -- the wrong-by-inflation twin of the
        // wrong-by-omission it replaces.
        let gib = 1024 * 1024 * 1024;
        let mut model = model();
        model.size_bytes = 18 * gib;
        model.ple_params = Some(7 * gib);

        let requirements = requirements(&model, Profile::Balanced);
        assert_eq!(
            requirements.weights_bytes, 18 * gib,
            "the fit sum carries the artifact size once, PLE included"
        );

        // The verdict is computed against 18 GiB, not 25: the same model
        // with no PLE field gets the identical recommendation.
        let without_ple = {
            let mut without = model.clone();
            without.ple_params = None;
            without
        };
        let with = recommend(&model, &hardware(Some(24 * gib)), Profile::Balanced);
        let without = recommend(&without_ple, &hardware(Some(24 * gib)), Profile::Balanced);
        assert_eq!(
            with.gpu_layers, without.gpu_layers,
            "ple_params is documentation, not a term in the fit sum"
        );
    }

    #[test]
    fn capacity_profile_uses_small_context() {
        let result = recommend(&model(), &hardware(Some(12 * GIB)), Profile::Capacity);
        assert_eq!(result.context_length, 4096);
    }
    #[test]
    fn performance_profile_stops_at_65536_not_at_the_old_ceiling() {
        let mut model = ModelRecord {
            id: 1,
            path: String::new(),
            name: "big".into(),
            format: ModelFormat::Gguf,
            architecture: None,
            parameter_count: None,
            ple_params: None,
            latent_width: None,
            shared_expert: None,
            per_layer_input_width: None,
            total_artifact_bytes: None,
            quantization: None,
            context_length: Some(524_288),
            block_count: None,
            embedding_length: None,
            head_count: None,
            head_count_kv: None,
            key_length: None,
            value_length: None,
            size_bytes: 1,
            license: None,
            imported_at: 0,
            sha256: String::new(),
            expert_count: None,
            expert_used_count: None,
            moe_layer_count: None,
            expert_bytes_min: None,
            expert_bytes_max: None,
            tokenizer: None,
            tokenizer_warnings: Vec::new(),
            archived: false,
        };
        assert_eq!(target_context(&model, Profile::Performance), 65_536);
        // A model that declares less keeps its own ceiling.
        model.context_length = Some(8_192);
        assert_eq!(target_context(&model, Profile::Performance), 8_192);
    }

}
