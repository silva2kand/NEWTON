use serde::{Deserialize, Serialize};

/// Model file formats a backend can load.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ModelFormat {
    #[default]
    Gguf,
    SafeTensors,
}

/// Hardware targets a backend can use.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Accelerator {
    #[default]
    Cpu,
    Cuda,
    Rocm,
    Vulkan,
    Metal,
}

/// Where a backend can keep weights or KV cache.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MemoryPlacement {
    Vram,
    Ram,
    Disk,
}

/// Features a backend advertises. Newton must not assume a feature that is
/// absent here, even if another backend supports it.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct BackendCapabilities {
    #[serde(default)]
    pub formats: Vec<ModelFormat>,
    #[serde(default)]
    pub accelerators: Vec<Accelerator>,
    #[serde(default)]
    pub gpu_layer_offload: bool,
    #[serde(default)]
    pub cpu_offload: bool,
    #[serde(default)]
    pub managed_memory: bool,
    #[serde(default)]
    pub kv_cache_control: bool,
    #[serde(default)]
    pub kv_cache_placement: Vec<MemoryPlacement>,
    #[serde(default)]
    pub moe_expert_cache: bool,
    /// The backend can enforce a hard expert-cache cap. Only then may Newton
    /// put expert-cache bytes in the ledger reservation. Without this flag an
    /// active expert-cache plan is advisory and reserves zero bytes.
    #[serde(default)]
    pub moe_expert_cache_accounting: bool,
    /// The backend can apply a named refusal policy at runtime. Newton does
    /// not expose a global "refusal off" switch. Without this declaration,
    /// behaviour can only come from a different artifact variant.
    #[serde(default)]
    pub refusal_control: bool,
    #[serde(default)]
    pub speculative_decoding: bool,
    /// The backend can run the draft model in its own process. Newton then
    /// loads and stops the draft separately from the target. Default false.
    #[serde(default)]
    pub draft_model_separate_process: bool,
    #[serde(default)]
    pub vision: bool,
    #[serde(default)]
    pub audio: bool,
    #[serde(default)]
    pub embeddings: bool,
    #[serde(default)]
    pub streaming_cancellation: bool,
    #[serde(default)]
    pub mmap: bool,
    #[serde(default)]
    pub ssd_streaming: bool,
    /// True when `count_prompt_tokens` is authoritative: the backend's own
    /// tokenizer counted the prompt, and a context decision may refuse on it.
    /// False means the engine falls back to the characters-over-three
    /// estimate and must never claim an exact count. No component may claim a
    /// capability it has not declared.
    #[serde(default)]
    pub exact_token_count: bool,
    #[serde(default)]
    pub max_context_length: Option<u32>,
}

impl BackendCapabilities {
    pub fn supports_format(&self, format: ModelFormat) -> bool {
        self.formats.contains(&format)
    }

    pub fn supports_accelerator(&self, accelerator: Accelerator) -> bool {
        self.accelerators.contains(&accelerator)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn partial_capability_json_gets_defaults() {
        let caps: BackendCapabilities =
            serde_json::from_str(r#"{"formats":["gguf"],"accelerators":["cpu"]}"#).unwrap();
        assert!(caps.supports_format(ModelFormat::Gguf));
        assert!(caps.supports_accelerator(Accelerator::Cpu));
        assert!(!caps.gpu_layer_offload);
        assert!(!caps.speculative_decoding);
        assert!(!caps.draft_model_separate_process);
    }

    #[test]
    fn draft_process_flag_is_independent_of_speculative_decoding() {
        let caps: BackendCapabilities = serde_json::from_str(
            r#"{"speculative_decoding":true,"draft_model_separate_process":true}"#,
        )
        .unwrap();
        assert!(caps.speculative_decoding);
        assert!(caps.draft_model_separate_process);
    }
}
