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
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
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
    /// Required when `refusal_control` is true: how the backend reads the
    /// normalized 0.0..=1.0 steering strength (a URL or a short
    /// description). Newton pins the scale as normalized and linear --
    /// 0.0 is native behaviour, 1.0 is maximum steering -- so profiles
    /// stay portable; a backend whose dial is not linear says so here and
    /// the UI surfaces it. Empty means the backend does not steer.
    #[serde(default)]
    pub refusal_control_strength_doc: String,
    #[serde(default)]
    pub speculative_decoding: bool,
    /// True when the backend can turn its own speculative decoding off (an
    /// engine flag that actually disables drafting). Default FALSE, like
    /// every other capability: no component may claim a capability it has
    /// not declared, and an undeclared adapter must not silently accept a
    /// no-draft demand it cannot honor. An engine whose flag is inert --
    /// strata-poly 0.1.66 accepts `--no-draft` and drafts anyway -- declares
    /// false, and an explicit `SpeculativeIntent::Disabled` is then refused
    /// at admission, never silently drafted.
    #[serde(default)]
    pub spec_disabled_honored: bool,
    /// True when the backend's `Finished` events carry draft counters. Without
    /// the declaration, reported counters are not telemetry: the row stays
    /// null, never zero -- a backend that does not draft must not look like
    /// one that drafted with zero counters.
    #[serde(default)]
    pub reports_draft_counters: bool,
    /// The backend can run the draft model in its own process. Newton then
    /// loads and stops the draft separately from the target. Default false.
    #[serde(default)]
    pub draft_model_separate_process: bool,
    /// The backend's configured build carries the DFlash2 PR and the deploy
    /// flag attests it. Default FALSE: an `Enabled` request naming
    /// `BackendDflash2` against a backend that does not declare this is
    /// refused at admission with `dflash2_not_supported_on_deployment` --
    /// never silently draft-less while embedded MTP answers instead.
    #[serde(default)]
    pub dflash2_supported: bool,
    /// The backend can run the draft model inside the target's own process
    /// (llama.cpp `--model-draft` with `--spec-type draft-dflash2`): one
    /// process tree, the target's force_stop covers the draft. Default
    /// false; declared only when the configured build supports the flags.
    #[serde(default)]
    pub draft_model_in_process: bool,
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
    /// True when `count_prompt_tokens` is local and cheap: the backend keeps
    /// its own tokenizer, so counting a prompt costs no round trip and the
    /// 80 percent estimate gate does not apply — Newton counts always. A
    /// round-trip backend keeps the gate.
    #[serde(default)]
    pub counts_locally: bool,
    #[serde(default)]
    pub max_context_length: Option<u32>,
    /// Speculation the backend runs inside the target model itself, such as
    /// multi-token prediction. `Some` means Newton must never load a draft
    /// artifact for this backend; the plan records the source instead.
    #[serde(default)]
    pub spec_source: Option<crate::speculative::SpecSource>,
    /// The backend reports how many prompt tokens its slot cache served.
    /// Without the declaration, a reported cache count is not telemetry: the
    /// row stays null, never zero.
    #[serde(default)]
    pub reports_prompt_cache: bool,
    /// The backend can route MoE expert weights through its PLE path on
    /// request. Without it, an `ExpertRoutingPolicy::PleDirect` request is
    /// rejected at admission, never downgraded.
    #[serde(default)]
    pub ple_routing: bool,
    /// The backend can offload cold KV tiers itself and report what it did.
    /// Without it, a `KvOffload::Auto` request is rejected at admission,
    /// never downgraded.
    #[serde(default)]
    pub kv_offload: bool,
    /// The backend can keep the KV cache as q8_0 when a context only fits
    /// quantized. The plan and its warnings always say so; the answers move
    /// slightly, and that is recorded, never assumed.
    #[serde(default)]
    pub kv_quant_q8_0: bool,
}

impl Default for BackendCapabilities {
    fn default() -> Self {
        Self {
            formats: Vec::new(),
            accelerators: Vec::new(),
            refusal_control_strength_doc: String::new(),
            gpu_layer_offload: false,
            cpu_offload: false,
            managed_memory: false,
            kv_cache_control: false,
            kv_cache_placement: Vec::new(),
            moe_expert_cache: false,
            moe_expert_cache_accounting: false,
            refusal_control: false,
            speculative_decoding: false,
            spec_disabled_honored: false,
            reports_draft_counters: false,
            draft_model_separate_process: false,
            draft_model_in_process: false,
            dflash2_supported: false,
            vision: false,
            audio: false,
            embeddings: false,
            streaming_cancellation: false,
            mmap: false,
            ssd_streaming: false,
            exact_token_count: false,
            counts_locally: false,
            max_context_length: None,
            spec_source: None,
            reports_prompt_cache: false,
            ple_routing: false,
            kv_offload: false,
            kv_quant_q8_0: false,
        }
    }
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

    #[test]
    fn placement_capability_flags_default_to_off() {
        let caps: BackendCapabilities = serde_json::from_str(r#"{}"#).unwrap();
        assert!(caps.spec_source.is_none());
        assert!(!caps.ple_routing);
        assert!(!caps.kv_offload);
    }
}
