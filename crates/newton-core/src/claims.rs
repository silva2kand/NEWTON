//! Combined admission claims for speculative decoding and SSD streaming.
//!
//! The target claim stays the existing [`ResourceClaim`]. Draft bytes and
//! streaming slots are separate claims. **Draft bytes must never be stored in
//! `expert_cache_bytes`.** Expert eviction must not be able to touch the draft
//! model.

use serde::{Deserialize, Serialize};

use crate::scheduler::ResourceClaim;
use crate::speculative::SpeculativePlan;
use crate::tokenizer::TokenizerIdentity;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StreamSlot {
    /// The stream owns the device bandwidth.
    Single,
    /// The stream shares bandwidth with another reader.
    Shared { share_bps: u64 },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct StreamingClaim {
    pub ssd_stream: bool,
    pub slot: StreamSlot,
}

/// The draft model is VRAM-resident in v1. It is never streamed per token.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct DraftClaim {
    pub vram_bytes: u64,
    pub ram_bytes: u64,
    /// Computed from draft GGUF metadata as
    /// `draft_ctx * draft_kv_per_token_bytes`. Never trusted from a caller.
    pub kv_cache_bytes: u64,
}

/// All claims for one load. Admission must take them together: if any part
/// fails, nothing is reserved.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct CombinedClaim {
    pub target: ResourceClaim,
    #[serde(default)]
    pub draft: Option<DraftClaim>,
    #[serde(default)]
    pub streaming: Option<StreamingClaim>,
}

/// Inputs for one combined claim. The caller resolves and verifies the
/// artifacts before it calls the scheduler. The artifact tokenizer is the
/// source of truth; the model tokenizer is a mirror.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ClaimInput {
    pub target: TargetClaimInput,
    #[serde(default)]
    pub speculative: Option<SpeculativeClaimInput>,
    #[serde(default)]
    pub streaming: Option<StreamingClaim>,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct TargetClaimInput {
    /// SHA-256 of the exact target bytes that Newton verified.
    #[serde(default)]
    pub target_artifact_sha256: Option<String>,
    pub weights_bytes: u64,
    pub kv_cache_bytes: u64,
    pub total_layers: u32,
    pub gpu_layers: u32,
    pub overhead_bytes: u64,
    /// Expert-cache bytes that are already part of the target claim.
    #[serde(default)]
    pub expert_cache_bytes: u64,
    /// Artifact row identity. This is the source of truth.
    #[serde(default)]
    pub artifact_tokenizer: Option<TokenizerIdentity>,
    /// Model row mirror. A difference records `tokenizer_identity_drift`.
    #[serde(default)]
    pub model_tokenizer: Option<TokenizerIdentity>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SpeculativeClaimInput {
    pub plan: SpeculativePlan,
    /// The hash Newton verified for the draft artifact. It must equal the
    /// hash in the plan.
    #[serde(default)]
    pub draft_artifact_sha256: Option<String>,
    /// Artifact row identity for the verified draft bytes. This is the source
    /// of truth for compatibility, not the requested plan identity.
    #[serde(default)]
    pub draft_artifact_tokenizer: Option<TokenizerIdentity>,
    /// Dense draft weights.
    pub draft_weights_bytes: u64,
    /// Draft RAM bytes. Usually zero because the draft is VRAM-resident.
    pub draft_ram_bytes: u64,
    /// Computed from draft GGUF metadata, not trusted from a caller.
    pub draft_kv_per_token_bytes: u64,
    pub backend_supports_speculative: bool,
    pub backend_draft_separate_process: bool,
}

impl CombinedClaim {
    pub fn vram_bytes(&self) -> u64 {
        let draft = self.draft.map(|claim| claim.vram_bytes).unwrap_or(0);
        self.target.vram_bytes.saturating_add(draft)
    }

    pub fn ram_bytes(&self) -> u64 {
        let draft = self.draft.map(|claim| claim.ram_bytes).unwrap_or(0);
        self.target.ram_bytes.saturating_add(draft)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn draft_bytes_stay_outside_expert_cache_bytes() {
        let combined = CombinedClaim {
            target: ResourceClaim {
                vram_bytes: 8 * 1024,
                ram_bytes: 2 * 1024,
                expert_cache_bytes: 512,
            },
            draft: Some(DraftClaim {
                vram_bytes: 1024,
                ram_bytes: 256,
                kv_cache_bytes: 128,
            }),
            streaming: None,
        };
        assert_eq!(combined.target.expert_cache_bytes, 512);
        assert_eq!(combined.draft.unwrap().vram_bytes, 1024);
        assert_eq!(combined.vram_bytes(), 9 * 1024);
        assert_eq!(combined.ram_bytes(), 2 * 1024 + 256);
    }

    #[test]
    fn no_draft_claim_keeps_the_target_totals() {
        let combined = CombinedClaim {
            target: ResourceClaim {
                vram_bytes: 4096,
                ram_bytes: 1024,
                expert_cache_bytes: 0,
            },
            draft: None,
            streaming: None,
        };
        assert_eq!(combined.vram_bytes(), 4096);
        assert_eq!(combined.ram_bytes(), 1024);
    }

    #[test]
    fn claim_input_round_trips_without_a_draft() {
        let input = ClaimInput {
            target: TargetClaimInput {
                target_artifact_sha256: None,
                weights_bytes: 4096,
                kv_cache_bytes: 512,
                total_layers: 32,
                gpu_layers: 32,
                overhead_bytes: 256,
                expert_cache_bytes: 0,
                artifact_tokenizer: None,
                model_tokenizer: None,
            },
            speculative: None,
            streaming: None,
        };
        let json = serde_json::to_string(&input).unwrap();
        let back: ClaimInput = serde_json::from_str(&json).unwrap();
        assert_eq!(back, input);
        assert!(back.speculative.is_none());
    }

    #[test]
    fn streaming_claim_round_trips() {
        let claim = CombinedClaim {
            target: ResourceClaim::default(),
            draft: None,
            streaming: Some(StreamingClaim {
                ssd_stream: true,
                slot: StreamSlot::Shared { share_bps: 2_000_000_000 },
            }),
        };
        let json = serde_json::to_string(&claim).unwrap();
        let back: CombinedClaim = serde_json::from_str(&json).unwrap();
        assert_eq!(back, claim);
    }
}
