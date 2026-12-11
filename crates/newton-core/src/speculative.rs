//! Speculative decoding contracts.
//!
//! These types are separate from [`crate::PlacementPlan`] and from the MoE
//! expert-cache plan. A draft model is a second verified artifact with its own
//! claim, its own process and its own telemetry. It is never part of
//! `expert_cache_bytes`.

use serde::{Deserialize, Serialize};

use crate::tokenizer::TokenizerIdentity;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AcceptancePolicy {
    #[default]
    Greedy,
    Sampling,
    BackendManaged,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SpeculativePlan {
    pub enabled: bool,
    #[serde(default)]
    pub draft_artifact_id: Option<String>,
    #[serde(default)]
    pub draft_artifact_sha256: Option<String>,
    #[serde(default)]
    pub draft_variant_id: Option<String>,
    #[serde(default)]
    pub draft_tokenizer_identity: Option<TokenizerIdentity>,
    pub draft_ngl: u32,
    pub draft_ctx: u32,
    pub max_draft_tokens: u32,
    pub acceptance_policy: AcceptancePolicy,
    /// False by default. Newton never turns speculative decoding off silently;
    /// a fallback must be explicit and recorded.
    #[serde(default)]
    pub fallback_allowed: bool,
}

impl SpeculativePlan {
    pub fn disabled() -> Self {
        Self {
            enabled: false,
            draft_artifact_id: None,
            draft_artifact_sha256: None,
            draft_variant_id: None,
            draft_tokenizer_identity: None,
            draft_ngl: 0,
            draft_ctx: 0,
            max_draft_tokens: 0,
            acceptance_policy: AcceptancePolicy::default(),
            fallback_allowed: false,
        }
    }
}

/// Draft counters reported by a backend. Every field is optional: an unknown
/// value is `None`, never zero.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct SpeculativeTelemetry {
    #[serde(default)]
    pub draft_tokens: Option<u64>,
    #[serde(default)]
    pub draft_accepted: Option<u64>,
    #[serde(default)]
    pub draft_rejected: Option<u64>,
    /// Derived from `draft_accepted / draft_tokens`. Never trusted from the
    /// backend and never written as zero for an unknown value.
    #[serde(default)]
    pub draft_acceptance_rate: Option<f32>,
    #[serde(default)]
    pub draft_tier_vram_bytes: Option<u64>,
    #[serde(default)]
    pub draft_tier_ram_bytes: Option<u64>,
    #[serde(default)]
    pub draft_tier_ssd_bytes: Option<u64>,
}

impl SpeculativeTelemetry {
    /// Fill `draft_acceptance_rate` from the counters. A missing count or a
    /// zero draft count leaves the rate as `None`.
    pub fn with_derived_rate(mut self) -> Self {
        self.draft_acceptance_rate = match (self.draft_tokens, self.draft_accepted) {
            (Some(tokens), Some(accepted)) if tokens > 0 => {
                Some(accepted as f32 / tokens as f32)
            }
            _ => None,
        };
        self
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plan_round_trips_with_none_fields_preserved() {
        let plan = SpeculativePlan {
            enabled: true,
            draft_artifact_id: Some("sha256:abc".into()),
            draft_artifact_sha256: Some("abc".into()),
            draft_variant_id: None,
            draft_tokenizer_identity: None,
            draft_ngl: 32,
            draft_ctx: 4096,
            max_draft_tokens: 4,
            acceptance_policy: AcceptancePolicy::Sampling,
            fallback_allowed: false,
        };
        let json = serde_json::to_string(&plan).unwrap();
        let back: SpeculativePlan = serde_json::from_str(&json).unwrap();
        assert_eq!(back, plan);
        assert!(back.draft_variant_id.is_none());
        assert!(back.draft_tokenizer_identity.is_none());
    }

    #[test]
    fn telemetry_round_trips_with_none_fields_preserved() {
        let telemetry = SpeculativeTelemetry {
            draft_tokens: Some(100),
            draft_accepted: Some(70),
            draft_rejected: None,
            draft_acceptance_rate: None,
            draft_tier_vram_bytes: Some(1024),
            draft_tier_ram_bytes: None,
            draft_tier_ssd_bytes: None,
        };
        let json = serde_json::to_string(&telemetry).unwrap();
        let back: SpeculativeTelemetry = serde_json::from_str(&json).unwrap();
        assert_eq!(back, telemetry);
        assert!(back.draft_rejected.is_none());
        assert!(back.draft_acceptance_rate.is_none());
        assert!(back.draft_tier_ram_bytes.is_none());
    }

    #[test]
    fn acceptance_rate_is_derived_from_counters() {
        let telemetry = SpeculativeTelemetry {
            draft_tokens: Some(200),
            draft_accepted: Some(150),
            ..Default::default()
        }
        .with_derived_rate();
        let rate = telemetry.draft_acceptance_rate.unwrap();
        assert!((rate - 0.75).abs() < f32::EPSILON);
    }

    #[test]
    fn unknown_or_empty_counters_leave_the_rate_none() {
        let unknown = SpeculativeTelemetry {
            draft_tokens: Some(10),
            ..Default::default()
        }
        .with_derived_rate();
        assert!(unknown.draft_acceptance_rate.is_none());

        let empty = SpeculativeTelemetry {
            draft_tokens: Some(0),
            draft_accepted: Some(0),
            ..Default::default()
        }
        .with_derived_rate();
        assert!(empty.draft_acceptance_rate.is_none());
    }

    #[test]
    fn disabled_plan_has_no_draft_and_no_fallback() {
        let plan = SpeculativePlan::disabled();
        assert!(!plan.enabled);
        assert!(!plan.fallback_allowed);
        assert!(plan.draft_artifact_id.is_none());
    }
}
