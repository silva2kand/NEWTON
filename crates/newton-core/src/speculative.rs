//! Speculative decoding contracts.
//!
//! These types are separate from [`crate::PlacementPlan`] and from the MoE
//! expert-cache plan. A draft model is a second verified artifact with its own
//! claim, its own process and its own telemetry. It is never part of
//! `expert_cache_bytes`.

use serde::{Deserialize, Serialize};

use crate::capabilities::BackendCapabilities;
use crate::tokenizer::TokenizerIdentity;

/// Where speculation comes from when a run records `spec_source`. `BackendMtp`
/// is multi-token prediction inside the target model itself: no second
/// artifact, no second tokenizer identity, and no second claim.
/// `BackendDflash2` is a drafter artifact the serving engine runs in-process
/// (llama.cpp `--spec-type draft-dflash2`): one artifact, verified like any
/// other, and its losslessness is a measurement, never the advert.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SpecSource {
    BackendMtp,
    BackendDflash2,
}

impl SpecSource {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::BackendMtp => "backend_mtp",
            Self::BackendDflash2 => "backend_dflash2",
        }
    }
}

/// What the requester wants from speculative decoding, as three states. A
/// boolean cannot express the difference between "I require no drafting"
/// (reproducibility, determinism) and "I do not care" (the default) -- and on
/// an engine whose drafting cannot be turned off, the difference is the
/// difference between a load and a typed refusal.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SpeculativeIntent {
    /// Explicit: the user requires no drafting. Honored only when the backend
    /// declares it can disable its own speculation; otherwise admission
    /// refuses with `spec_disabled_not_honored` instead of drafting silently.
    Disabled,
    /// The default: whatever the backend does is fine, and the row records
    /// what the engine actually chose.
    #[default]
    DontCare,
    /// Explicit: the user wants drafting.
    Enabled,
}

impl SpeculativeIntent {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Disabled => "disabled",
            Self::DontCare => "dont_care",
            Self::Enabled => "enabled",
        }
    }
}

/// Why admission refused a speculative plan. Typed, so an agent can branch.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SpeculativeReject {
    /// `spec_disabled_not_honored` or `spec_not_supported`.
    pub kind: &'static str,
    pub message: String,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AcceptancePolicy {
    #[default]
    Greedy,
    Sampling,
    BackendManaged,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct SpeculativePlan {
    /// What the requester wants. `DontCare` is the default: the backend's own
    /// behavior is fine and the row records what it chose. `Disabled` is an
    /// explicit demand that admission enforces against
    /// `spec_disabled_honored`. `Enabled` is an explicit request.
    #[serde(default)]
    pub intent: SpeculativeIntent,
    #[serde(default)]
    pub draft_artifact_id: Option<String>,
    #[serde(default)]
    pub draft_artifact_sha256: Option<String>,
    #[serde(default)]
    pub draft_variant_id: Option<String>,
    #[serde(default)]
    pub draft_tokenizer_identity: Option<TokenizerIdentity>,
    #[serde(default)]
    pub draft_ngl: u32,
    #[serde(default)]
    pub draft_ctx: u32,
    #[serde(default)]
    pub max_draft_tokens: u32,
    #[serde(default)]
    pub acceptance_policy: AcceptancePolicy,
    /// False by default. Newton never turns speculative decoding off silently;
    /// a fallback must be explicit and recorded.
    #[serde(default)]
    pub fallback_allowed: bool,
    /// Where the speculation runs, when it does. `Some(BackendMtp)` on a
    /// dont-care plan means the backend speculates inside the target and Newton
    /// correctly loaded no draft.
    #[serde(default)]
    pub spec_source: Option<SpecSource>,
    /// Only tokens the target would have produced anyway may be accepted. The
    /// advert's claim, recorded as claimed: the row never implies a measurement
    /// the backend did not make.
    #[serde(default)]
    pub lossless_claimed: bool,
    /// True only when a baseline run and a spec-path run reproduced the same
    /// output, WITH the record of what the verification was: how many prompt
    /// tokens it covered, when, and on which engine or backend build. A bare
    /// bool is a claim without a record -- `None` is not verified.
    #[serde(default)]
    pub lossless_verified: Option<LosslessVerification>,
    /// True only when three identical greedy runs produced identical token
    /// streams on this engine. A SESSION-scoped claim, never persisted as
    /// evidence: it describes the engine process that produced the run and
    /// expires with it.
    #[serde(default)]
    pub deterministic_at_temp_zero: bool,
}

/// The record behind a `lossless_verified` claim: what was verified, when,
/// and on what build. Without it, `true` is indistinguishable between a
/// 10-token probe and a full suite, and between this engine and one that no
/// longer exists.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct LosslessVerification {
    /// Total prompt tokens the verification covered.
    pub verified_on_prompt_count: u32,
    /// Epoch seconds of the verification run.
    pub verified_at: i64,
    /// The engine or backend build the verification ran on.
    pub engine_or_backend_version: String,
}

impl<'de> Deserialize<'de> for SpeculativePlan {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        #[derive(Deserialize)]
        struct Raw {
            intent: Option<SpeculativeIntent>,
            /// The pre-intent field. `true` was unambiguous (Enabled); `false`
            /// meant "I did not turn it on", which maps to DontCare -- NOT to
            /// Disabled, or every pre-migration profile would refuse on an
            /// engine that cannot honor no-draft the first time it loads.
            enabled: Option<bool>,
            #[serde(default)]
            draft_artifact_id: Option<String>,
            #[serde(default)]
            draft_artifact_sha256: Option<String>,
            #[serde(default)]
            draft_variant_id: Option<String>,
            #[serde(default)]
            draft_tokenizer_identity: Option<TokenizerIdentity>,
            #[serde(default)]
            draft_ngl: u32,
            #[serde(default)]
            draft_ctx: u32,
            #[serde(default)]
            max_draft_tokens: u32,
            #[serde(default)]
            acceptance_policy: AcceptancePolicy,
            #[serde(default)]
            fallback_allowed: bool,
            #[serde(default)]
            spec_source: Option<SpecSource>,
            #[serde(default)]
            lossless_claimed: bool,
            #[serde(default)]
            lossless_verified: Option<LosslessVerification>,
            #[serde(default)]
            deterministic_at_temp_zero: bool,
        }
        let raw = Raw::deserialize(deserializer)?;
        let intent = raw
            .intent
            .or_else(|| {
                raw.enabled
                    .map(|enabled| if enabled { SpeculativeIntent::Enabled } else { SpeculativeIntent::DontCare })
            })
            .unwrap_or(SpeculativeIntent::DontCare);
        Ok(Self {
            intent,
            draft_artifact_id: raw.draft_artifact_id,
            draft_artifact_sha256: raw.draft_artifact_sha256,
            draft_variant_id: raw.draft_variant_id,
            draft_tokenizer_identity: raw.draft_tokenizer_identity,
            draft_ngl: raw.draft_ngl,
            draft_ctx: raw.draft_ctx,
            max_draft_tokens: raw.max_draft_tokens,
            acceptance_policy: raw.acceptance_policy,
            fallback_allowed: raw.fallback_allowed,
            spec_source: raw.spec_source,
            lossless_claimed: raw.lossless_claimed,
            lossless_verified: raw.lossless_verified,
            deterministic_at_temp_zero: raw.deterministic_at_temp_zero,
        })
    }
}

impl SpeculativePlan {
    /// The default shape: no speculation requested, whatever the backend does
    /// is fine and gets recorded.
    pub fn dont_care() -> Self {
        Self {
            intent: SpeculativeIntent::DontCare,
            draft_artifact_id: None,
            draft_artifact_sha256: None,
            draft_variant_id: None,
            draft_tokenizer_identity: None,
            draft_ngl: 0,
            draft_ctx: 0,
            max_draft_tokens: 0,
            acceptance_policy: AcceptancePolicy::default(),
            fallback_allowed: false,
            spec_source: None,
            lossless_claimed: false,
            lossless_verified: None,
            deterministic_at_temp_zero: false,
        }
    }

    /// An explicit demand for no drafting. Admission refuses this against a
    /// backend that cannot honor it, instead of drafting silently.
    pub fn disabled() -> Self {
        Self {
            intent: SpeculativeIntent::Disabled,
            ..Self::dont_care()
        }
    }

    /// The plan for backend-managed speculation: no draft artifact, no draft
    /// claim, and the source recorded so the run is auditable.
    pub fn backend_managed(source: SpecSource) -> Self {
        Self {
            intent: SpeculativeIntent::DontCare,
            draft_artifact_id: None,
            draft_artifact_sha256: None,
            draft_variant_id: None,
            draft_tokenizer_identity: None,
            draft_ngl: 0,
            draft_ctx: 0,
            max_draft_tokens: 0,
            acceptance_policy: AcceptancePolicy::default(),
            fallback_allowed: false,
            spec_source: Some(source),
            lossless_claimed: false,
            lossless_verified: None,
            deterministic_at_temp_zero: false,
        }
    }

    /// The plan a load actually carries, or the typed reason admission refused
    /// it. A backend that declares its own speculation source always wins:
    /// Newton must not load a draft artifact next to a mechanism the backend
    /// already runs inside the target. The requested draft, if any, is
    /// replaced — recorded, never silent, because the plan keeps the source
    /// and the outcome row writes it.
    pub fn resolve(
        requested: Option<Self>,
        capabilities: &BackendCapabilities,
    ) -> Result<Option<Self>, SpeculativeReject> {
        let intent = requested
            .as_ref()
            .map(|plan| plan.intent)
            .unwrap_or(SpeculativeIntent::DontCare);
        match intent {
            SpeculativeIntent::Disabled => {
                if !capabilities.spec_disabled_honored {
                    return Err(SpeculativeReject {
                        kind: "spec_disabled_not_honored",
                        message: "this backend cannot turn its own speculative decoding off; \
                                  a no-draft run is not possible on it"
                            .to_string(),
                    });
                }
                Ok(None)
            }
            SpeculativeIntent::Enabled => {
                // A request that names BackendDflash2 demands the drafter:
                // against a deployment whose build does not carry the PR,
                // refuse -- never proceed draft-less while embedded MTP
                // answers instead and the row reads as if DFlash2 ran.
                if let Some(SpecSource::BackendDflash2) =
                    requested.as_ref().and_then(|plan| plan.spec_source)
                {
                    if !capabilities.dflash2_supported {
                        return Err(SpeculativeReject {
                            kind: "dflash2_not_supported_on_deployment",
                            message: [
                                "this deployment's llama-server build does not carry the ",
                                "DFlash2 PR; set --llama-speculative-dflash2 with a build ",
                                "that does, or drop the draft",
                            ]
                            .concat()
                            .to_string(),
                        });
                    }
                }
                if capabilities.spec_source.is_none() && !capabilities.speculative_decoding {
                    return Err(SpeculativeReject {
                        kind: "spec_not_supported",
                        message: "this backend declares no speculative decoding".to_string(),
                    });
                }
                Ok(Self::normalize(requested, capabilities))
            }
            SpeculativeIntent::DontCare => Ok(Self::normalize(requested, capabilities)),
        }
    }

    fn normalize(
        requested: Option<Self>,
        capabilities: &BackendCapabilities,
    ) -> Option<Self> {
        let claimed = requested.as_ref().map(|plan| plan.lossless_claimed);
        let verified = requested.as_ref().map(|plan| plan.lossless_verified.clone());
        let deterministic = requested
            .as_ref()
            .map(|plan| plan.deterministic_at_temp_zero);
        if let Some(source) = capabilities.spec_source {
            let mut plan = Self::backend_managed(source);
            // The lossless fields change what a run claims about its answers
            // whoever runs the speculation, so the backend-managed plan keeps
            // the requested values instead of dropping them with the draft.
            plan.lossless_claimed = claimed.unwrap_or(false);
            plan.lossless_verified = verified.flatten();
            plan.deterministic_at_temp_zero = deterministic.unwrap_or(false);
            return Some(plan);
        }
        requested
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
    fn backend_declared_mtp_disables_the_draft_and_records_the_source() {
        let mut capabilities = BackendCapabilities::default();
        capabilities.spec_source = Some(SpecSource::BackendMtp);
        let requested = SpeculativePlan {
            intent: SpeculativeIntent::Enabled,
            draft_artifact_id: Some("sha256:draft".into()),
            draft_artifact_sha256: Some("draft".into()),
            draft_variant_id: None,
            draft_tokenizer_identity: None,
            draft_ngl: 32,
            draft_ctx: 4096,
            max_draft_tokens: 4,
            acceptance_policy: AcceptancePolicy::Greedy,
            fallback_allowed: false,
            spec_source: None,
            lossless_claimed: true,
            lossless_verified: None,
            deterministic_at_temp_zero: false,
        };

        let effective = SpeculativePlan::resolve(Some(requested), &capabilities).unwrap();
        assert_eq!(effective.unwrap().spec_source, Some(SpecSource::BackendMtp));

        // A plain load on the same backend still records the source, so the
        // outcome row is auditable without a draft request.
        let plain = SpeculativePlan::resolve(None, &capabilities).unwrap();
        assert_eq!(plain.unwrap().spec_source, Some(SpecSource::BackendMtp));

        // Without the declaration a dont-care plan passes through untouched;
        // Newton assumes no mechanism it has not been told about. An explicit
        // Enabled demand on the same capabilities is refused, not assumed.
        let requested = SpeculativePlan {
            draft_artifact_sha256: Some("draft".into()),
            draft_ctx: 4096,
            max_draft_tokens: 4,
            acceptance_policy: AcceptancePolicy::Greedy,
            ..SpeculativePlan::dont_care()
        };
        let passthrough =
            SpeculativePlan::resolve(Some(requested), &BackendCapabilities::default())
                .unwrap()
                .unwrap();
        assert_eq!(passthrough.intent, SpeculativeIntent::DontCare);
        let reject = SpeculativePlan::resolve(
            Some(SpeculativePlan {
                intent: SpeculativeIntent::Enabled,
                ..SpeculativePlan::dont_care()
            }),
            &BackendCapabilities::default(),
        )
        .unwrap_err();
        assert_eq!(reject.kind, "spec_not_supported");
    }

    #[test]
    fn disabled_intent_is_refused_when_the_backend_cannot_honor_it() {
        let mut capabilities = BackendCapabilities::default();
        capabilities.spec_source = Some(SpecSource::BackendMtp);
        capabilities.spec_disabled_honored = false;
        let reject = SpeculativePlan::resolve(
            Some(SpeculativePlan::disabled()),
            &capabilities,
        )
        .unwrap_err();
        assert_eq!(reject.kind, "spec_disabled_not_honored");

        // An engine that CAN turn drafting off declares it and takes the
        // request: no plan, no spec source, no draft artifact.
        let mut capabilities = BackendCapabilities::default();
        capabilities.spec_source = Some(SpecSource::BackendMtp);
        capabilities.spec_disabled_honored = true;
        let resolved = SpeculativePlan::resolve(
            Some(SpeculativePlan::disabled()),
            &capabilities,
        )
        .unwrap();
        assert_eq!(resolved, None);
    }

    #[test]
    fn migration_maps_old_spec_false_to_dontcare_not_disabled() {
        // Pre-intent JSON: `enabled: false` meant "I did not turn it on". It
        // maps to DontCare -- NOT Disabled -- so a pre-migration profile
        // loads under an engine that cannot honor no-draft instead of
        // refusing at first load like a regression.
        let old_false: SpeculativePlan = serde_json::from_str(
            r#"{"enabled": false, "draft_ngl": 0, "draft_ctx": 512,
                "max_draft_tokens": 2, "acceptance_policy": "greedy"}"#,
        )
        .unwrap();
        assert_eq!(old_false.intent, SpeculativeIntent::DontCare);

        // `enabled: true` was unambiguous: it maps to Enabled.
        let old_true: SpeculativePlan = serde_json::from_str(
            r#"{"enabled": true, "draft_ctx": 512,
                "max_draft_tokens": 2, "acceptance_policy": "greedy"}"#,
        )
        .unwrap();
        assert_eq!(old_true.intent, SpeculativeIntent::Enabled);

        // The new field wins when both are present.
        let both: SpeculativePlan =
            serde_json::from_str(r#"{"enabled": true, "intent": "dont_care"}"#).unwrap();
        assert_eq!(both.intent, SpeculativeIntent::DontCare);

        // A migrated `false` profile under strata-poly-shaped capabilities
        // loads without refusal.
        let mut capabilities = BackendCapabilities::default();
        capabilities.spec_source = Some(SpecSource::BackendMtp);
        capabilities.spec_disabled_honored = false;
        let resolved = SpeculativePlan::resolve(Some(old_false), &capabilities).unwrap();
        assert_eq!(resolved.unwrap().spec_source, Some(SpecSource::BackendMtp));
    }

    #[test]
    fn undeclared_spec_disabled_honored_defaults_to_false() {
        // Like every other capability: default false. An undeclared backend
        // must not silently accept a no-draft demand it cannot honor.
        let capabilities = BackendCapabilities::default();
        assert!(!capabilities.spec_disabled_honored);
        let reject = SpeculativePlan::resolve(
            Some(SpeculativePlan::disabled()),
            &capabilities,
        )
        .unwrap_err();
        assert_eq!(reject.kind, "spec_disabled_not_honored");
    }

    #[test]
    fn dontcare_is_the_default_and_records_whatever_the_backend_chose() {
        let mut capabilities = BackendCapabilities::default();
        capabilities.spec_source = Some(SpecSource::BackendDflash2);
        capabilities.spec_disabled_honored = false;
        // A dont-care load on strata-poly-shaped capabilities passes: the
        // refusal belongs on the explicit intent, not on the default.
        let resolved = SpeculativePlan::resolve(None, &capabilities)
            .unwrap()
            .expect("a dont-care load proceeds");
        assert_eq!(resolved.spec_source, Some(SpecSource::BackendDflash2));

        // An explicit no-draft demand on the same capabilities is refused.
        let reject = SpeculativePlan::resolve(
            Some(SpeculativePlan::disabled()),
            &capabilities,
        )
        .unwrap_err();
        assert_eq!(reject.kind, "spec_disabled_not_honored");
    }

    #[test]
    fn enabled_intent_is_refused_when_speculation_is_unsupported() {
        let reject = SpeculativePlan::resolve(
            Some(SpeculativePlan {
                intent: SpeculativeIntent::Enabled,
                ..SpeculativePlan::dont_care()
            }),
            &BackendCapabilities::default(),
        )
        .unwrap_err();
        assert_eq!(reject.kind, "spec_not_supported");
    }

    #[test]
    fn dflash2_source_round_trips() {
        let plan = SpeculativePlan::backend_managed(SpecSource::BackendDflash2);
        let json = serde_json::to_string(&plan).unwrap();
        assert!(json.contains("\"spec_source\":\"backend_dflash2\""));
        let back: SpeculativePlan = serde_json::from_str(&json).unwrap();
        assert_eq!(back.spec_source, Some(SpecSource::BackendDflash2));
    }

    #[test]
    fn plan_round_trips_with_none_fields_preserved() {
        let plan = SpeculativePlan {
            intent: SpeculativeIntent::Enabled,
            draft_artifact_id: Some("sha256:abc".into()),
            draft_artifact_sha256: Some("abc".into()),
            draft_variant_id: None,
            draft_tokenizer_identity: None,
            draft_ngl: 32,
            draft_ctx: 4096,
            max_draft_tokens: 4,
            acceptance_policy: AcceptancePolicy::Sampling,
            fallback_allowed: false,
            spec_source: None,
            lossless_claimed: false,
            lossless_verified: None,
            deterministic_at_temp_zero: false,
        };
        let json = serde_json::to_string(&plan).unwrap();
        let back: SpeculativePlan = serde_json::from_str(&json).unwrap();
        assert_eq!(back, plan);
        assert!(back.draft_variant_id.is_none());
        assert!(back.draft_tokenizer_identity.is_none());
        assert!(back.spec_source.is_none());
    }

    #[test]
    fn spec_source_round_trips_through_plan_json() {
        let plan = SpeculativePlan {
            spec_source: Some(SpecSource::BackendMtp),
            lossless_claimed: true,
            ..SpeculativePlan::backend_managed(SpecSource::BackendMtp)
        };
        let json = serde_json::to_string(&plan).unwrap();
        assert!(json.contains("\"spec_source\":\"backend_mtp\""));
        assert!(json.contains("\"lossless_claimed\":true"));
        let back: SpeculativePlan = serde_json::from_str(&json).unwrap();
        assert_eq!(back.spec_source, Some(SpecSource::BackendMtp));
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
        assert_eq!(plan.intent, SpeculativeIntent::Disabled);
        assert!(!plan.fallback_allowed);
        assert!(plan.draft_artifact_id.is_none());

        let plan = SpeculativePlan::dont_care();
        assert_eq!(plan.intent, SpeculativeIntent::DontCare);
    }
}
