//! Capability levels. A card claim stays a claim. A header field is derived.
//! Nothing is measured in Phase 1.

use crate::types::{
    CapabilityClaim, CapabilityProfile, CapabilitySource, GgufHeaderSummary, SpeculativeStatus,
    TokenizerIdentity,
};

/// Card claims are hints. Confidence stays below 1.0 on purpose.
pub const CARD_CONFIDENCE: f32 = 0.5;
pub const HEADER_CONFIDENCE: f32 = 0.9;

pub fn from_card_claims(names: &[&str]) -> Vec<CapabilityClaim> {
    names
        .iter()
        .map(|name| CapabilityClaim {
            name: (*name).to_string(),
            source: CapabilitySource::Declared,
            confidence: CARD_CONFIDENCE,
        })
        .collect()
}

/// Only what the GGUF header can prove. Tool calling and vision are never
/// derived here.
pub fn derive_from_header(header: &GgufHeaderSummary) -> Vec<CapabilityClaim> {
    let mut claims = Vec::new();
    match header.expert_count {
        Some(_) => claims.push(CapabilityClaim {
            name: "moe".into(),
            source: CapabilitySource::DerivedFromMetadata,
            confidence: HEADER_CONFIDENCE,
        }),
        None => claims.push(CapabilityClaim {
            name: "dense".into(),
            source: CapabilitySource::DerivedFromMetadata,
            confidence: HEADER_CONFIDENCE,
        }),
    }
    if header.context_length >= 32_768 {
        claims.push(CapabilityClaim {
            name: "long_context".into(),
            source: CapabilitySource::DerivedFromMetadata,
            confidence: HEADER_CONFIDENCE,
        });
    }
    claims
}

pub fn profile_from(
    header: Option<&GgufHeaderSummary>,
    card_claims: &[&str],
) -> CapabilityProfile {
    CapabilityProfile {
        declared: from_card_claims(card_claims),
        derived: header.map(derive_from_header).unwrap_or_default(),
        measured: Vec::new(),
    }
}

/// A missing tokenizer identity is `Unknown`, never a guess.
pub fn tokenizer_status(identity: Option<&TokenizerIdentity>) -> SpeculativeStatus {
    match identity {
        Some(identity) if !identity.tokenizer_hash.is_empty() && identity.vocab_size > 0 => {
            SpeculativeStatus::Compatible
        }
        _ => SpeculativeStatus::Unknown,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn header(expert_count: Option<u32>) -> GgufHeaderSummary {
        GgufHeaderSummary {
            architecture: "qwen2".into(),
            block_count: 36,
            expert_count,
            expert_used_count: None,
            head_count: 16,
            head_count_kv: 2,
            embedding_length: 2048,
            context_length: 32_768,
            quant_type: "Q4_K_M".into(),
            tensor_count: 300,
            total_bytes: 2_100_000_000,
            tokenizer_hash: None,
            vocab_size: None,
        }
    }

    #[test]
    fn claims_never_mix_levels() {
        let profile = profile_from(Some(&header(None)), &["tool_calling"]);
        assert_eq!(profile.declared.len(), 1);
        assert_eq!(profile.declared[0].source, CapabilitySource::Declared);
        assert!(profile.declared[0].confidence < 1.0);
        assert!(profile
            .derived
            .iter()
            .all(|claim| claim.source == CapabilitySource::DerivedFromMetadata));
        assert!(profile.measured.is_empty());
    }

    #[test]
    fn tokenizer_identity_is_required_for_compatible() {
        assert_eq!(tokenizer_status(None), SpeculativeStatus::Unknown);
        let identity = TokenizerIdentity {
            tokenizer_hash: "v1:abc".into(),
            vocab_size: 248_320,
            model_type: Some("gpt2".into()),
        };
        assert_eq!(
            tokenizer_status(Some(&identity)),
            SpeculativeStatus::Compatible
        );
    }
}
