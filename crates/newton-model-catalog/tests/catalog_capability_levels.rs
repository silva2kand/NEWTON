use newton_model_catalog::{
    profile_from, tokenizer_status, CapabilitySource, GgufHeaderSummary, SpeculativeStatus,
    TokenizerIdentity,
};

fn header(expert_count: Option<u32>, context_length: u32) -> GgufHeaderSummary {
    GgufHeaderSummary {
        architecture: "qwen2".into(),
        block_count: 36,
        expert_count,
        expert_used_count: None,
        head_count: 16,
        head_count_kv: 2,
        embedding_length: 2048,
        context_length,
        quant_type: "Q4_K_M".into(),
        tensor_count: 300,
        total_bytes: 2_100_000_000,
        tokenizer_hash: None,
        vocab_size: None,
    }
}

#[test]
fn card_claims_stay_declared_below_one() {
    let profile = profile_from(Some(&header(None, 32768)), &["tool_calling", "vision"]);
    assert_eq!(profile.declared.len(), 2);
    assert!(profile
        .declared
        .iter()
        .all(|claim| claim.source == CapabilitySource::Declared));
    assert!(profile
        .declared
        .iter()
        .all(|claim| claim.confidence < 1.0));
}

#[test]
fn header_fields_are_derived_and_nothing_is_measured() {
    let profile = profile_from(Some(&header(Some(8), 131_072)), &["tool_calling"]);
    assert!(profile
        .derived
        .iter()
        .any(|claim| claim.name == "moe" && claim.source == CapabilitySource::DerivedFromMetadata));
    assert!(profile
        .derived
        .iter()
        .any(|claim| claim.name == "long_context"));
    assert!(profile.measured.is_empty(), "Phase 1 measures nothing");
    assert!(
        !profile
            .derived
            .iter()
            .any(|claim| claim.name == "tool_calling"),
        "tool calling cannot come from the header"
    );
}

#[test]
fn missing_tokenizer_stays_unknown() {
    assert_eq!(tokenizer_status(None), SpeculativeStatus::Unknown);
    let identity = TokenizerIdentity {
        tokenizer_hash: "v1:2e2a".into(),
        vocab_size: 151_936,
        model_type: Some("gpt2".into()),
    };
    assert_eq!(
        tokenizer_status(Some(&identity)),
        SpeculativeStatus::Compatible
    );
}
