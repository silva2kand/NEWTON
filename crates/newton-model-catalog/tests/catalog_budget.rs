use newton_model_catalog::{
    BudgetErrorKind, CapabilityProfile, CatalogEntry, CatalogFile, SpeculativeStatus, StoreBudget,
    StoreStatus, METADATA_BYTES_BASE, METADATA_BYTES_PER_FILE,
};

fn entry(files: usize) -> CatalogEntry {
    CatalogEntry {
        catalog_id: "hf:test/qwen".into(),
        logical_model: "qwen".into(),
        repo_id: "test/qwen".into(),
        revision: "main".into(),
        superseded_revision: None,
        last_modified: "2026-12-10T00:00:00Z".into(),
        license: Some("apache-2.0".into()),
        file_list: (0..files)
            .map(|index| CatalogFile {
                filename: format!("shard-{index}.gguf"),
                size_bytes: 100,
                sha256: None,
                is_gguf: true,
            })
            .collect(),
        estimated_weight_bytes: 100,
        fit_verdict: newton_model_catalog::FitVerdict::Clean,
        large_candidate_warning: None,
        gguf_header: None,
        tokenizer_identity: None,
        speculative_compatible: SpeculativeStatus::Unknown,
        capability_profile: CapabilityProfile::default(),
        store_status: StoreStatus::CatalogOnly,
    }
}

#[test]
fn over_budget_add_is_typed_and_does_not_evict() {
    // Three files cost 512 + 3 * 256 = 1280 metadata bytes.
    let budget = StoreBudget::new(1000);
    let incoming = entry(3);
    assert_eq!(incoming.added_bytes(), 1280);
    let error = budget.can_add(&incoming).unwrap_err();
    assert_eq!(error.kind, BudgetErrorKind::OverBudget);
    assert_eq!(error.needed_bytes, 1280);
    assert_eq!(error.free_bytes, 1000);
    assert_eq!(budget.used_bytes, 0, "a refused add must not spend");
    assert!(
        error.suggested_eviction.is_some(),
        "the error must say what to evict"
    );
}

#[test]
fn metadata_bytes_grow_per_file() {
    assert_eq!(entry(0).added_bytes(), METADATA_BYTES_BASE);
    assert_eq!(entry(2).added_bytes(), METADATA_BYTES_BASE + 2 * METADATA_BYTES_PER_FILE);
    // Weights never enter the catalog cap.
    assert_eq!(entry(1).added_bytes(), 768);
}

#[test]
fn add_after_capacity_is_refused() {
    let budget = StoreBudget::with_usage(1000, 900);
    let incoming = entry(1); // 768 > 100 free
    let error = budget.can_add(&incoming).unwrap_err();
    assert_eq!(error.kind, BudgetErrorKind::OverBudget);
    assert_eq!(budget.used_bytes, 900);
}
