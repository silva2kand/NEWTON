use newton_model_catalog::{
    BudgetErrorKind, CapabilityProfile, CatalogEntry, CatalogStore, SpeculativeStatus, StoreStatus,
};

fn entry(logical_model: &str, revision: &str, bytes: u64) -> CatalogEntry {
    CatalogEntry {
        catalog_id: format!("hf:test/{logical_model}"),
        logical_model: logical_model.into(),
        repo_id: format!("test/{logical_model}"),
        revision: revision.into(),
        superseded_revision: None,
        last_modified: "2026-12-10T00:00:00Z".into(),
        license: Some("apache-2.0".into()),
        file_list: Vec::new(),
        estimated_weight_bytes: bytes,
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
fn a_new_revision_replaces_the_slot() {
    let mut store = CatalogStore::new(1_000_000);
    store.add(entry("qwen2.5-3b-instruct", "rev1", 100)).unwrap();

    let replaced = store
        .replace_logical_model("qwen2.5-3b-instruct", entry("qwen2.5-3b-instruct", "rev2", 100))
        .unwrap();

    assert_eq!(replaced.revision, "rev2");
    assert_eq!(replaced.superseded_revision.as_deref(), Some("rev1"));
    assert_eq!(store.list().len(), 1, "a slot holds one revision");
    assert_eq!(store.list()[0].revision, "rev2");
    assert_eq!(store.budget().used_bytes, 512, "one metadata row");
}

#[test]
fn another_logical_model_cannot_replace_the_slot() {
    let mut store = CatalogStore::new(1_000_000);
    store.add(entry("a", "rev1", 100)).unwrap();
    let error = store
        .replace_logical_model("missing", entry("b", "rev2", 100))
        .unwrap_err();
    assert_eq!(error.kind, BudgetErrorKind::LogicalModelMismatch);
    assert_eq!(store.list().len(), 1);
}

#[test]
fn upsert_replaces_by_catalog_id() {
    let mut store = CatalogStore::new(1_000_000);
    store.add(entry("qwen", "rev1", 100)).unwrap();
    let replaced = store.upsert(entry("qwen", "rev2", 100)).unwrap();
    assert_eq!(replaced.superseded_revision.as_deref(), Some("rev1"));
    assert_eq!(store.list().len(), 1);
}
