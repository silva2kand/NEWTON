use std::path::PathBuf;

use newton_model_catalog::{
    blob_path, CapabilityProfile, CatalogEntry, CatalogStore, SpeculativeStatus, StoreStatus,
};

fn entry(logical_model: &str) -> CatalogEntry {
    CatalogEntry {
        catalog_id: format!("hf:test/{logical_model}"),
        logical_model: logical_model.into(),
        repo_id: format!("test/{logical_model}"),
        revision: "rev1".into(),
        superseded_revision: None,
        last_modified: "2026-12-10T00:00:00Z".into(),
        license: None,
        file_list: Vec::new(),
        estimated_weight_bytes: 500,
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
fn catalog_add_never_imports_or_loads() {
    let mut store = CatalogStore::new(10_000);
    store.add(entry("qwen")).unwrap();
    let stored = store.get("hf:test/qwen").unwrap();
    assert_eq!(stored.store_status, StoreStatus::CatalogOnly);
    assert_eq!(store.budget().used_bytes, 512, "metadata bytes, not weights");
    store.remove("hf:test/qwen").unwrap();
    assert_eq!(store.budget().used_bytes, 0);
}

#[test]
fn blobs_are_content_addressed_for_hardlinks() {
    assert_eq!(
        blob_path("51fd48a1"),
        PathBuf::from("catalog").join("blobs").join("51fd48a1")
    );
    let store = CatalogStore::new(10);
    assert_eq!(store.blob_path("abc"), blob_path("abc"));
}
