use std::sync::atomic::{AtomicUsize, Ordering};

use async_trait::async_trait;
use newton_model_catalog::{
    fetch_metadata, filter_models, CatalogFile, CatalogHub, DiscoveryFilter, HubError, HubModel,
    HubModelMetadata, HubPage,
};

struct MockHub {
    models: Vec<HubModel>,
    list_calls: AtomicUsize,
    metadata_calls: AtomicUsize,
    body_calls: AtomicUsize,
}

impl MockHub {
    fn new(models: Vec<HubModel>) -> Self {
        Self {
            models,
            list_calls: AtomicUsize::new(0),
            metadata_calls: AtomicUsize::new(0),
            body_calls: AtomicUsize::new(0),
        }
    }
}

#[async_trait]
impl CatalogHub for MockHub {
    async fn list_models(
        &self,
        _filter: &DiscoveryFilter,
        _page: Option<String>,
    ) -> Result<HubPage, HubError> {
        self.list_calls.fetch_add(1, Ordering::SeqCst);
        Ok(HubPage::single(self.models.clone()))
    }

    async fn model_metadata(
        &self,
        repo_id: &str,
        revision: &str,
    ) -> Result<HubModelMetadata, HubError> {
        self.metadata_calls.fetch_add(1, Ordering::SeqCst);
        Ok(HubModelMetadata {
            repo_id: repo_id.into(),
            revision: revision.into(),
            last_modified: "2026-12-10T00:00:00Z".into(),
            license: Some("apache-2.0".into()),
            card_claims: vec!["gguf".into(), "text-generation".into()],
            gguf_header: None,
            files: vec![CatalogFile {
                filename: "model-q4_k_m.gguf".into(),
                size_bytes: 2_100_000_000,
                sha256: Some("abc".into()),
                is_gguf: true,
            }],
        })
    }
}

fn model(author: &str, repo: &str, tags: &[&str], library: &str) -> HubModel {
    HubModel {
        repo_id: format!("{author}/{repo}"),
        author: author.into(),
        tags: tags.iter().map(|tag| tag.to_string()).collect(),
        library: library.into(),
        last_modified: "2026-12-10T00:00:00Z".into(),
    }
}

#[test]
fn filter_keeps_only_curated_models() {
    let models = vec![
        model("Qwen", "Qwen2.5-3B-Instruct-GGUF", &["gguf"], "gguf"),
        model("someone", "random-gguf", &["gguf"], "gguf"),
        model("Qwen", "not-gguf", &["safetensors"], "transformers"),
    ];
    let filter = DiscoveryFilter::new(&["qwen"], &["GGUF"], &["gguf"]);
    let kept = filter_models(models, &filter);
    assert_eq!(kept.len(), 1);
    assert_eq!(kept[0].repo_id, "Qwen/Qwen2.5-3B-Instruct-GGUF");
}

#[tokio::test]
async fn discover_calls_metadata_once_per_candidate() {
    let models = vec![
        model("Qwen", "a", &["gguf"], "gguf"),
        model("Qwen", "b", &["gguf"], "gguf"),
        model("other", "c", &["gguf"], "gguf"),
    ];
    let mock = MockHub::new(models);
    let filter = DiscoveryFilter::new(&["qwen"], &[], &[]);
    let fetched = fetch_metadata(&mock, &filter, None).await;
    assert_eq!(fetched.metadata.len(), 2);
    assert!(fetched.failed.is_empty());
    assert_eq!(mock.list_calls.load(Ordering::SeqCst), 1);
    assert_eq!(mock.metadata_calls.load(Ordering::SeqCst), 2);
    assert_eq!(mock.body_calls.load(Ordering::SeqCst), 0, "no body is fetched");
    assert!(fetched
        .metadata
        .iter()
        .all(|metadata| metadata.files.iter().all(|f| f.size_bytes > 0)));
}
