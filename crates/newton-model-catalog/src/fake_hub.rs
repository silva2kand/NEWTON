//! Offline Hub for tests. It returns fixed pages and metadata, records every
//! call, and has no way to fetch a model body.

use std::collections::HashMap;
use std::sync::Mutex;
use std::time::Duration;

use async_trait::async_trait;

use crate::discovery::{
    CatalogHub, DiscoveryFilter, HubError, HubModel, HubModelMetadata, HubPage,
};

#[derive(Default)]
pub struct FakeHub {
    pub pages: Vec<HubPage>,
    pub metadata: HashMap<String, HubModelMetadata>,
    /// Repos whose metadata call returns a typed error.
    pub metadata_errors: HashMap<String, HubError>,
    /// Page indexes whose list call returns a typed error.
    pub list_errors: HashMap<usize, HubError>,
    pub metadata_calls: Mutex<Vec<(String, String)>>,
    /// Must stay empty: Phase 1 never reads a model body.
    pub gguf_body_calls: Mutex<Vec<String>>,
    /// Delay per call, so a test can cancel a request while the Hub is slow.
    pub delay: Option<Duration>,
}

impl FakeHub {
    pub fn new(models: Vec<HubModel>, metadata: Vec<HubModelMetadata>) -> Self {
        Self {
            pages: vec![HubPage::single(models)],
            metadata: metadata
                .into_iter()
                .map(|item| (item.repo_id.clone(), item))
                .collect(),
            ..Default::default()
        }
    }

    /// Fixed candidates with known sizes, to test the cap before any write.
    pub fn with_sizes(sizes: &[u64]) -> Self {
        let mut models = Vec::new();
        let mut metadata = Vec::new();
        for (index, size) in sizes.iter().enumerate() {
            let repo = format!("Qwen/Test-{index}-GGUF");
            models.push(HubModel {
                repo_id: repo.clone(),
                author: "Qwen".into(),
                tags: vec!["gguf".into(), "text-generation".into()],
                library: "gguf".into(),
                last_modified: "2026-12-10T00:00:00Z".into(),
            });
            metadata.push(HubModelMetadata {
                repo_id: repo,
                revision: "main".into(),
                last_modified: "2026-12-10T00:00:00Z".into(),
                license: Some("apache-2.0".into()),
                card_claims: vec!["gguf".into(), "text-generation".into()],
                gguf_header: None,
                files: vec![crate::types::CatalogFile {
                    filename: format!("qwen-test-{index}-q4_k_m.gguf"),
                    size_bytes: *size,
                    sha256: Some(format!("sha-{index}")),
                    is_gguf: true,
                }],
            });
        }
        Self::new(models, metadata)
    }

    pub fn slow(mut self, delay: Duration) -> Self {
        self.delay = Some(delay);
        self
    }

    pub fn with_metadata_error(mut self, repo_id: &str, code: &str) -> Self {
        self.metadata_errors.insert(
            repo_id.to_string(),
            HubError::new(code, "fake metadata error"),
        );
        self
    }

    pub fn with_list_error(mut self, page_index: usize, code: &str) -> Self {
        self.list_errors.insert(
            page_index,
            HubError::new(code, "fake list page error"),
        );
        self
    }

    /// Give every candidate the same parsed header.
    pub fn with_header(mut self, header: crate::types::GgufHeaderSummary) -> Self {
        for metadata in self.metadata.values_mut() {
            metadata.gguf_header = Some(header.clone());
        }
        self
    }

    pub fn with_card_claim(mut self, claim: &str) -> Self {
        for metadata in self.metadata.values_mut() {
            metadata.card_claims.push(claim.to_string());
        }
        self
    }
}

#[async_trait]
impl CatalogHub for FakeHub {
    async fn list_models(
        &self,
        filter: &DiscoveryFilter,
        page: Option<String>,
    ) -> Result<HubPage, HubError> {
        if let Some(delay) = self.delay {
            tokio::time::sleep(delay).await;
        }
        // The cursor is the next page index, as a string.
        let index = page
            .as_deref()
            .and_then(|cursor| cursor.parse::<usize>().ok())
            .unwrap_or(0);
        if let Some(error) = self.list_errors.get(&index) {
            return Err(error.clone());
        }
        let mut page = self.pages.get(index).cloned().unwrap_or_default();
        page.models = crate::discovery::filter_models(page.models, filter);
        Ok(page)
    }

    async fn model_metadata(
        &self,
        repo_id: &str,
        revision: &str,
    ) -> Result<HubModelMetadata, HubError> {
        self.metadata_calls
            .lock()
            .unwrap()
            .push((repo_id.to_string(), revision.to_string()));
        if let Some(delay) = self.delay {
            tokio::time::sleep(delay).await;
        }
        if let Some(error) = self.metadata_errors.get(repo_id) {
            return Err(error.clone());
        }
        self.metadata
            .get(repo_id)
            .cloned()
            .ok_or_else(|| HubError::new("not_found", format!("no fake metadata for {repo_id}")))
    }
}
