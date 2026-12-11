//! Hub discovery. Metadata only: the trait has no method that downloads a
//! model body, so Phase 1 cannot fetch weights by accident.

use std::sync::Arc;

use async_trait::async_trait;

use crate::types::{CatalogFile, GgufHeaderSummary};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HubModel {
    pub repo_id: String,
    pub author: String,
    pub tags: Vec<String>,
    /// Hub library, for example `gguf`.
    pub library: String,
    pub last_modified: String,
}

/// One page of the Hub list. `next_cursor` lets a later run resume instead of
/// fetching every page in one request.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct HubPage {
    pub models: Vec<HubModel>,
    pub next_cursor: Option<String>,
}

impl HubPage {
    pub fn single(models: Vec<HubModel>) -> Self {
        Self {
            models,
            next_cursor: None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HubModelMetadata {
    pub repo_id: String,
    pub revision: String,
    pub last_modified: String,
    pub license: Option<String>,
    /// Hub tags and card labels, for example `tool_calling`. They stay
    /// `Declared`; they are hints, not measured facts.
    pub card_claims: Vec<String>,
    /// Present only when the source already carries a parsed header. The
    /// Phase 1 HTTP client does not read a `.gguf` body, so it stays `None`.
    pub gguf_header: Option<GgufHeaderSummary>,
    pub files: Vec<CatalogFile>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HubError {
    pub code: String,
    pub message: String,
}

impl HubError {
    pub fn new(code: &str, message: impl Into<String>) -> Self {
        Self {
            code: code.into(),
            message: message.into(),
        }
    }
}

impl std::fmt::Display for HubError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}: {}", self.code, self.message)
    }
}

impl std::error::Error for HubError {}

/// The one boundary to the Hub. Every discovery goes through this trait, so a
/// test can replace the network with a fake and assert exactly what was read.
#[async_trait]
pub trait CatalogHub: Send + Sync {
    async fn list_models(
        &self,
        filter: &DiscoveryFilter,
        page: Option<String>,
    ) -> Result<HubPage, HubError>;

    async fn model_metadata(
        &self,
        repo_id: &str,
        revision: &str,
    ) -> Result<HubModelMetadata, HubError>;
}

#[async_trait]
impl<T: CatalogHub + ?Sized> CatalogHub for Arc<T> {
    async fn list_models(
        &self,
        filter: &DiscoveryFilter,
        page: Option<String>,
    ) -> Result<HubPage, HubError> {
        (**self).list_models(filter, page).await
    }

    async fn model_metadata(
        &self,
        repo_id: &str,
        revision: &str,
    ) -> Result<HubModelMetadata, HubError> {
        (**self).model_metadata(repo_id, revision).await
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct DiscoveryFilter {
    /// Authors we trust. Empty means no author filter.
    pub authors: Vec<String>,
    /// Every tag must be present. Empty means no tag filter.
    pub tags: Vec<String>,
    /// Hub libraries, for example `gguf`. Empty means no library filter.
    pub libraries: Vec<String>,
}

impl DiscoveryFilter {
    pub fn new(authors: &[&str], tags: &[&str], libraries: &[&str]) -> Self {
        Self {
            authors: authors.iter().map(|value| value.to_string()).collect(),
            tags: tags.iter().map(|value| value.to_string()).collect(),
            libraries: libraries.iter().map(|value| value.to_string()).collect(),
        }
    }

    pub fn matches(&self, model: &HubModel) -> bool {
        let author_ok = self.authors.is_empty()
            || self
                .authors
                .iter()
                .any(|author| author.eq_ignore_ascii_case(&model.author));
        let library_ok = self.libraries.is_empty()
            || self
                .libraries
                .iter()
                .any(|library| library.eq_ignore_ascii_case(&model.library));
        let tags_ok = self.tags.iter().all(|tag| {
            model
                .tags
                .iter()
                .any(|model_tag| model_tag.eq_ignore_ascii_case(tag))
        });
        author_ok && library_ok && tags_ok
    }
}

/// Keep only models inside the curated filter.
pub fn filter_models(models: Vec<HubModel>, filter: &DiscoveryFilter) -> Vec<HubModel> {
    models
        .into_iter()
        .filter(|model| filter.matches(model))
        .collect()
}
