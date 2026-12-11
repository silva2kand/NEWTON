//! Curated Hugging Face discovery. It reads JSON metadata only: the client
//! has no method that fetches a model body or a `.gguf` file.

use std::sync::{Arc, Mutex};
use std::time::Duration;

use async_trait::async_trait;
use serde::{Deserialize, Serialize};

use crate::capability::{derive_from_header, from_card_claims, tokenizer_status, HEADER_CONFIDENCE};
use crate::discovery::{
    filter_models, CatalogHub, DiscoveryFilter, HubError, HubModel, HubModelMetadata, HubPage,
};
use crate::store::CatalogStore;
use crate::budget::BudgetErrorKind;
use crate::types::{
    status_for_run, CapabilityClaim, CapabilitySource, CatalogEntry, CatalogFile, DiscoveryRun,
    FailedCandidate, FailureKind, FitVerdict, HardwareSnapshot, ResumeNote, RunStatus, SkipReason,
    SkippedCandidate, StoreStatus, TokenizerIdentity, TruncatedReason, FIT_BASIS_VERSION,
};

/// Authors the catalog trusts by default. A repo from anyone else is not
/// listed, even if it claims GGUF support.
pub const CURATED_AUTHORS: &[&str] = &["Qwen", "unsloth", "bartowski"];
pub const CURATED_TAGS: &[&str] = &["gguf"];
pub const CURATED_LIBRARIES: &[&str] = &["gguf"];

/// Repos requested per author. Together with the candidate cap it bounds the
/// number of network calls one discovery run can make.
const PER_AUTHOR: usize = 4;
pub const MAX_CANDIDATES: usize = 100;
const MAX_PAGES: u32 = 30;
const RUN_DEADLINE: Duration = Duration::from_secs(5 * 60);


pub fn curated_filter() -> DiscoveryFilter {
    DiscoveryFilter::new(CURATED_AUTHORS, CURATED_TAGS, CURATED_LIBRARIES)
}

/// Real client for `https://huggingface.co`. Tests point it at a local stub.
#[derive(Clone)]
pub struct HubHttpClient {
    base_url: String,
    // A blocking client owns a Tokio runtime. Build it on the first request so
    // an AppState that only serves local routes never creates that runtime.
    client: Arc<Mutex<Option<reqwest::blocking::Client>>>,
}

impl HubHttpClient {
    pub fn hugging_face() -> Result<Self, HubError> {
        Self::with_base_url("https://huggingface.co")
    }

    pub fn with_base_url(base_url: impl Into<String>) -> Result<Self, HubError> {
        Ok(Self {
            base_url: base_url.into().trim_end_matches('/').to_string(),
            client: Arc::new(Mutex::new(None)),
        })
    }

    fn client(&self) -> Result<std::sync::MutexGuard<'_, Option<reqwest::blocking::Client>>, HubError> {
        let mut guard = self
            .client
            .lock()
            .map_err(|_| HubError::new("http_client", "the Hub client lock is poisoned"))?;
        if guard.is_none() {
            let client = reqwest::blocking::Client::builder()
                .timeout(Duration::from_secs(20))
                .user_agent("newton-catalog/0.1 (metadata only)")
                .build()
                .map_err(|error| HubError::new("http_client", error.to_string()))?;
            *guard = Some(client);
        }
        Ok(guard)
    }

    /// One request, with exponential backoff on 429. The backoff stays in the
    /// blocking task, so the async runtime is never slept on.
    fn send(&self, url: &str, query: &[(&str, String)]) -> Result<reqwest::blocking::Response, HubError> {
        let client = self.client()?;
        let client = client
            .as_ref()
            .ok_or_else(|| HubError::new("http_client", "the Hub client is not ready"))?;
        let mut backoff = 1u64;
        for attempt in 0..4 {
            let response = client
                .get(url)
                .query(query)
                .send()
                .map_err(|error| HubError::new("hub_unreachable", error.to_string()))?;
            if response.status().as_u16() == 429 && attempt < 3 {
                // Phase 2: read Retry-After and show the time in the resume
                // note, not only that the run was rate-limited.
                std::thread::sleep(Duration::from_secs(backoff));
                backoff = backoff.saturating_mul(2);
                continue;
            }
            if !response.status().is_success() {
                let code = if response.status().as_u16() == 429 {
                    "rate_limited"
                } else {
                    "hub_status"
                };
                return Err(HubError::new(
                    code,
                    format!("{url} returned HTTP {}", response.status()),
                ));
            }
            return Ok(response);
        }
        Err(HubError::new("rate_limited", "the Hub kept returning HTTP 429"))
    }

    fn get_json<T: for<'de> Deserialize<'de>>(
        &self,
        url: &str,
        query: &[(&str, String)],
    ) -> Result<T, HubError> {
        self.send(url, query)?
            .json::<T>()
            .map_err(|error| HubError::new("hub_decode", error.to_string()))
    }

    fn get_json_page<T: for<'de> Deserialize<'de>>(
        &self,
        url: &str,
        query: &[(&str, String)],
    ) -> Result<(T, Option<String>), HubError> {
        let response = self.send(url, query)?;
        let next = response
            .headers()
            .get("link")
            .and_then(|value| value.to_str().ok())
            .and_then(next_cursor_from_link);
        let body = response
            .json::<T>()
            .map_err(|error| HubError::new("hub_decode", error.to_string()))?;
        Ok((body, next))
    }

    /// Blocking list. One author page per call, so the run can store a cursor
    /// and resume. The cursor is `<author index>|<Hub cursor>`.
    fn list_page(&self, filter: &DiscoveryFilter, page: Option<String>) -> Result<HubPage, HubError> {
        let authors = if filter.authors.is_empty() {
            CURATED_AUTHORS
                .iter()
                .map(|author| author.to_string())
                .collect::<Vec<_>>()
        } else {
            filter.authors.clone()
        };
        let (index, hub_cursor) = cursor_parts(page.as_deref());
        let Some(author) = authors.get(index) else {
            return Ok(HubPage::default());
        };
        let url = format!("{}/api/models", self.base_url);
        let mut query = vec![
            ("author", author.clone()),
            ("filter", "gguf".to_string()),
            // Popular repos are the ones people can actually run.
            // Latest uploads are often 1 TB quant dumps.
            ("sort", "downloads".to_string()),
            ("direction", "-1".to_string()),
            ("limit", PER_AUTHOR.to_string()),
        ];
        if let Some(cursor) = hub_cursor {
            query.push(("cursor", cursor));
        }
        let (rows, next_hub): (Vec<HfListRow>, Option<String>) = self.get_json_page(&url, &query)?;
        let mut models = Vec::new();
        for row in rows {
            let author = row
                .author
                .or_else(|| row.id.split('/').next().map(str::to_string))
                .unwrap_or_default();
            let mut tags = row.tags;
            // The Hub filter already limited this list to GGUF repos. Keep
            // the tag in sync so the curated filter does not drop a row
            // that the API matched without listing the tag.
            if !has_tag(&tags, "gguf") {
                tags.push("gguf".to_string());
            }
            let library = row.library_name.unwrap_or_else(|| {
                if has_tag(&tags, "gguf") {
                    "gguf".to_string()
                } else {
                    String::new()
                }
            });
            models.push(HubModel {
                repo_id: row.id,
                author,
                tags,
                library,
                last_modified: row.last_modified.unwrap_or_default(),
            });
        }
        let next_cursor = match next_hub {
            Some(cursor) => Some(format!("{index}|{cursor}")),
            None if index + 1 < authors.len() => Some(format!("{}|", index + 1)),
            None => None,
        };
        Ok(HubPage {
            models,
            next_cursor,
        })
    }

    fn metadata_blocking(
        &self,
        repo_id: &str,
        revision: &str,
    ) -> Result<HubModelMetadata, HubError> {
        let url = format!("{}/api/models/{}", self.base_url, repo_id.trim_matches('/'));
        let detail: HfDetail = self.get_json(
            &url,
            &[
                ("blobs", "true".to_string()),
                ("revision", revision.to_string()),
            ],
        )?;
        let files = detail
            .siblings
            .iter()
            .map(|sibling| {
                let name = sibling.rfilename.to_ascii_lowercase();
                CatalogFile {
                    filename: sibling.rfilename.clone(),
                    size_bytes: sibling
                        .size
                        .or_else(|| sibling.lfs.as_ref().and_then(|lfs| lfs.size))
                        .unwrap_or(0),
                    sha256: sibling.lfs.as_ref().and_then(|lfs| lfs.sha256.clone()),
                    is_gguf: name.ends_with(".gguf"),
                }
            })
            .collect();
        Ok(HubModelMetadata {
            repo_id: detail.id,
            revision: revision.to_string(),
            last_modified: detail.last_modified.unwrap_or_default(),
            license: license_text(detail.card_data.as_ref().and_then(|card| card.license.clone())),
            card_claims: detail.tags,
            // The HTTP client never reads a `.gguf` body.
            gguf_header: None,
            files,
        })
    }
}

#[async_trait]
impl CatalogHub for HubHttpClient {
    async fn list_models(
        &self,
        filter: &DiscoveryFilter,
        page: Option<String>,
    ) -> Result<HubPage, HubError> {
        let client = self.clone();
        let filter = filter.clone();
        tokio::task::spawn_blocking(move || client.list_page(&filter, page))
            .await
            .map_err(|error| HubError::new("hub_task", error.to_string()))?
    }

    async fn model_metadata(
        &self,
        repo_id: &str,
        revision: &str,
    ) -> Result<HubModelMetadata, HubError> {
        let client = self.clone();
        let repo_id = repo_id.to_string();
        let revision = revision.to_string();
        tokio::task::spawn_blocking(move || client.metadata_blocking(&repo_id, &revision))
            .await
            .map_err(|error| HubError::new("hub_task", error.to_string()))?
    }
}

/// Used when the HTTP client cannot be built. It keeps the route honest: the
/// failure is reported, never hidden.
pub struct UnavailableHub {
    error: HubError,
}

impl UnavailableHub {
    pub fn new(error: HubError) -> Self {
        Self { error }
    }
}

#[async_trait]
impl CatalogHub for UnavailableHub {
    async fn list_models(
        &self,
        _filter: &DiscoveryFilter,
        _page: Option<String>,
    ) -> Result<HubPage, HubError> {
        Err(self.error.clone())
    }

    async fn model_metadata(
        &self,
        _repo_id: &str,
        _revision: &str,
    ) -> Result<HubModelMetadata, HubError> {
        Err(self.error.clone())
    }
}

#[derive(Deserialize)]
struct HfListRow {
    id: String,
    #[serde(default)]
    author: Option<String>,
    #[serde(default, rename = "lastModified")]
    last_modified: Option<String>,
    #[serde(default)]
    tags: Vec<String>,
    #[serde(default, rename = "library_name")]
    library_name: Option<String>,
}

#[derive(Deserialize)]
struct HfDetail {
    id: String,
    #[serde(default, rename = "lastModified")]
    last_modified: Option<String>,
    #[serde(default)]
    tags: Vec<String>,
    #[serde(default, rename = "cardData")]
    card_data: Option<HfCard>,
    #[serde(default)]
    siblings: Vec<HfSibling>,
}

#[derive(Deserialize)]
struct HfCard {
    #[serde(default)]
    license: Option<serde_json::Value>,
}

#[derive(Deserialize)]
struct HfSibling {
    rfilename: String,
    #[serde(default)]
    size: Option<u64>,
    #[serde(default)]
    lfs: Option<HfLfs>,
}

#[derive(Deserialize)]
struct HfLfs {
    #[serde(default)]
    sha256: Option<String>,
    #[serde(default)]
    size: Option<u64>,
}

/// Pull the `cursor` value out of a `Link: <...>; rel="next"` header. The
/// value is percent-decoded, so it can be sent again as a query value.
pub fn next_cursor_from_link(link: &str) -> Option<String> {
    for part in link.split(',') {
        if !part.contains("rel=\"next\"") {
            continue;
        }
        let url = part.split('<').nth(1)?.split('>').next()?;
        let value = url.split("cursor=").nth(1)?;
        let value = value.split('&').next().unwrap_or(value);
        if !value.is_empty() {
            return Some(percent_decode(value));
        }
    }
    None
}

fn percent_decode(value: &str) -> String {
    let bytes = value.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut index = 0;
    while index < bytes.len() {
        if bytes[index] == b'%' && index + 2 < bytes.len() {
            if let (Some(high), Some(low)) = (hex_value(bytes[index + 1]), hex_value(bytes[index + 2])) {
                out.push(high * 16 + low);
                index += 3;
                continue;
            }
        }
        if bytes[index] == b'+' {
            out.push(b' ');
        } else {
            out.push(bytes[index]);
        }
        index += 1;
    }
    String::from_utf8_lossy(&out).to_string()
}

fn hex_value(byte: u8) -> Option<u8> {
    match byte {
        b'0'..=b'9' => Some(byte - b'0'),
        b'a'..=b'f' => Some(byte - b'a' + 10),
        b'A'..=b'F' => Some(byte - b'A' + 10),
        _ => None,
    }
}

fn cursor_parts(cursor: Option<&str>) -> (usize, Option<String>) {
    match cursor.and_then(|value| value.split_once('|')) {
        Some((index, rest)) => (
            index.parse().unwrap_or(0),
            (!rest.is_empty()).then(|| rest.to_string()),
        ),
        None => (0, None),
    }
}

fn has_tag(tags: &[String], wanted: &str) -> bool {
    tags.iter().any(|tag| tag.eq_ignore_ascii_case(wanted))
}

fn license_text(value: Option<serde_json::Value>) -> Option<String> {
    match value? {
        serde_json::Value::String(text) => Some(text),
        serde_json::Value::Array(items) => items
            .into_iter()
            .find_map(|item| item.as_str().map(str::to_string)),
        _ => None,
    }
}

/// Card claims we understand. A tag is a hint, never a measured fact.
fn declared_claims(tags: &[String]) -> Vec<&'static str> {
    let mut claims = Vec::new();
    if has_tag(tags, "text-generation") || has_tag(tags, "conversational") {
        claims.push("text");
    }
    if has_tag(tags, "conversational") {
        claims.push("chat");
    }
    if has_tag(tags, "function-calling")
        || has_tag(tags, "tool-calling")
        || has_tag(tags, "tool_calling")
        || has_tag(tags, "tool_use")
    {
        claims.push("tool_calling");
    }
    if has_tag(tags, "image-text-to-text") || has_tag(tags, "vision") {
        claims.push("vision");
    }
    if has_tag(tags, "audio") || has_tag(tags, "audio-text-to-text") {
        claims.push("audio");
    }
    claims
}

/// Files that live next to a model but are not a full model artifact.
const NOT_MODEL: &[&str] = &[
    "imatrix",
    "mtp",
    "dflash",
    "lora",
    "adapter",
    "embedding",
    "mmproj",
    "projector",
    "calibration",
    "vocab",
    "tokenizer",
];

fn is_companion(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    NOT_MODEL.iter().any(|part| lower.contains(part))
}

fn has_quant(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    [
        "q2_", "q3_", "q4_", "q5_", "q6_", "q8_", "iq1_", "iq2_", "iq3_", "iq4_", "f16",
        "bf16", "f32", "mxfp4",
    ]
    .iter()
    .any(|token| lower.contains(token))
}

fn prefers_q4(set: &[CatalogFile]) -> bool {
    set.iter().any(|file| {
        let name = file.filename.to_ascii_lowercase();
        name.contains("q4_k_m") || name.contains("q4_k_s") || name.contains("q4_0")
    })
}

/// `prefix-00001-of-00002.gguf` -> `prefix`. Single files have no group.
fn shard_prefix(name: &str) -> Option<String> {
    let lower = name.to_ascii_lowercase();
    let stem = lower.strip_suffix(".gguf")?;
    let marker = stem.rfind("-of-")?;
    let (prefix, index) = stem[..marker].rsplit_once('-')?;
    index.parse::<u32>().ok()?;
    Some(prefix.to_string())
}

/// One entry is one artifact set, not the whole repo. Pick the smallest GGUF
/// set (all its shards) so the catalog lists something that can fit the cap.
/// Projector companions belong to the capability profile, not the weight set.
pub fn select_artifact(files: &[CatalogFile]) -> Vec<CatalogFile> {
    let mut sets: Vec<(String, Vec<CatalogFile>)> = Vec::new();
    for file in files.iter().filter(|file| {
        file.is_gguf && !is_companion(&file.filename) && has_quant(&file.filename)
    }) {
        let key = shard_prefix(&file.filename).unwrap_or_else(|| file.filename.clone());
        match sets.iter_mut().find(|(current, _)| *current == key) {
            Some((_, set)) => set.push(file.clone()),
            None => sets.push((key, vec![file.clone()])),
        }
    }
    sets.into_iter()
        .map(|(_, mut set)| {
            set.sort_by(|left, right| left.filename.cmp(&right.filename));
            set
        })
        .min_by_key(|set| {
            let total: u64 = set.iter().map(|file| file.size_bytes).sum();
            let total = if total == 0 { u64::MAX } else { total };
            (if prefers_q4(set) { 0u8 } else { 1 }, total)
        })
        .unwrap_or_default()
}

/// The clean/marginal boundary as a percent of the budget. At or below it
/// the verdict is clean.
pub const CLEAN_MAX_PERCENT: u64 = 70;
/// The marginal/no-fit boundary as a percent of the budget. At or below it
/// the verdict is marginal; above it is no-fit.
pub const MARGINAL_MAX_PERCENT: u64 = 90;

/// The one place the three fit bands live. A zero weight has no basis, so it
/// is unknown. A zero budget with a real weight is no-fit, not unknown: the
/// caller has already established that the RAM size is known.
pub fn fit_verdict_for(weight_bytes: u64, budget_bytes: u64) -> FitVerdict {
    if weight_bytes == 0 {
        return FitVerdict::Unknown;
    }
    if budget_bytes == 0 {
        return FitVerdict::NoFit;
    }
    let weight = u128::from(weight_bytes);
    let budget = u128::from(budget_bytes);
    if weight * 100 <= budget * u128::from(CLEAN_MAX_PERCENT) {
        FitVerdict::Clean
    } else if weight * 100 <= budget * u128::from(MARGINAL_MAX_PERCENT) {
        FitVerdict::Marginal
    } else {
        FitVerdict::NoFit
    }
}

/// Build a catalog row and record the weight-fit verdict against one
/// hardware snapshot.
pub fn catalog_entry_with_fit(
    metadata: &HubModelMetadata,
    hardware: &HardwareSnapshot,
) -> CatalogEntry {
    let repo_name = metadata
        .repo_id
        .rsplit('/')
        .next()
        .unwrap_or(&metadata.repo_id);
    let re = repo_name.to_ascii_lowercase();
    let logical_model = re.trim_end_matches("-gguf").to_string();
    let selected = select_artifact(&metadata.files);
    let total_bytes: u64 = selected.iter().map(|file| file.size_bytes).sum();
    // No RAM size means the probe failed. Never call that a fit or a no-fit.
    let fit_verdict = if hardware.ram_total_bytes == 0 {
        FitVerdict::Unknown
    } else {
        fit_verdict_for(total_bytes, hardware.budget_bytes())
    };
    let card = declared_claims(&metadata.card_claims);
    let declared = from_card_claims(&card);
    let mut derived: Vec<CapabilityClaim> = metadata
        .gguf_header
        .as_ref()
        .map(derive_from_header)
        .unwrap_or_default();
    // A projector file is metadata evidence for vision. It is not a card claim.
    if metadata
        .files
        .iter()
        .any(|file| file.filename.to_ascii_lowercase().contains("mmproj"))
        && !derived.iter().any(|claim| claim.name == "vision")
    {
        derived.push(CapabilityClaim {
            name: "vision".to_string(),
            source: CapabilitySource::DerivedFromMetadata,
            confidence: HEADER_CONFIDENCE,
        });
    }
    // A tokenizer identity comes only from a header that actually carries a
    // hash. Never guess from a tensor name.
    let tokenizer_identity = metadata.gguf_header.as_ref().and_then(|header| {
        Some(TokenizerIdentity {
            tokenizer_hash: header.tokenizer_hash.clone()?,
            vocab_size: header.vocab_size.unwrap_or(0),
            model_type: Some(header.architecture.clone()),
        })
    });
    let speculative = tokenizer_status(tokenizer_identity.as_ref());
    CatalogEntry {
        catalog_id: format!("hf:{}", metadata.repo_id),
        logical_model,
        repo_id: metadata.repo_id.clone(),
        revision: metadata.revision.clone(),
        superseded_revision: None,
        last_modified: metadata.last_modified.clone(),
        license: metadata.license.clone(),
        file_list: selected,
        estimated_weight_bytes: total_bytes,
        fit_verdict,
        large_candidate_warning: (fit_verdict == FitVerdict::NoFit)
            .then(|| "catalog_large_candidate_warning".to_string()),
        gguf_header: metadata.gguf_header.clone(),
        tokenizer_identity,
        speculative_compatible: speculative,
        capability_profile: crate::types::CapabilityProfile {
            declared,
            derived,
            measured: Vec::new(),
        },
        store_status: StoreStatus::CatalogOnly,
    }
}

/// Network phase. It takes no store, so no lock can be held here.
#[derive(Debug, Clone, Default)]
pub struct FetchedMetadata {
    pub metadata: Vec<HubModelMetadata>,
    pub failed: Vec<FailedCandidate>,
    /// A list-page error. It is not a candidate.
    pub page_error: Option<FailureKind>,
    pub seen: u32,
    /// Next page to fetch. `None` means the list ended.
    pub cursor: Option<String>,
    pub truncated_reason: Option<TruncatedReason>,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize)]
pub struct DiscoverReport {
    /// Catalog ids that are now in the store.
    pub added: Vec<String>,
    /// Candidates that are not a full artifact set, or that the metadata cap
    /// refused. Size never skips.
    pub skipped: Vec<SkippedCandidate>,
    /// Candidates whose metadata could not be read.
    pub failed: Vec<FailedCandidate>,
    /// A list-page error. It is not a candidate.
    pub page_error: Option<FailureKind>,
    /// Stored entries whose weights do not fit this machine.
    pub no_fit: u32,
    /// Stored entries that fit only at 70–90% of the budget.
    pub marginal: u32,
    pub status: RunStatus,
    /// The same resume decision the run record stores.
    pub resume: ResumeNote,
    pub cursor: Option<String>,
    pub candidates_seen: u32,
    pub candidates_written: u32,
    pub truncated_reason: Option<TruncatedReason>,
}

/// Read curated metadata from every page, up to the candidate cap, the page
/// cap or the run deadline. It never downloads weights.
pub async fn fetch_metadata(
    hub: &dyn CatalogHub,
    filter: &DiscoveryFilter,
    resume: Option<String>,
) -> FetchedMetadata {
    let deadline = tokio::time::Instant::now() + RUN_DEADLINE;
    let mut fetched = FetchedMetadata::default();
    let mut cursor = resume;
    let mut pages = 0u32;
    'pages: loop {
        let page = match tokio::time::timeout_at(deadline, hub.list_models(filter, cursor.clone()))
            .await
        {
            Err(_) => {
                fetched.truncated_reason = Some(TruncatedReason::Deadline);
                break;
            }
            Ok(Err(error)) => {
                if error.code == "rate_limited" {
                    fetched.truncated_reason = Some(TruncatedReason::RateLimited);
                }
                fetched.page_error = Some(failure_kind(&error.code));
                break;
            }
            Ok(Ok(page)) => page,
        };
        pages += 1;
        for model in filter_models(page.models, filter) {
            fetched.seen += 1;
            if fetched.metadata.len() + fetched.failed.len() >= MAX_CANDIDATES {
                fetched.truncated_reason = Some(TruncatedReason::MaxCandidates);
                break 'pages;
            }
            let metadata = match tokio::time::timeout_at(
                deadline,
                hub.model_metadata(&model.repo_id, "main"),
            )
            .await
            {
                Err(_) => {
                    fetched.truncated_reason = Some(TruncatedReason::Deadline);
                    break 'pages;
                }
                Ok(Ok(metadata)) => metadata,
                Ok(Err(error)) => {
                    fetched.failed.push(FailedCandidate {
                        repo_id: model.repo_id.clone(),
                        kind: failure_kind(&error.code),
                    });
                    continue;
                }
            };
            fetched.metadata.push(metadata);
        }
        cursor = page.next_cursor;
        if cursor.is_none() {
            break;
        }
        if pages >= MAX_PAGES {
            fetched.truncated_reason = Some(TruncatedReason::MaxPages);
            break;
        }
    }
    fetched.cursor = cursor;
    fetched
}

/// Phase 1 catalogs chat models. An embedding repo has no chat template in
/// the form a chat model needs, so its files are not a chat artifact.
fn is_embedding_repo(repo_id: &str) -> bool {
    repo_id
        .rsplit('/')
        .next()
        .unwrap_or(repo_id)
        .to_ascii_lowercase()
        .contains("embedding")
}

/// Store phase. No network, no import, no load. Each candidate gets its own
/// verdict. A weight size never skips a candidate; only invalid metadata or a
/// full metadata cap does.
pub fn add_metadata(
    store: &mut CatalogStore,
    fetched: FetchedMetadata,
    hardware: &HardwareSnapshot,
) -> DiscoverReport {
    let mut report = DiscoverReport {
        added: Vec::new(),
        skipped: Vec::new(),
        failed: fetched.failed,
        page_error: fetched.page_error,
        no_fit: 0,
        marginal: 0,
        status: RunStatus::Partial,
        resume: ResumeNote::NoResumeClaim,
        cursor: fetched.cursor.clone(),
        candidates_seen: fetched.seen,
        candidates_written: 0,
        truncated_reason: fetched.truncated_reason,
    };
    let mut entries = Vec::new();
    for metadata in fetched.metadata {
        if is_embedding_repo(&metadata.repo_id) {
            report.skipped.push(SkippedCandidate {
                repo_id: metadata.repo_id,
                reason: SkipReason::EmbeddingModelNotChatCompatible,
            });
            continue;
        }
        let entry = catalog_entry_with_fit(&metadata, hardware);
        if entry.estimated_weight_bytes == 0 {
            report.skipped.push(SkippedCandidate {
                repo_id: metadata.repo_id,
                reason: SkipReason::IncompleteArtifact,
            });
            continue;
        }
        entries.push(entry);
    }

    let mut added_new = 0u32;
    let mut replaced = 0u32;
    let mut fit_unknown = 0u32;
    let mut marginal = 0u32;
    for mut entry in entries {
        match entry.fit_verdict {
            FitVerdict::NoFit => {
                entry.large_candidate_warning =
                    Some("catalog_large_candidate_warning".to_string());
                report.no_fit += 1;
            }
            FitVerdict::Marginal => marginal += 1,
            FitVerdict::Unknown => fit_unknown += 1,
            FitVerdict::Clean => {}
        }
        let repo_id = entry.repo_id.clone();
        let existed = store.get(&entry.catalog_id).is_some();
        match store.upsert(entry) {
            Ok(stored) => {
                if existed {
                    replaced += 1;
                } else {
                    added_new += 1;
                }
                report.added.push(stored.catalog_id);
            }
            Err(error) => {
                let reason = match error.kind {
                    BudgetErrorKind::OverBudget => SkipReason::BudgetFull,
                    BudgetErrorKind::LogicalModelMismatch => SkipReason::SlotConflict,
                };
                report.skipped.push(SkippedCandidate { repo_id, reason });
            }
        }
    }

    report.candidates_written = report.added.len() as u32;
    report.marginal = marginal;
    let mut run = DiscoveryRun {
        status: RunStatus::Partial,
        cursor: report.cursor.clone(),
        candidates_seen: report.candidates_seen,
        candidates_written: report.candidates_written,
        added_new,
        replaced,
        skipped: report.skipped.clone(),
        failed: report.failed.clone(),
        page_error: report.page_error,
        no_fit: report.no_fit,
        fit_unknown,
        marginal,
        truncated_reason: report.truncated_reason,
        hardware_snapshot: hardware.clone(),
        fit_basis_version: FIT_BASIS_VERSION,
    };
    run.status = status_for_run(&run);
    report.status = run.status;
    report.resume = run.resume_note();
    store.record_run(run);
    report
}

/// Map the Hub error code to the typed kind the run stores. The UI never
/// reads a message.
fn failure_kind(code: &str) -> FailureKind {
    match code {
        "hub_unreachable" => FailureKind::HubUnreachable,
        "hub_status" => FailureKind::HubStatus,
        "hub_decode" => FailureKind::Decode,
        "rate_limited" => FailureKind::RateLimited,
        _ => FailureKind::Unknown,
    }
}
