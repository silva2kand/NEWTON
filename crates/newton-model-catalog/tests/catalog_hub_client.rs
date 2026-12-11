//! The real Hub client against a local stub. The stub records every path, so
//! the test can prove that no model body is ever requested.

use std::io::{Read, Write};
use std::net::TcpListener;
use std::sync::{Arc, Mutex};
use std::thread;

use newton_model_catalog::{
    add_metadata, catalog_entry_with_fit, fetch_metadata, CapabilitySource, CatalogFile,
    CatalogStore, DiscoveryFilter, HardwareSnapshot, HubHttpClient, HubModelMetadata, RunStatus,
    SkipReason, SpeculativeStatus, StoreStatus,
};

fn snapshot(free_bytes: u64) -> HardwareSnapshot {
    HardwareSnapshot {
        ram_total_bytes: free_bytes,
        ram_budget_bytes: free_bytes,
        cpu_threads: 8,
        captured_at: "2026-12-10T00:00:00Z".into(),
        ..Default::default()
    }
}

const LIST_BODY: &str = r#"[
  {
    "id": "Qwen/Test-GGUF",
    "author": "Qwen",
    "lastModified": "2026-12-10T00:00:00Z",
    "tags": ["gguf", "text-generation"],
    "library_name": "gguf"
  }
]"#;

const PAGE_ONE: &str = r#"[
  { "id": "Qwen/Page-One-GGUF", "author": "Qwen", "lastModified": "2026-12-10T00:00:00Z", "tags": ["gguf"], "library_name": "gguf" }
]"#;

const PAGE_TWO: &str = r#"[
  { "id": "Qwen/Page-Two-GGUF", "author": "Qwen", "lastModified": "2026-12-10T00:00:00Z", "tags": ["gguf"], "library_name": "gguf" }
]"#;

const DETAIL_BODY: &str = r#"{
  "id": "Qwen/Test-GGUF",
  "lastModified": "2026-12-10T00:00:00Z",
  "tags": ["gguf", "text-generation", "image-text-to-text"],
  "cardData": { "license": "apache-2.0" },
  "siblings": [
    { "rfilename": "test-q4_k_m.gguf", "size": 2100000000, "lfs": { "sha256": "abc" } },
    { "rfilename": "mmproj-f16.gguf", "size": 1000, "lfs": { "sha256": "def" } },
    { "rfilename": "README.md", "size": 2000 }
  ]
}"#;

/// A one-thread HTTP server that answers `/api/models?` and `/api/models/<id>`
/// with fixed JSON, and records the request targets.
fn stub_server() -> (String, Arc<Mutex<Vec<String>>>) {
    let listener = TcpListener::bind(("127.0.0.1", 0)).expect("bind stub");
    let address = listener.local_addr().unwrap();
    let requests = Arc::new(Mutex::new(Vec::new()));
    let log = requests.clone();
    thread::spawn(move || {
        for stream in listener.incoming().take(8).flatten() {
            let mut stream = stream;
            let mut buffer = [0u8; 4096];
            let read = stream.read(&mut buffer).unwrap_or(0);
            let text = String::from_utf8_lossy(&buffer[..read]).to_string();
            let target = text
                .lines()
                .next()
                .and_then(|line| line.split_whitespace().nth(1))
                .unwrap_or("")
                .to_string();
            log.lock().unwrap().push(target.clone());
            let body = if target.starts_with("/api/models?") {
                LIST_BODY
            } else if target.starts_with("/api/models/") {
                DETAIL_BODY
            } else {
                "{}"
            };
            let response = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                body.len(),
                body
            );
            let _ = stream.write_all(response.as_bytes());
        }
    });
    (format!("http://{address}"), requests)
}

/// Two list pages for one author. The first page carries a Link cursor.
fn paged_stub_server() -> (String, Arc<Mutex<Vec<String>>>) {
    let listener = TcpListener::bind(("127.0.0.1", 0)).expect("bind stub");
    let address = listener.local_addr().unwrap();
    let requests = Arc::new(Mutex::new(Vec::new()));
    let log = requests.clone();
    thread::spawn(move || {
        for stream in listener.incoming().take(8).flatten() {
            let mut stream = stream;
            let mut buffer = [0u8; 4096];
            let read = stream.read(&mut buffer).unwrap_or(0);
            let text = String::from_utf8_lossy(&buffer[..read]).to_string();
            let target = text
                .lines()
                .next()
                .and_then(|line| line.split_whitespace().nth(1))
                .unwrap_or("")
                .to_string();
            log.lock().unwrap().push(target.clone());
            let (body, link) = if target.starts_with("/api/models?") && target.contains("cursor=page2") {
                (PAGE_TWO.to_string(), None)
            } else if target.starts_with("/api/models?") {
                (
                    PAGE_ONE.to_string(),
                    Some(format!(
                        "<http://{address}/api/models?author=Qwen&cursor=page2>; rel=\"next\""
                    )),
                )
            } else if target.starts_with("/api/models/") {
                (DETAIL_BODY.to_string(), None)
            } else {
                ("{}".to_string(), None)
            };
            let link_header = link
                .map(|value| format!("Link: {value}\r\n"))
                .unwrap_or_default();
            let response = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n{link_header}Content-Length: {}\r\nConnection: close\r\n\r\n{}",
                body.len(),
                body
            );
            let _ = stream.write_all(response.as_bytes());
        }
    });
    (format!("http://{address}"), requests)
}

fn filter() -> DiscoveryFilter {
    DiscoveryFilter::new(&["Qwen"], &["gguf"], &["gguf"])
}

#[tokio::test]
async fn http_client_follows_the_link_cursor_to_the_next_page() {
    let (base, requests) = paged_stub_server();
    let client = HubHttpClient::with_base_url(base).unwrap();
    let fetched = fetch_metadata(&client, &filter(), None).await;

    assert_eq!(fetched.truncated_reason, None);
    let lists: Vec<String> = requests
        .lock()
        .unwrap()
        .iter()
        .filter(|path| path.starts_with("/api/models?"))
        .cloned()
        .collect();
    assert_eq!(lists.len(), 2, "the client must read the second page");
    assert!(
        lists[1].contains("cursor=page2"),
        "the second request must send the Link cursor: {:?}",
        lists[1]
    );
}

#[tokio::test]
async fn discovery_reads_metadata_only_and_maps_levels() {
    let (base, requests) = stub_server();
    let client = HubHttpClient::with_base_url(base).unwrap();
    let mut store = CatalogStore::new(10_000_000_000);
    // Fetch takes no store: the lock can stay free during every Hub call.
    let fetched = fetch_metadata(&client, &filter(), None).await;
    assert!(fetched.failed.is_empty());
    let report = add_metadata(&mut store, fetched, &snapshot(u64::MAX));

    assert_eq!(report.added, vec!["hf:Qwen/Test-GGUF".to_string()]);
    assert!(report.failed.is_empty());

    let entry = store.get("hf:Qwen/Test-GGUF").expect("entry added");
    // One artifact set: the GGUF weights. The projector and README are not
    // counted as weights, and the projector still marks vision.
    assert_eq!(entry.estimated_weight_bytes, 2_100_000_000);
    assert_eq!(entry.file_list.len(), 1);
    assert_eq!(entry.file_list[0].filename, "test-q4_k_m.gguf");
    assert_eq!(entry.license.as_deref(), Some("apache-2.0"));
    assert_eq!(entry.store_status, StoreStatus::CatalogOnly);
    assert!(entry.tokenizer_identity.is_none());
    assert_eq!(entry.speculative_compatible, SpeculativeStatus::Unknown);
    assert!(entry
        .capability_profile
        .declared
        .iter()
        .any(|claim| claim.name == "text"
            && claim.source == CapabilitySource::Declared
            && claim.confidence < 1.0));
    assert!(entry
        .capability_profile
        .derived
        .iter()
        .any(|claim| claim.name == "vision"
            && claim.source == CapabilitySource::DerivedFromMetadata));
    assert!(entry.capability_profile.measured.is_empty());

    let paths = requests.lock().unwrap().clone();
    assert_eq!(paths.len(), 2, "one list and one metadata request");
    assert!(
        paths.iter().all(|path| path.starts_with("/api/models")),
        "only JSON metadata endpoints may be called: {paths:?}"
    );
    assert!(
        paths.iter().all(|path| !path.to_ascii_lowercase().contains(".gguf")),
        "no weight file may be requested: {paths:?}"
    );
    assert!(
        paths.iter().any(|path| path.contains("author=Qwen")),
        "the curated author filter must reach the Hub: {paths:?}"
    );
}

#[test]
fn picks_the_smallest_shard_set() {
    let file = |name: &str, size: u64| CatalogFile {
        filename: name.to_string(),
        size_bytes: size,
        sha256: None,
        is_gguf: true,
    };
    let metadata = HubModelMetadata {
        repo_id: "Qwen/Big-GGUF".into(),
        revision: "main".into(),
        last_modified: String::new(),
        license: None,
        card_claims: vec!["gguf".into()],
        gguf_header: None,
        files: vec![
            file("big-q8_0-00001-of-00002.gguf", 10),
            file("big-q8_0-00002-of-00002.gguf", 10),
            file("big-q4_k_m.gguf", 5),
            file("mmproj-f16.gguf", 1),
            file("calibration-imatrix.gguf", 1),
            file("MTP/dflash-big-q4_k_m.gguf", 2),
        ],
    };
    let entry = catalog_entry_with_fit(&metadata, &snapshot(u64::MAX));
    assert_eq!(entry.file_list.len(), 1);
    assert_eq!(entry.file_list[0].filename, "big-q4_k_m.gguf");
    assert_eq!(entry.estimated_weight_bytes, 5);
    assert!(entry
        .capability_profile
        .derived
        .iter()
        .any(|claim| claim.name == "vision"));
}

#[tokio::test]
async fn catalog_metadata_cap_skips_only_the_oversized_entry() {
    let (base, _requests) = stub_server();
    let client = HubHttpClient::with_base_url(base).unwrap();
    // One row costs 768 metadata bytes; the cap leaves no room.
    let mut store = CatalogStore::new(512);
    let fetched = fetch_metadata(&client, &filter(), None).await;
    let report = add_metadata(&mut store, fetched, &snapshot(u64::MAX));

    assert!(report.added.is_empty());
    assert_eq!(report.skipped.len(), 1);
    assert_eq!(report.skipped[0].reason, SkipReason::BudgetFull);
    assert_eq!(report.status, RunStatus::Partial);
    assert!(store.list().is_empty());
    assert_eq!(store.budget().used_bytes, 0);
}

#[tokio::test]
async fn over_weight_candidate_is_recorded_with_a_verdict() {
    let (base, _requests) = stub_server();
    let client = HubHttpClient::with_base_url(base).unwrap();
    let mut store = CatalogStore::new(100 * 1024 * 1024);
    let fetched = fetch_metadata(&client, &filter(), None).await;
    let hardware = 1024 * 1024 * 1024;
    let report = add_metadata(&mut store, fetched, &snapshot(hardware));

    assert_eq!(report.added.len(), 1, "size never skips the entry");
    assert_eq!(report.status, RunStatus::Partial);
    assert_eq!(report.no_fit, 1);
    let entry = store.get("hf:Qwen/Test-GGUF").unwrap();
    assert_eq!(entry.fit_verdict, newton_model_catalog::FitVerdict::NoFit);
    assert_eq!(entry.estimated_weight_bytes, 2_100_000_000);
    assert_eq!(
        entry.large_candidate_warning.as_deref(),
        Some("catalog_large_candidate_warning")
    );
}
