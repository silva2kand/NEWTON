use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use async_trait::async_trait;
use axum::body::{to_bytes, Body};
use axum::http::{Request, StatusCode};
use axum::Router;
use newton_api::routes::router;
use newton_api::{AppState, HardwareProbe};
use newton_backends::BackendRegistry;
use newton_core::{HardwareInfo, MemoryInfo};
use newton_model_catalog::{
    CatalogHub, CatalogStore, DiscoveryFilter, FakeHub, GgufHeaderSummary, HubError, HubModelMetadata,
    HubPage,
};
use newton_models::ModelStore;
use tower::ServiceExt;

const GIB: u64 = 1024 * 1024 * 1024;
const MIB: u64 = 1024 * 1024;

fn header() -> GgufHeaderSummary {
    GgufHeaderSummary {
        architecture: "qwen4exp".into(),
        block_count: 48,
        expert_count: Some(256),
        expert_used_count: Some(8),
        head_count: 32,
        head_count_kv: 4,
        embedding_length: 4096,
        context_length: 131_072,
        quant_type: "Q4_K_M".into(),
        tensor_count: 512,
        total_bytes: 2 * GIB,
        tokenizer_hash: Some("v1:abc".into()),
        vocab_size: Some(248_320),
    }
}

fn db_path(tag: &str) -> PathBuf {
    let stamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = newton_test_support::test_tempdir("discover-route");
    dir.join(format!(
        "discover-route-{tag}-{}-{stamp}.db",
        std::process::id()
    ))
}

fn hardware() -> HardwareInfo {
    HardwareInfo {
        memory: MemoryInfo {
            total_bytes: 64 * GIB,
            available_bytes: 64 * GIB,
        },
        ..Default::default()
    }
}

fn fixed_probe(hw: HardwareInfo) -> HardwareProbe {
    Arc::new(move || {
        let hw = hw.clone();
        Box::pin(async move { Ok(hw) })
    })
}

fn test_app(hub: Arc<dyn CatalogHub>, tag: &str, hw: HardwareInfo) -> Arc<AppState> {
    let probe = fixed_probe(hw.clone());
    test_app_with_probe(hub, tag, hw, probe)
}

fn test_app_with_probe(
    hub: Arc<dyn CatalogHub>,
    tag: &str,
    hw: HardwareInfo,
    probe: HardwareProbe,
) -> Arc<AppState> {
    let state = AppState::new(
        hw,
        BackendRegistry::new(),
        ModelStore::open(&db_path(tag)).unwrap(),
        None,
    )
    .with_catalog_hub(hub)
    .with_hardware_probe(probe);
    *state.catalog.lock().unwrap() = CatalogStore::new(100 * MIB);
    Arc::new(state)
}

fn two_candidates() -> Arc<FakeHub> {
    Arc::new(
        FakeHub::with_sizes(&[2 * GIB, 3 * GIB])
            .with_header(header())
            .with_card_claim("tool_calling"),
    )
}

async fn get_catalog(app: &Router) -> (StatusCode, serde_json::Value) {
    let response = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/v1/newton/catalog")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    let status = response.status();
    let body = to_bytes(response.into_body(), 1024 * 1024).await.unwrap();
    (status, serde_json::from_slice(&body).unwrap_or_default())
}

async fn post_catalog_import(
    app: &Router,
    id: &str,
    path: &str,
) -> (StatusCode, serde_json::Value) {
    let response = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri(format!("/v1/newton/catalog/{id}/import"))
                .header("content-type", "application/json")
                .body(Body::from(
                    serde_json::json!({ "path": path }).to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    let status = response.status();
    let body = to_bytes(response.into_body(), 1024 * 1024).await.unwrap();
    (status, serde_json::from_slice(&body).unwrap_or_default())
}

async fn post_discover(app: &Router) -> (StatusCode, serde_json::Value) {
    let response = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/newton/catalog/discover")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    let status = response.status();
    let body = to_bytes(response.into_body(), 1024 * 1024).await.unwrap();
    (status, serde_json::from_slice(&body).unwrap_or_default())
}

#[tokio::test]
async fn discover_full_lifecycle_with_fake_hub() {
    let fake = two_candidates();
    let state = test_app(fake.clone(), "lifecycle", hardware());
    let app = router().with_state(state.clone());

    let held = state.begin_discovery().expect("test holds the slot");
    let (status, body) = post_discover(&app).await;
    assert_eq!(status, StatusCode::CONFLICT);
    assert_eq!(body["error"]["code"], "discover_in_progress");

    drop(held);
    let (status, body) = post_discover(&app).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body["report"]["added"].as_array().unwrap().len(), 2);
    assert_eq!(body["report"]["candidates_written"], 2);

    let entries = {
        let catalog = state.catalog.lock().unwrap();
        assert_eq!(catalog.list().len(), 2);
        catalog.list().to_vec()
    };
    for entry in &entries {
        assert!(entry.capability_profile.measured.is_empty());
        assert_eq!(
            entry.fit_verdict,
            newton_model_catalog::FitVerdict::Clean,
            "64 GiB is enough for 2-3 GiB"
        );
        assert!(entry.tokenizer_identity.is_some());
    }

    assert!(fake.gguf_body_calls.lock().unwrap().is_empty());
    assert_eq!(fake.metadata_calls.lock().unwrap().len(), 2);
    assert_eq!(
        state.models.list().unwrap().len(),
        0,
        "discovery must not create models rows"
    );
    assert!(state.begin_discovery().is_ok());
}

#[tokio::test]
async fn over_weight_candidate_is_written_with_a_verdict() {
    let fake = Arc::new(FakeHub::with_sizes(&[2 * GIB, 500 * GIB]));
    let state = test_app(fake, "verdict", hardware());
    let app = router().with_state(state.clone());

    let (status, body) = post_discover(&app).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body["report"]["candidates_written"], 2);
    assert_eq!(body["report"]["status"], "partial");
    assert_eq!(body["report"]["no_fit"], 1);

    let entries = state.catalog.lock().unwrap().list().to_vec();
    assert_eq!(entries.len(), 2);
    let large: Vec<_> = entries
        .iter()
        .filter(|entry| entry.fit_verdict == newton_model_catalog::FitVerdict::NoFit)
        .collect();
    assert_eq!(large.len(), 1);
    assert_eq!(
        large[0].large_candidate_warning.as_deref(),
        Some("catalog_large_candidate_warning")
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn discover_concurrent_posts_one_wins() {
    let fake = Arc::new(FakeHub::with_sizes(&[2 * GIB, 3 * GIB]).slow(Duration::from_millis(50)));
    let state = test_app(fake, "concurrent", hardware());
    let app = router().with_state(state);

    let (first, second) = tokio::join!(post_discover(&app), post_discover(&app));
    let statuses = [first.0, second.0];
    assert!(
        statuses.contains(&StatusCode::OK) && statuses.contains(&StatusCode::CONFLICT),
        "one run must win and one must be busy: {statuses:?}"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn cancelled_request_keeps_the_slot_until_the_fetch_ends() {
    let fake = Arc::new(FakeHub::with_sizes(&[2 * GIB, 3 * GIB]).slow(Duration::from_millis(400)));
    let state = test_app(fake.clone(), "cancelled", hardware());
    let app = router().with_state(state.clone());

    let request = Request::builder()
        .method("POST")
        .uri("/v1/newton/catalog/discover")
        .body(Body::empty())
        .unwrap();
    let handle = tokio::spawn(app.clone().oneshot(request));
    tokio::time::sleep(Duration::from_millis(100)).await;
    assert!(fake.metadata_calls.lock().unwrap().is_empty());
    handle.abort();

    let (status, body) = post_discover(&app).await;
    assert_eq!(status, StatusCode::CONFLICT);
    assert_eq!(body["error"]["code"], "discover_in_progress");

    tokio::time::sleep(Duration::from_millis(1500)).await;
    assert!(
        state.begin_discovery().is_ok(),
        "the slot must reopen only after the fetch ends"
    );
}

/// A Hub that panics inside the fetch task. The permit must drop on unwind.
struct PanicHub;

#[async_trait]
impl CatalogHub for PanicHub {
    async fn list_models(
        &self,
        _filter: &DiscoveryFilter,
        _page: Option<String>,
    ) -> Result<HubPage, HubError> {
        panic!("the fake Hub panics on purpose");
    }

    async fn model_metadata(
        &self,
        _repo_id: &str,
        _revision: &str,
    ) -> Result<HubModelMetadata, HubError> {
        unreachable!("list_models panics first")
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn panicking_fetch_releases_the_slot() {
    let state = test_app(Arc::new(PanicHub), "panic", hardware());
    let app = router().with_state(state.clone());

    let (status, body) = post_discover(&app).await;
    assert_eq!(status, StatusCode::INTERNAL_SERVER_ERROR);
    assert_eq!(body["error"]["code"], "internal_error");
    assert!(state.catalog.lock().unwrap().list().is_empty());
    assert!(
        state.begin_discovery().is_ok(),
        "the permit must drop when the fetch task unwinds"
    );
}

/// 32 candidates over 30 pages. Page 1 has a fit, a bad repo and an invalid
/// artifact set; the rest are fit except one invalid. The page cap leaves a
/// stored cursor, so the run can resume.
fn resume_hub() -> Arc<FakeHub> {
    let mut sizes = vec![GIB; 32];
    sizes[3] = 0;
    let mut hub = FakeHub::with_sizes(&sizes)
        .with_metadata_error("Qwen/Test-2-GGUF", "hub_status");
    let all = hub.pages[0].models.clone();
    let mut pages = vec![HubPage {
        models: all[0..3].to_vec(),
        next_cursor: Some("1".into()),
    }];
    for index in 1..30 {
        pages.push(HubPage {
            models: vec![all[2 + index].clone()],
            next_cursor: Some((index + 1).to_string()),
        });
    }
    hub.pages = pages;
    Arc::new(hub)
}

/// Page 1 has two fit candidates and a next cursor. Page 2 rate-limits.
fn rate_limited_second_page() -> Arc<FakeHub> {
    let mut hub = FakeHub::with_sizes(&[GIB, GIB]);
    let all = hub.pages[0].models.clone();
    hub.pages = vec![HubPage {
        models: all,
        next_cursor: Some("1".into()),
    }];
    Arc::new(hub.with_list_error(1, "rate_limited"))
}

#[tokio::test]
async fn catalog_last_run_reports_a_rate_limited_second_page() {
    let state = test_app(rate_limited_second_page(), "page-error", hardware());
    let app = router().with_state(state);

    let (status, body) = post_discover(&app).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body["report"]["status"], "partial");
    assert_eq!(body["report"]["page_error"], "rate_limited");
    assert_eq!(body["report"]["candidates_seen"], 2);
    assert_eq!(body["report"]["candidates_written"], 2);

    let (status, body) = get_catalog(&app).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let run = &body["last_run"];
    assert_eq!(run["page_error"], "rate_limited");
    assert_eq!(run["truncated_reason"], "rate_limited");
    assert_eq!(run["resume"], "resume");
    assert_eq!(run["candidates_seen"], 2);
    assert_eq!(run["candidates_written"], 2);
    assert_eq!(run["no_fit"], 0);
    assert_eq!(run["skipped"].as_array().unwrap().len(), 0);
    assert_eq!(run["failed"].as_array().unwrap().len(), 0);
    assert_eq!(
        run["candidates_seen"], run["candidates_written"],
        "the page error must stay out of the counters"
    );
    assert_eq!(body["entries"].as_array().unwrap().len(), 2);
}

#[tokio::test]
async fn catalog_last_run_serves_the_panel_shape() {
    let state = test_app(resume_hub(), "last-run", hardware());
    let app = router().with_state(state);

    let (status, body) = post_discover(&app).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body["report"]["status"], "partial");
    assert_eq!(body["report"]["resume"], "resume");
    assert_eq!(body["report"]["no_fit"], 0);

    let (status, body) = get_catalog(&app).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let run = &body["last_run"];
    assert_eq!(run["status"], "partial");
    assert_eq!(run["resume"], "resume");
    assert_eq!(run["truncated_reason"], "max_pages");
    assert_eq!(run["cursor"], "30");
    assert_eq!(run["candidates_seen"], 32);
    assert_eq!(run["candidates_written"], 30);
    assert_eq!(run["no_fit"], 0);
    assert!(run["page_error"].is_null(), "no page error in this run");

    let skipped = run["skipped"].as_array().expect("typed skip rows");
    assert_eq!(skipped.len(), 1);
    assert_eq!(skipped[0]["repo_id"], "Qwen/Test-3-GGUF");
    assert_eq!(skipped[0]["reason"], "incomplete_artifact");

    let failed = run["failed"].as_array().expect("typed failed rows");
    assert_eq!(failed.len(), 1);
    assert_eq!(failed[0]["repo_id"], "Qwen/Test-2-GGUF");
    assert_eq!(failed[0]["kind"], "hub_status");

    let seen = run["candidates_seen"].as_u64().unwrap();
    let written = run["candidates_written"].as_u64().unwrap();
    assert_eq!(
        seen,
        written + skipped.len() as u64 + failed.len() as u64,
        "seen = written + skipped + failed"
    );
    assert_eq!(run["added_new"], 30);
    assert_eq!(run["replaced"], 0);
    assert_eq!(
        written,
        run["added_new"].as_u64().unwrap() + run["replaced"].as_u64().unwrap(),
        "written = added_new + replaced"
    );
    let snapshot = &run["hardware_snapshot"];
    assert_eq!(snapshot["ram_total_bytes"], 64 * GIB);
    assert_eq!(snapshot["ram_budget_bytes"], 64 * GIB);
    assert_eq!(snapshot["ram_kind"], "free");
    assert!(snapshot["vram_total_bytes"].is_null());
    assert!(snapshot["vram_budget_bytes"].is_null());
    assert_eq!(snapshot["vram_kind"], "total");
    assert!(snapshot["vram_cap_source"].is_null());
    assert!(snapshot["gpu_name"].is_null());
    assert_eq!(run["fit_basis_version"], 1);
    assert!(snapshot["captured_at"]
        .as_str()
        .is_some_and(|value| !value.is_empty()));
    assert_eq!(
        body["entries"].as_array().unwrap().len(),
        30,
        "one entry per written row"
    );
}

#[tokio::test]
async fn discovery_takes_a_fresh_hardware_snapshot() {
    let hw = hardware();
    let mut fresh = hw.clone();
    fresh.memory.available_bytes = 16 * GIB;
    let calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let counter = Arc::clone(&calls);
    let probe: HardwareProbe = Arc::new(move || {
        counter.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        let fresh = fresh.clone();
        Box::pin(async move { Ok(fresh) })
    });
    let state = test_app_with_probe(resume_hub(), "fresh-snapshot", hw, probe);
    let app = router().with_state(state);

    let (status, body) = post_discover(&app).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(calls.load(std::sync::atomic::Ordering::SeqCst), 1);

    let (status, body) = get_catalog(&app).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let snapshot = &body["last_run"]["hardware_snapshot"];
    assert_eq!(snapshot["ram_total_bytes"], 64 * GIB);
    assert_eq!(snapshot["ram_budget_bytes"], 16 * GIB);
    assert_eq!(snapshot["cpu_threads"], 0);
    assert!(snapshot["captured_at"]
        .as_str()
        .is_some_and(|value| !value.is_empty()));
}

#[tokio::test]
async fn discovery_picks_the_discrete_gpu_and_labels_the_vram_kind() {
    let mut hw = hardware();
    hw.gpus = vec![
        newton_core::GpuInfo {
            vendor: newton_core::GpuVendor::Intel,
            name: "Intel iGPU".into(),
            vram_total_bytes: Some(4 * GIB),
            vram_free_bytes: Some(4 * GIB),
            ..Default::default()
        },
        newton_core::GpuInfo {
            vendor: newton_core::GpuVendor::Nvidia,
            name: "Discrete 16G".into(),
            vram_total_bytes: Some(16 * GIB),
            vram_free_bytes: Some(10 * GIB),
            ..Default::default()
        },
    ];
    let state = test_app(resume_hub(), "gpu-select", hw);
    let app = router().with_state(state);
    let (status, body) = post_discover(&app).await;
    assert_eq!(status, StatusCode::OK, "{body}");

    let (status, body) = get_catalog(&app).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let snapshot = &body["last_run"]["hardware_snapshot"];
    assert_eq!(snapshot["gpu_name"], "Discrete 16G");
    assert_eq!(snapshot["vram_total_bytes"], 16 * GIB);
    assert_eq!(snapshot["vram_budget_bytes"], 10 * GIB);
    assert_eq!(snapshot["vram_kind"], "free");
    assert!(snapshot["vram_cap_source"].is_null());
    assert!(
        body["entries"][0].get("hardware_snapshot").is_none(),
        "the snapshot is run-level only"
    );
}

#[tokio::test]
async fn import_rechecks_hardware_and_rejects_a_change() {
    let free = Arc::new(std::sync::Mutex::new(64 * GIB));
    let probe_free = Arc::clone(&free);
    let probe: HardwareProbe = Arc::new(move || {
        let mut hw = hardware();
        hw.memory.available_bytes = *probe_free.lock().unwrap();
        Box::pin(async move { Ok(hw) })
    });
    let state = test_app_with_probe(resume_hub(), "import-recheck", hardware(), probe);
    let app = router().with_state(state.clone());

    let (status, body) = post_discover(&app).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let id = body["entries"][0]["catalog_id"]
        .as_str()
        .expect("one entry")
        .replace('/', "%2F");

    *free.lock().unwrap() = 0;
    tokio::time::sleep(std::time::Duration::from_millis(5)).await;
    let (status, body) = post_catalog_import(&app, &id, "missing.gguf").await;
    assert_eq!(status, StatusCode::CONFLICT, "{body}");
    assert_eq!(body["error"]["code"], "hardware_changed");
    assert_eq!(body["run_snapshot"]["ram_budget_bytes"], 64 * GIB);
    assert_eq!(body["current_snapshot"]["ram_budget_bytes"], 0);
    let run_at = body["run_snapshot"]["captured_at"].as_str().unwrap();
    let now_at = body["current_snapshot"]["captured_at"].as_str().unwrap();
    assert!(!run_at.is_empty() && !now_at.is_empty());
    assert_ne!(run_at, now_at, "the two probes have distinct timestamps");
    assert!(state.scheduler.reservations().is_empty(), "no reservation");
    assert!(
        state.models.list().unwrap().is_empty(),
        "the import must not run a model write"
    );
}

#[tokio::test]
async fn a_zero_probe_marks_fit_unknown_and_blocks_import() {
    let probe: HardwareProbe = Arc::new(|| Box::pin(async { Ok(HardwareInfo::default()) }));
    let state = test_app_with_probe(resume_hub(), "zero-probe", hardware(), probe);
    let app = router().with_state(state);

    let (status, body) = post_discover(&app).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let (status, body) = get_catalog(&app).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let written = body["last_run"]["candidates_written"]
        .as_u64()
        .expect("written rows");
    assert_eq!(body["last_run"]["fit_unknown"], written);
    assert_eq!(body["last_run"]["no_fit"], 0);
    assert_eq!(body["entries"][0]["fit_verdict"], "unknown");
    assert_eq!(body["last_run"]["marginal"], 0);

    let id = body["entries"][0]["catalog_id"]
        .as_str()
        .expect("one entry")
        .replace('/', "%2F");
    let (status, body) = post_catalog_import(&app, &id, "missing.gguf").await;
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE, "{body}");
    assert_eq!(body["error"]["code"], "hardware_unavailable");
}

#[tokio::test]
async fn a_failed_fetch_still_stores_the_probe_snapshot() {
    let calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let counter = Arc::clone(&calls);
    let probe: HardwareProbe = Arc::new(move || {
        counter.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        let hw = hardware();
        Box::pin(async move { Ok(hw) })
    });
    let hub: Arc<dyn CatalogHub> =
        Arc::new(FakeHub::with_sizes(&[GIB]).with_list_error(0, "hub_unreachable"));
    let state = test_app_with_probe(hub, "fetch-fail-probe", hardware(), probe);
    let app = router().with_state(state);

    let (status, body) = post_discover(&app).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(calls.load(std::sync::atomic::Ordering::SeqCst), 1);

    let (status, body) = get_catalog(&app).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body["last_run"]["status"], "failed");
    assert_eq!(
        body["last_run"]["hardware_snapshot"]["ram_budget_bytes"],
        64 * GIB
    );
}

#[tokio::test]
async fn import_accepts_a_marginal_entry() {
    // 46/64 GiB is 72%: a marginal fit. The missing file fails after the
    // hardware gate, so the status must not be `hardware_changed`.
    let hub: Arc<dyn CatalogHub> = Arc::new(FakeHub::with_sizes(&[46 * GIB]));
    let state = test_app(hub, "import-marginal", hardware());
    let app = router().with_state(state);

    let (status, body) = post_discover(&app).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let (status, body) = get_catalog(&app).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body["entries"][0]["fit_verdict"], "marginal");

    let id = body["entries"][0]["catalog_id"]
        .as_str()
        .expect("one entry")
        .replace('/', "%2F");
    let (status, body) = post_catalog_import(&app, &id, "missing.gguf").await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
    assert_ne!(body["error"]["code"], "hardware_changed");
}

#[tokio::test]
async fn a_probe_error_marks_fit_unknown_and_blocks_import() {
    let probe: HardwareProbe =
        Arc::new(|| Box::pin(async { Err("gpu driver not ready".to_string()) }));
    let state = test_app_with_probe(resume_hub(), "probe-error", hardware(), probe);
    let app = router().with_state(state);

    let (status, body) = post_discover(&app).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let (status, body) = get_catalog(&app).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let written = body["last_run"]["candidates_written"]
        .as_u64()
        .expect("written rows");
    assert_eq!(body["last_run"]["fit_unknown"], written);
    assert_eq!(body["entries"][0]["fit_verdict"], "unknown");

    let id = body["entries"][0]["catalog_id"]
        .as_str()
        .expect("one entry")
        .replace('/', "%2F");
    let (status, body) = post_catalog_import(&app, &id, "missing.gguf").await;
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE, "{body}");
    assert_eq!(body["error"]["code"], "hardware_unavailable");
    assert!(body["error"]["message"]
        .as_str()
        .is_some_and(|message| message.contains("gpu driver not ready")));
}
