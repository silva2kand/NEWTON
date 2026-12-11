//! The injectable Hub boundary. Every test here runs offline.

use newton_model_catalog::{
    add_metadata, catalog_entry_with_fit, curated_filter, fetch_metadata, next_cursor_from_link,
    CapabilitySource, CatalogFile, CatalogStore, DiscoveryCounters, DiscoveryRun, FakeHub,
    FailureKind, FitVerdict, GgufHeaderSummary, HardwareSnapshot, HubModel, HubPage, ResumeNote,
    RunStatus, SkipReason, SpeculativeStatus, TruncatedReason, MAX_CANDIDATES,
};

const GIB: u64 = 1024 * 1024 * 1024;
const MIB: u64 = 1024 * 1024;

fn snapshot(free_bytes: u64) -> HardwareSnapshot {
    HardwareSnapshot {
        ram_total_bytes: free_bytes,
        ram_budget_bytes: free_bytes,
        cpu_threads: 8,
        captured_at: "2026-12-10T00:00:00Z".into(),
        ..Default::default()
    }
}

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

fn metadata(repo_id: &str, size: u64, with_header: bool) -> newton_model_catalog::HubModelMetadata {
    newton_model_catalog::HubModelMetadata {
        repo_id: repo_id.into(),
        revision: "main".into(),
        last_modified: "2026-12-10T00:00:00Z".into(),
        license: Some("apache-2.0".into()),
        card_claims: vec!["gguf".into(), "text-generation".into(), "tool_calling".into()],
        gguf_header: with_header.then(header),
        files: vec![CatalogFile {
            filename: "model-q4_k_m.gguf".into(),
            size_bytes: size,
            sha256: Some("abc".into()),
            is_gguf: true,
        }],
    }
}

fn model(repo_id: &str) -> HubModel {
    HubModel {
        repo_id: repo_id.into(),
        author: "Qwen".into(),
        tags: vec!["gguf".into(), "text-generation".into()],
        library: "gguf".into(),
        last_modified: "2026-12-10T00:00:00Z".into(),
    }
}

#[tokio::test]
async fn fake_hub_stores_metadata_only_and_keeps_levels_apart() {
    let fake = FakeHub::new(
        vec![model("Qwen/Test-GGUF")],
        vec![metadata("Qwen/Test-GGUF", 2 * GIB, true)],
    )
    .with_card_claim("tool_calling");

    let fetched = fetch_metadata(&fake, &curated_filter(), None).await;
    assert!(fetched.failed.is_empty(), "{:?}", fetched.failed);
    let mut store = CatalogStore::new(100 * MIB);
    let report = add_metadata(&mut store, fetched, &snapshot(u64::MAX));

    assert_eq!(report.added, vec!["hf:Qwen/Test-GGUF".to_string()]);
    assert!(report.skipped.is_empty());
    assert!(fake.gguf_body_calls.lock().unwrap().is_empty());
    assert_eq!(fake.metadata_calls.lock().unwrap().len(), 1);

    let entry = store.get("hf:Qwen/Test-GGUF").unwrap();
    assert!(entry.capability_profile.measured.is_empty());
    assert!(entry.capability_profile.declared.iter().any(|claim| {
        claim.name == "tool_calling" && claim.source == CapabilitySource::Declared
    }));
    assert!(entry.capability_profile.derived.iter().any(|claim| {
        claim.name == "moe" && claim.source == CapabilitySource::DerivedFromMetadata
    }));
    assert!(!entry
        .capability_profile
        .derived
        .iter()
        .any(|claim| claim.name == "tool_calling"));

    let tokenizer = entry.tokenizer_identity.as_ref().expect("identity");
    assert_eq!(tokenizer.tokenizer_hash, "v1:abc");
    assert_eq!(tokenizer.vocab_size, 248_320);
    assert_eq!(entry.speculative_compatible, SpeculativeStatus::Compatible);
}

#[test]
fn missing_tokenizer_is_none_and_unknown() {
    let entry =
        catalog_entry_with_fit(&metadata("Qwen/No-Header-GGUF", 2 * GIB, false), &snapshot(u64::MAX));
    assert!(entry.tokenizer_identity.is_none());
    assert_eq!(entry.speculative_compatible, SpeculativeStatus::Unknown);
    assert!(entry.gguf_header.is_none());
}

#[tokio::test]
async fn per_candidate_verdict_does_not_reject_the_batch() {
    let mut sizes = vec![2 * GIB; 10];
    sizes.push(500 * GIB);
    let fake = FakeHub::with_sizes(&sizes);
    let fetched = fetch_metadata(&fake, &curated_filter(), None).await;
    assert_eq!(fetched.metadata.len(), 11);

    let mut store = CatalogStore::new(100 * MIB);
    let report = add_metadata(&mut store, fetched, &snapshot(64 * GIB));

    assert_eq!(report.added.len(), 11, "every candidate is recorded");
    assert!(report.skipped.is_empty());
    assert_eq!(store.list().len(), 11);
    assert_eq!(report.status, RunStatus::Partial);
    assert_eq!(report.no_fit, 1);
    let run = store.last_run().expect("one run row");
    assert_eq!(run.no_fit, 1);
    assert!(run.failed.is_empty());
    assert_eq!(
        run.candidates_seen as usize,
        run.candidates_written as usize + run.skipped.len() + run.failed.len()
    );

    let large: Vec<_> = store
        .list()
        .iter()
        .filter(|entry| entry.fit_verdict == FitVerdict::NoFit)
        .collect();
    assert_eq!(large.len(), 1);
    assert_eq!(
        large[0].large_candidate_warning.as_deref(),
        Some("catalog_large_candidate_warning")
    );
    assert_eq!(
        store
            .list()
            .iter()
            .filter(|entry| entry.fit_verdict == FitVerdict::Clean)
            .count(),
        10
    );
}

#[tokio::test]
async fn metadata_cap_skips_only_the_entry_that_does_not_fit() {
    let fake = FakeHub::with_sizes(&[GIB, GIB]);
    let fetched = fetch_metadata(&fake, &curated_filter(), None).await;
    // One row costs 768 metadata bytes. The second row does not fit 1000.
    let mut store = CatalogStore::new(1000);
    let report = add_metadata(&mut store, fetched, &snapshot(u64::MAX));

    assert_eq!(report.added.len(), 1);
    assert_eq!(report.skipped.len(), 1);
    assert_eq!(report.status, RunStatus::Partial);
    assert_eq!(store.list().len(), 1);

    let run = store.last_run().expect("one run row");
    assert_eq!(run.skipped.len(), 1);
    assert_eq!(run.skipped[0].reason, SkipReason::BudgetFull);
    assert_eq!(report.skipped[0].reason, SkipReason::BudgetFull);
}

#[tokio::test]
async fn a_clean_run_with_every_candidate_written_is_complete() {
    let fake = FakeHub::with_sizes(&[GIB, 2 * GIB]);
    let fetched = fetch_metadata(&fake, &curated_filter(), None).await;
    let mut store = CatalogStore::new(100 * MIB);
    let report = add_metadata(&mut store, fetched, &snapshot(64 * GIB));

    assert_eq!(report.status, RunStatus::Complete);
    assert_eq!(report.candidates_seen, 2);
    assert_eq!(report.candidates_written, 2);
    assert!(report.skipped.is_empty());
    assert!(report.failed.is_empty());
    assert_eq!(report.no_fit, 0);
    assert_eq!(report.resume, ResumeNote::NoResumeClaim);

    let run = store.last_run().expect("one run row");
    assert_eq!(run.status, RunStatus::Complete);
    assert_eq!(run.cursor, None);
    assert_eq!(run.skipped.len(), 0);
    assert_eq!(run.failed.len(), 0);
    assert_eq!(run.resume_note(), ResumeNote::NoResumeClaim);
}

#[tokio::test]
async fn one_no_fit_candidate_makes_a_run_partial() {
    let fake = FakeHub::with_sizes(&[500 * GIB]);
    let fetched = fetch_metadata(&fake, &curated_filter(), None).await;
    let mut store = CatalogStore::new(100 * MIB);
    let report = add_metadata(&mut store, fetched, &snapshot(64 * GIB));

    assert_eq!(report.status, RunStatus::Partial);
    assert_eq!(report.candidates_written, 1, "the row is still written");
    assert_eq!(report.no_fit, 1);
    assert_eq!(store.list().len(), 1);
}

#[tokio::test]
async fn run_counters_add_up_with_mixed_outcomes() {
    let mut store = CatalogStore::new(100 * MIB);
    // First run writes Test-0. The second run replaces it.
    let first = FakeHub::with_sizes(&[GIB]);
    let fetched = fetch_metadata(&first, &curated_filter(), None).await;
    add_metadata(&mut store, fetched, &snapshot(64 * GIB));

    let hub = FakeHub::with_sizes(&[GIB, GIB, 500 * GIB, 0, GIB, GIB])
        .with_metadata_error("Qwen/Test-4-GGUF", "hub_status");
    let fetched = fetch_metadata(&hub, &curated_filter(), None).await;
    let report = add_metadata(&mut store, fetched, &snapshot(64 * GIB));

    assert_eq!(report.candidates_seen, 6);
    assert_eq!(report.candidates_written, 4);
    assert_eq!(report.skipped.len(), 1);
    assert_eq!(report.skipped[0].reason, SkipReason::IncompleteArtifact);
    assert_eq!(report.failed.len(), 1);
    assert_eq!(report.failed[0].kind, FailureKind::HubStatus);
    assert_eq!(report.no_fit, 1);
    assert_eq!(
        report.candidates_seen as usize,
        report.candidates_written as usize + report.skipped.len() + report.failed.len()
    );
    assert!(report.no_fit <= report.candidates_written);
    assert_eq!(report.status, RunStatus::Partial);

    let run = store.last_run().expect("one run row");
    assert_eq!(run.candidates_seen, 6);
    assert_eq!(run.candidates_written, 4);
    assert_eq!(run.skipped.len(), 1);
    assert_eq!(run.failed.len(), 1);
    assert_eq!(run.no_fit, 1);
    assert_eq!(
        run.candidates_seen as usize,
        run.candidates_written as usize + run.skipped.len() + run.failed.len()
    );
    assert_eq!(store.list().len(), 4);

    let counters = run.counters();
    assert_eq!(
        counters,
        DiscoveryCounters {
            seen: 6,
            added: 4,
            added_new: 3,
            replaced: 1,
            skipped: 1,
            failed: 1,
            no_fit: 1,
            marginal: 0,
        }
    );
    assert_eq!(counters.check(), Ok(()));
    assert_eq!(store.last_run().unwrap().counters(), counters);
}

#[tokio::test]
async fn no_fit_and_skip_keep_both_identities() {
    let fake = FakeHub::with_sizes(&[GIB, 0, 500 * GIB]);
    let fetched = fetch_metadata(&fake, &curated_filter(), None).await;
    let mut store = CatalogStore::new(100 * MIB);
    let report = add_metadata(&mut store, fetched, &snapshot(64 * GIB));

    assert_eq!(report.candidates_seen, 3);
    assert_eq!(report.candidates_written, 2);
    assert_eq!(report.skipped.len(), 1);
    assert_eq!(report.no_fit, 1);

    let counters = store.last_run().expect("one run row").counters();
    assert_eq!(
        counters,
        DiscoveryCounters {
            seen: 3,
            added: 2,
            added_new: 2,
            replaced: 0,
            skipped: 1,
            failed: 0,
            no_fit: 1,
            marginal: 0,
        }
    );
    assert_eq!(counters.check(), Ok(()));
}

#[test]
fn counters_check_rejects_a_broken_identity() {
    let valid = DiscoveryCounters {
        seen: 3,
        added: 2,
        added_new: 1,
        replaced: 1,
        skipped: 1,
        failed: 0,
        no_fit: 1,
        marginal: 0,
    };
    assert_eq!(valid.check(), Ok(()));
    assert_eq!(
        DiscoveryCounters { seen: 4, ..valid }.check().unwrap_err(),
        "seen != added + skipped + failed"
    );
    assert_eq!(
        DiscoveryCounters { no_fit: 3, ..valid }.check().unwrap_err(),
        "no_fit > added"
    );
    assert_eq!(
        DiscoveryCounters { marginal: 3, ..valid }.check().unwrap_err(),
        "marginal > added"
    );
    assert_eq!(
        DiscoveryCounters { no_fit: 2, marginal: 1, ..valid }.check().unwrap_err(),
        "no_fit + marginal > added"
    );
    assert_eq!(
        DiscoveryCounters { replaced: 3, ..valid }.check().unwrap_err(),
        "replaced > added"
    );
    assert_eq!(
        DiscoveryCounters { added_new: 0, ..valid }.check().unwrap_err(),
        "added != added_new + replaced"
    );
}

#[tokio::test]
async fn embedding_repos_are_skipped_as_not_chat_compatible() {
    let repos = [
        "Qwen/Qwen3-Embedding-0.6B-GGUF",
        "Qwen/Qwen3-Embedding-8B-GGUF",
    ];
    let fake = FakeHub::new(
        repos.iter().map(|repo| model(repo)).collect(),
        repos
            .iter()
            .map(|repo| metadata(repo, GIB, false))
            .collect(),
    );
    let fetched = fetch_metadata(&fake, &curated_filter(), None).await;
    let mut store = CatalogStore::new(100 * MIB);
    let report = add_metadata(&mut store, fetched, &snapshot(64 * GIB));

    assert_eq!(report.candidates_seen, 2);
    assert_eq!(report.candidates_written, 0);
    assert_eq!(report.skipped.len(), 2);
    assert!(report
        .skipped
        .iter()
        .all(|row| row.reason == SkipReason::EmbeddingModelNotChatCompatible));
    assert!(store.list().is_empty());
}

#[test]
fn the_vram_term_drives_the_fit_budget() {
    let mut hardware = snapshot(10 * GIB);
    hardware.vram_total_bytes = Some(16 * GIB);
    hardware.vram_budget_bytes = Some(8 * GIB);
    hardware.vram_kind = newton_model_catalog::VramKind::Free;
    hardware.ram_kind = newton_model_catalog::RamKind::Free;
    hardware.gpu_name = Some("Test GPU".into());
    assert_eq!(hardware.budget_bytes(), 18 * GIB);
    assert_eq!(hardware.ram_budget_bytes, 10 * GIB);

    // 69% is clean, 71% is marginal, 91% is no-fit. The boundaries are
    // inclusive on the lower band.
    let budget = 18 * GIB;
    let at = |percent: u64| {
        catalog_entry_with_fit(
            &metadata("Qwen/Band-GGUF", budget * percent / 100, false),
            &hardware,
        )
    };
    assert_eq!(at(69).fit_verdict, FitVerdict::Clean);
    assert_eq!(at(70).fit_verdict, FitVerdict::Clean);
    assert_eq!(at(71).fit_verdict, FitVerdict::Marginal);
    assert_eq!(at(90).fit_verdict, FitVerdict::Marginal);
    assert_eq!(at(91).fit_verdict, FitVerdict::NoFit);
    assert_eq!(
        newton_model_catalog::fit_verdict_for(0, budget),
        FitVerdict::Unknown
    );
    assert_eq!(
        newton_model_catalog::fit_verdict_for(GIB, 0),
        FitVerdict::NoFit,
        "a zero budget with a real weight is no-fit"
    );
}

#[tokio::test]
async fn marginal_count_keeps_the_counter_equation() {
    // 44/64 GiB is 69%, 46/64 GiB is 72%: one clean row and one marginal row.
    let fake = FakeHub::with_sizes(&[44 * GIB, 46 * GIB]);
    let fetched = fetch_metadata(&fake, &curated_filter(), None).await;
    let mut store = CatalogStore::new(100 * MIB);
    let report = add_metadata(&mut store, fetched, &snapshot(64 * GIB));

    assert_eq!(report.candidates_written, 2);
    assert_eq!(report.marginal, 1);
    assert_eq!(report.no_fit, 0);
    let entries = store.list();
    assert!(entries
        .iter()
        .any(|entry| entry.fit_verdict == FitVerdict::Clean));
    assert!(entries
        .iter()
        .any(|entry| entry.fit_verdict == FitVerdict::Marginal));

    let run = store.last_run().unwrap();
    assert_eq!(run.marginal, 1);
    assert_eq!(run.fit_basis_version, 1);
    assert_eq!(run.status, RunStatus::Complete, "marginal is not a failure");
    assert_eq!(run.counters().check(), Ok(()));
}

#[tokio::test]
async fn skipped_and_no_fit_are_exclusive() {
    let fake = FakeHub::new(
        vec![
            model("Qwen/Qwen3-Embedding-0.6B-GGUF"),
            model("Qwen/Too-Big-GGUF"),
        ],
        vec![
            metadata("Qwen/Qwen3-Embedding-0.6B-GGUF", GIB, false),
            metadata("Qwen/Too-Big-GGUF", 500 * GIB, false),
        ],
    );
    let fetched = fetch_metadata(&fake, &curated_filter(), None).await;
    let mut store = CatalogStore::new(100 * MIB);
    let report = add_metadata(&mut store, fetched, &snapshot(64 * GIB));

    assert_eq!(report.candidates_seen, 2);
    assert_eq!(report.candidates_written, 1, "the chat model is written");
    assert_eq!(report.skipped.len(), 1, "the embedding model is skipped");
    assert_eq!(report.no_fit, 1, "only the written chat model is no-fit");
    assert_eq!(
        report.skipped[0].reason,
        SkipReason::EmbeddingModelNotChatCompatible
    );
    assert_eq!(store.list().len(), 1);
    assert_eq!(store.list()[0].fit_verdict, FitVerdict::NoFit);

    let run = store.last_run().unwrap();
    assert_eq!(run.fit_unknown, 0);
    assert_eq!(run.marginal, 0);
    assert_eq!(run.counters().check(), Ok(()));
}

#[tokio::test]
async fn a_probe_without_ram_marks_fit_unknown() {
    let fake = FakeHub::with_sizes(&[GIB]);
    let fetched = fetch_metadata(&fake, &curated_filter(), None).await;
    let mut store = CatalogStore::new(100 * MIB);
    let report = add_metadata(&mut store, fetched, &HardwareSnapshot::default());

    assert_eq!(report.candidates_written, 1);
    assert_eq!(report.no_fit, 0);
    assert_eq!(store.list()[0].fit_verdict, FitVerdict::Unknown);

    let run = store.last_run().unwrap();
    assert_eq!(run.fit_unknown, 1);
    assert_eq!(run.marginal, 0);
    assert_eq!(run.status, RunStatus::Partial);
    assert_eq!(run.counters().check(), Ok(()));
}

#[tokio::test]
async fn no_fit_verdict_keeps_the_snapshot() {
    let fake = FakeHub::with_sizes(&[500 * GIB]);
    let fetched = fetch_metadata(&fake, &curated_filter(), None).await;
    let mut store = CatalogStore::new(100 * MIB);
    let hardware = snapshot(16 * GIB);
    add_metadata(&mut store, fetched, &hardware);

    let entry = store.list().first().expect("one row");
    assert_eq!(entry.fit_verdict, FitVerdict::NoFit);
    assert_eq!(entry.estimated_weight_bytes, 500 * GIB);
    assert_eq!(store.last_run().unwrap().hardware_snapshot, hardware);
}

#[tokio::test]
async fn a_rate_limited_page_after_a_good_page_keeps_the_counters_clean() {
    let mut hub = FakeHub::with_sizes(&[GIB, GIB]);
    let all = hub.pages[0].models.clone();
    hub.pages = vec![HubPage {
        models: all,
        next_cursor: Some("1".into()),
    }];
    hub = hub.with_list_error(1, "rate_limited");

    let fetched = fetch_metadata(&hub, &curated_filter(), None).await;
    assert_eq!(fetched.seen, 2);
    assert!(fetched.failed.is_empty(), "a page error is not a candidate");
    assert_eq!(fetched.page_error, Some(FailureKind::RateLimited));

    let mut store = CatalogStore::new(100 * MIB);
    let report = add_metadata(&mut store, fetched, &snapshot(64 * GIB));

    assert_eq!(report.candidates_seen, 2);
    assert_eq!(report.candidates_written, 2);
    assert!(report.failed.is_empty());
    assert_eq!(report.page_error, Some(FailureKind::RateLimited));
    assert_eq!(
        report.truncated_reason,
        Some(TruncatedReason::RateLimited)
    );
    assert_eq!(report.status, RunStatus::Partial, "two rows were written");
    assert_eq!(report.resume, ResumeNote::Resume);

    let run = store.last_run().expect("one run row");
    assert_eq!(run.page_error, Some(FailureKind::RateLimited));
    assert_eq!(
        run.candidates_seen as usize,
        run.candidates_written as usize + run.skipped.len() + run.failed.len()
    );
    assert_eq!(run.resume_note(), ResumeNote::Resume);
}

#[tokio::test]
async fn a_hub_outage_before_any_page_is_a_failed_run() {
    let hub = FakeHub::with_sizes(&[GIB]).with_list_error(0, "hub_unreachable");
    let fetched = fetch_metadata(&hub, &curated_filter(), None).await;
    assert!(fetched.failed.is_empty());
    assert_eq!(fetched.page_error, Some(FailureKind::HubUnreachable));

    let mut store = CatalogStore::new(100 * MIB);
    let report = add_metadata(&mut store, fetched, &snapshot(64 * GIB));

    assert_eq!(report.status, RunStatus::Failed);
    assert_eq!(report.candidates_seen, 0);
    assert_eq!(report.candidates_written, 0);
    assert_eq!(report.resume, ResumeNote::NoResumePoint);
    assert_eq!(
        store.last_run().unwrap().page_error,
        Some(FailureKind::HubUnreachable)
    );
}

#[test]
fn resume_note_matrix() {
    let run = |status, truncated, cursor: Option<&str>| DiscoveryRun {
        status,
        cursor: cursor.map(str::to_string),
        truncated_reason: truncated,
        ..DiscoveryRun::default()
    };

    let cases = [
        (
            run(
                RunStatus::Failed,
                Some(TruncatedReason::RateLimited),
                Some("c"),
            ),
            ResumeNote::Resume,
        ),
        (
            run(RunStatus::Failed, Some(TruncatedReason::RateLimited), None),
            ResumeNote::NoResumePoint,
        ),
        (
            run(
                RunStatus::Failed,
                Some(TruncatedReason::Deadline),
                Some("c"),
            ),
            ResumeNote::Resume,
        ),
        (
            run(RunStatus::Failed, Some(TruncatedReason::Deadline), None),
            ResumeNote::NoResumePoint,
        ),
        (
            run(RunStatus::Failed, None, None),
            ResumeNote::NoResumePoint,
        ),
        (
            run(
                RunStatus::Failed,
                Some(TruncatedReason::MaxCandidates),
                Some("c"),
            ),
            ResumeNote::NoResumePoint,
        ),
        (
            run(
                RunStatus::Partial,
                Some(TruncatedReason::MaxPages),
                Some("c"),
            ),
            ResumeNote::Resume,
        ),
        (
            run(RunStatus::Partial, None, None),
            ResumeNote::NoResumePoint,
        ),
        (
            run(RunStatus::Complete, None, None),
            ResumeNote::NoResumeClaim,
        ),
    ];

    for (run, expected) in cases {
        assert_eq!(run.resume_note(), expected, "run: {run:?}");
    }
}

#[tokio::test]
async fn pagination_writes_every_page_and_stores_the_run_cursor() {
    let mut fake = FakeHub::with_sizes(&[GIB; 6]);
    let all = fake.pages[0].models.clone();
    fake.pages = vec![
        HubPage {
            models: all[0..2].to_vec(),
            next_cursor: Some("1".into()),
        },
        HubPage {
            models: all[2..4].to_vec(),
            next_cursor: Some("2".into()),
        },
        HubPage {
            models: all[4..6].to_vec(),
            next_cursor: None,
        },
    ];

    let fetched = fetch_metadata(&fake, &curated_filter(), None).await;
    assert_eq!(fetched.seen, 6);
    assert_eq!(fetched.metadata.len(), 6);
    assert_eq!(fetched.cursor, None);
    assert_eq!(fake.metadata_calls.lock().unwrap().len(), 6);

    let mut store = CatalogStore::new(100 * MIB);
    let report = add_metadata(&mut store, fetched, &snapshot(u64::MAX));
    assert_eq!(report.added.len(), 6);
    assert_eq!(store.list().len(), 6);

    let run = store.last_run().expect("one run row");
    assert_eq!(run.cursor, None);
    assert_eq!(run.candidates_seen, 6);
    assert_eq!(run.candidates_written, 6);
    assert_eq!(run.no_fit, 0);
    assert_eq!(run.status, RunStatus::Complete);
}

#[tokio::test]
async fn a_stored_cursor_resumes_the_next_run() {
    let mut fake = FakeHub::with_sizes(&[GIB; 6]);
    let all = fake.pages[0].models.clone();
    fake.pages = vec![
        HubPage {
            models: all[0..2].to_vec(),
            next_cursor: Some("1".into()),
        },
        HubPage {
            models: all[2..4].to_vec(),
            next_cursor: Some("2".into()),
        },
        HubPage {
            models: all[4..6].to_vec(),
            next_cursor: None,
        },
    ];

    // Page 2 and 3 only, as if the first run ended at cursor "1".
    let fetched = fetch_metadata(&fake, &curated_filter(), Some("1".into())).await;
    assert_eq!(fetched.seen, 4);
    assert_eq!(fetched.cursor, None);
    assert_eq!(fake.metadata_calls.lock().unwrap().len(), 4);
}

#[tokio::test]
async fn truncation_is_a_typed_reason() {
    let fake = FakeHub::with_sizes(&vec![GIB; MAX_CANDIDATES + 5]);
    let fetched = fetch_metadata(&fake, &curated_filter(), None).await;
    assert_eq!(fetched.metadata.len(), MAX_CANDIDATES);
    assert_eq!(
        fetched.truncated_reason,
        Some(TruncatedReason::MaxCandidates)
    );
}

#[test]
fn link_header_cursor_is_read() {
    let link = "<https://huggingface.co/api/models?author=Qwen&limit=4&cursor=abc%2B1>; rel=\"next\", <https://x>; rel=\"prev\"";
    assert_eq!(next_cursor_from_link(link).as_deref(), Some("abc+1"));
    assert_eq!(next_cursor_from_link("<https://x>; rel=\"prev\""), None);
}

#[test]
fn catalog_has_no_import_or_download_path() {
    let entry = catalog_entry_with_fit(&metadata("Qwen/Test-GGUF", GIB, false), &snapshot(u64::MAX));
    assert_eq!(entry.estimated_weight_bytes, GIB);
    assert_eq!(entry.store_status, newton_model_catalog::StoreStatus::CatalogOnly);
}
