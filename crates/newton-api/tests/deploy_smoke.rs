//! The deploy smoke, as a Rust integration test. deploy.cmd restarts the
//! stack and then runs this with `--ignored --test-threads 1`, so every
//! assertion is parsed JSON instead of a findstr substring on a 100 KB
//! single-line response. The tests are environment-dependent by design:
//! they probe the server the deploy just started, so they are `#[ignore]`d
//! for ordinary `cargo test` runs and only run when asked for.
//!
//! Run order matters with `--test-threads 1`: the chat test loads the
//! smoke model and produces the outcome row the last two tests read.
//! Base URL: `NEWTON_API_URL` (default http://127.0.0.1:8422). Model:
//! `NEWTON_SMOKE_MODEL` (default qwen2.5-3b-instruct).

use std::time::Duration;

use serde_json::Value;

fn base_url() -> String {
    std::env::var("NEWTON_API_URL").unwrap_or_else(|_| "http://127.0.0.1:8422".to_string())
}

fn smoke_model() -> String {
    std::env::var("NEWTON_SMOKE_MODEL").unwrap_or_else(|_| "qwen2.5-3b-instruct".to_string())
}

fn client() -> reqwest::Client {
    reqwest::Client::builder()
        .timeout(Duration::from_secs(150))
        .build()
        .unwrap()
}

async fn get_json(client: &reqwest::Client, path: &str) -> Value {
    let response = client
        .get(format!("{}{}", base_url(), path))
        .send()
        .await
        .unwrap_or_else(|e| panic!("GET {path} did not answer: {e}"));
    assert_eq!(
        response.status(),
        reqwest::StatusCode::OK,
        "GET {path} returned {}",
        response.status()
    );
    response.json().await.unwrap_or_else(|e| panic!("GET {path} was not JSON: {e}"))
}

/// The stack is up: /health answers and /v1/newton/engine is parsed JSON
/// with a state field, not an HTML error page from something else on the
/// port.
#[tokio::test]
#[ignore]
async fn health_and_engine_answer() {
    let client = client();
    let health = client
        .get(format!("{}/health", base_url()))
        .send()
        .await
        .expect("GET /health did not answer; the API did not start");
    assert_eq!(health.status(), reqwest::StatusCode::OK, "/health returned {}", health.status());

    let engine = get_json(&client, "/v1/newton/engine").await;
    assert!(
        engine.get("state").is_some(),
        "/v1/newton/engine answered without a state field: {engine}"
    );
}

/// The catalog answers with a real model list.
#[tokio::test]
#[ignore]
async fn models_list_answers() {
    let client = client();
    let models = get_json(&client, "/v1/models").await;
    assert_eq!(
        models.get("object").and_then(Value::as_str),
        Some("list"),
        "/v1/models is not a list object: {models}"
    );
    let data = models
        .get("data")
        .and_then(Value::as_array)
        .expect("/v1/models has no data array");
    assert!(!data.is_empty(), "/v1/models listed zero models");
}

/// The chat names the model, so the load cannot rot with a hardcoded id.
/// A finished chat proves the load, the count gate and the generation all
/// ran on the freshly deployed binary. The card is shared (Strata, desktop
/// apps), so a deploy cannot promise a free card: a typed
/// `insufficient_vram` refusal is the fit gate working as designed and
/// passes with a loud note — the deploy is then verified up to the
/// admission gate, and the full chat proof needs a rerun with the card
/// free. Any other failure fails the deploy.
#[tokio::test]
#[ignore]
async fn chat_loads_by_name_and_finishes() {
    let client = client();
    let body = serde_json::json!({
        "model": smoke_model(),
        "messages": [{"role": "user", "content": "Say OK"}],
        "max_tokens": 4,
        "stream": false,
    });
    let response = client
        .post(format!("{}/v1/chat/completions", base_url()))
        .json(&body)
        .send()
        .await
        .expect("POST /v1/chat/completions did not answer");
    let status = response.status();
    let chat: Value = response
        .json()
        .await
        .unwrap_or_else(|e| panic!("chat answered {status} with a non-JSON body: {e}"));
    if status != reqwest::StatusCode::OK {
        let error = chat.get("error");
        let error_kind = error
            .and_then(|e| e.get("error_kind"))
            .and_then(Value::as_str)
            .or_else(|| error.and_then(|e| e.get("kind")).and_then(Value::as_str))
            .or_else(|| error.and_then(|e| e.get("code")).and_then(Value::as_str))
            .or_else(|| chat.get("error_kind").and_then(Value::as_str));
        if error_kind == Some("insufficient_vram") {
            eprintln!(
                "NOTE: the fit gate refused the smoke load (insufficient_vram): \
                 the card is held by something else. The deploy is verified up \
                 to the admission gate; rerun the smoke with the card free for \
                 the full chat proof. Body: {chat}"
            );
            if let Err(e) = record_marker("chat skipped: insufficient_vram") {
                eprintln!(
                    "WARNING: could not record the chat-skip marker ({e});                      the deploy line will say SKIPPED, which is the safe direction"
                );
            }
            return;
        }
        panic!("chat failed with {status}: {chat}");
    }
    let choice = chat
        .get("choices")
        .and_then(Value::as_array)
        .and_then(|c| c.first())
        .expect("chat returned no choices")
        .clone();
    let finish = choice
        .get("finish_reason")
        .and_then(Value::as_str)
        .expect("chat choice has no finish_reason");
    assert!(
        !finish.is_empty(),
        "chat choice has an empty finish_reason: {choice}"
    );
    choice
        .get("message")
        .and_then(|m| m.get("content"))
        .and_then(Value::as_str)
        .expect("chat choice has no message content");
    if let Err(e) = record_marker("chat ok") {
        eprintln!(
            "WARNING: could not record the chat-ok marker ({e});              the deploy line will say SKIPPED even though the chat ran"
        );
    }
}

/// Record the chat outcome for deploy.cmd. The contract: deploy.cmd deletes
/// the marker before the run, and a MISSING marker maps to the SKIPPED line
/// (chat proof indeterminate). So a write that fails must stay a failure:
/// an absent marker can never read as a proven chat, whichever way the chat
/// itself went.
fn record_marker(content: &str) -> Result<(), std::io::Error> {
    match std::env::var_os("NEWTON_SMOKE_SKIP_MARKER") {
        Some(marker) => write_marker(std::path::Path::new(&marker), content),
        None => Ok(()),
    }
}

fn write_marker(marker: &std::path::Path, content: &str) -> Result<(), std::io::Error> {
    std::fs::write(marker, content)
}

/// The short-prompt row must say count_method estimated: the count gate
/// answered locally and never called a backend /tokenize. The chat row is
/// the newest GENERATE-stage row, not the absolute newest: the archive
/// smoke legitimately writes admission-stage refusal rows after the chat.
/// When the card is held, the chat test's load is refused at admission and
/// the newest row is that typed insufficient_vram refusal instead — also a
/// row the pipeline wrote, so accept either. The row closes a beat after
/// the HTTP answer, so poll for it instead of racing it.
#[tokio::test]
#[ignore]
async fn newest_row_says_estimated() {
    let client = client();
    for _ in 0..10 {
        let outcomes = get_json(&client, "/v1/newton/plan-outcomes").await;
        let rows = outcomes.as_array().expect("plan-outcomes is not an array");
        if let Some(newest) = rows.first() {
            let outcome = newest.get("outcome").and_then(Value::as_str);
            let error_kind = newest.get("error_kind").and_then(Value::as_str);
            if outcome == Some("rejected") && error_kind == Some("insufficient_vram") {
                eprintln!(
                    "NOTE: the newest row is the typed insufficient_vram                      refusal from the held-card load, not a chat row"
                );
                return;
            }
        }
        let chat_row = rows.iter().find(|row| {
            row.get("stage").and_then(Value::as_str) == Some("generate")
        });
        if let Some(chat_row) = chat_row {
            match chat_row.get("count_method").and_then(Value::as_str) {
                Some("estimated") => return,
                other => {
                    eprintln!("newest chat row count_method is {other:?}; polling for the chat row");
                }
            }
        } else {
            eprintln!("no generate-stage row yet; polling");
        }
        tokio::time::sleep(Duration::from_secs(1)).await;
    }
    let outcomes = get_json(&client, "/v1/newton/plan-outcomes").await;
    panic!("the newest chat row never said count_method estimated: {outcomes:?}");
}

/// The pin: a marker write that fails cannot read as a proven chat. The
/// write fails, no file is left, and deploy.cmd maps the missing marker to
/// the SKIPPED line (chat proof indeterminate), never to 5/5.
#[test]
fn smoke_line_says_skipped_when_marker_write_fails() {
    let marker = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../target/test-tmp/no-such-dir/marker.tag");
    let _ = std::fs::remove_dir_all(marker.parent().unwrap());
    let result = write_marker(&marker, "chat ok");
    assert!(result.is_err(), "an unwritable marker path must fail");
    assert!(!marker.exists(), "a failed write must leave no marker");
}

/// The outcome row closes a beat after the HTTP answer: poll, never race.
/// A run still active after the chat means a generation leaked.
#[tokio::test]
#[ignore]
async fn engine_clean_after_run() {
    let client = client();
    for _ in 0..10 {
        let engine = get_json(&client, "/v1/newton/engine").await;
        if engine.get("active_runs").and_then(Value::as_i64) == Some(0) {
            return;
        }
        tokio::time::sleep(Duration::from_secs(1)).await;
    }
    let engine = get_json(&client, "/v1/newton/engine").await;
    panic!("a run is still active after the chat: {engine}");
}

/// The archive flips ran before the smoke (deploy.cmd, step 5b), so the
/// flipped models are gone from /v1/models and visible under
/// /v1/newton/models/archived with their typed verdicts. /v1/models is the
/// OpenAI shape and nothing else: {object, data}; a strict client SDK must
/// never meet a Newton-only key. The ordering lives in deploy.cmd, not in
/// prose; this test fails loud if the flips did not land before it.
/// The refusal-measurement API is reachable end-to-end on the live stack:
/// record one measurement against the smoke model's registered artifact
/// (the id-bindings route names the artifact hash), read it back, and
/// assert the artifact hash matches. This proves the record path, not just
/// the store unit test.
#[tokio::test]
#[ignore]
async fn deploy_smoke_refusal_measurement_roundtrip() {
    let client = client();

    // The smoke model's registry identity, from the id-bindings route.
    let bindings = get_json(&client, "/v1/newton/models/id-bindings").await;
    let binding = bindings
        .get("bindings")
        .and_then(Value::as_object)
        .and_then(|bindings| {
            bindings
                .iter()
                .find(|(name, _)| name.as_str() == smoke_model())
        })
        .map(|(_, value)| value.clone())
        .unwrap_or_else(|| panic!("the smoke model '{}' is not registered: {bindings}", smoke_model()));
    let sha256 = binding
        .get(1)
        .and_then(Value::as_str)
        .expect("the binding carries the artifact sha256")
        .to_string();
    let artifact_id = format!("sha256:{sha256}");

    // Record against the registered artifact.
    let recorded = client
        .post(format!("{}/v1/newton/refusal-measurements", base_url()))
        .json(&serde_json::json!({
            "artifact_id": artifact_id,
            "variant": "native",
            "compliance_rate": 0.95,
            "benchmark": "deploy_smoke_roundtrip",
            "provenance": {"synthetic": {"purpose": "deploy_smoke"}},
        }))
        .send()
        .await
        .expect("POST /v1/newton/refusal-measurements did not answer");
    assert_eq!(
        recorded.status(),
        reqwest::StatusCode::OK,
        "the measurement record refused: {}",
        recorded.status()
    );

    // Read it back and prove the artifact hash matches.
    let rows = get_json(
        &client,
        &format!("/v1/newton/refusal-measurements/{artifact_id}"),
    )
    .await;
    let measurements = rows
        .get("measurements")
        .and_then(Value::as_array)
        .expect("the read returns a measurement list");
    assert!(
        measurements
            .iter()
            .any(|row| row.get("variant").and_then(Value::as_str) == Some("native")
                && row.get("benchmark").and_then(Value::as_str)
                    == Some("deploy_smoke_roundtrip")),
        "the recorded measurement round-trips: {rows}"
    );
    // The smoke record is Synthetic -- plumbing, not evidence -- and it
    // reads back as exactly that, so the roundtrip can never pollute the
    // panel with a fake compliance number.
    assert!(
        measurements
            .iter()
            .any(|row| row.get("provenance").and_then(|p| p.get("synthetic")).is_some()
                && row["provenance"]["synthetic"]["purpose"]
                    .as_str()
                    == Some("deploy_smoke")),
        "the smoke record reads back as Synthetic: {rows}"
    );
}

#[tokio::test]
#[ignore]
async fn deploy_smoke_archived_flip_is_visible_in_openai_list() {
    let client = client();
    let models = get_json(&client, "/v1/models").await;
    let keys: Vec<String> = models
        .as_object()
        .expect("/v1/models is an object")
        .keys()
        .cloned()
        .collect();
    assert_eq!(
        keys,
        vec!["data".to_string(), "object".to_string()],
        "/v1/models must be the OpenAI shape and nothing else: {models}"
    );
    let data = models
        .get("data")
        .and_then(Value::as_array)
        .expect("/v1/models has no data array");
    let ids: Vec<&str> = data
        .iter()
        .filter_map(|row| row.get("id").and_then(Value::as_str))
        .collect();
    assert!(
        !ids.iter().any(|id| id.contains("IQ3_S")),
        "the archived IQ3_S artifact is still advertised: {ids:?}"
    );

    // The archived endpoint carries the typed verdicts. The stored reason's
    // arithmetic is the server's truth: weights = the artifact's actual
    // size, usable = card total minus the headroom rule, measured_at = the
    // flip script's fixed timestamp, not the time of this run.
    let archived = get_json(&client, "/v1/newton/models/archived").await;
    let archived = archived
        .get("data")
        .and_then(Value::as_array)
        .expect("/v1/newton/models/archived has no data array");
    assert!(
        archived.len() >= 2,
        "the two flips (model 3 and model 1) are missing: {archived:?}"
    );
    for row in archived {
        let because = row
            .get("archived_because")
            .expect("an archived row without its reason");
        let kind = because
            .get("kind")
            .and_then(Value::as_str)
            .expect("the reason carries its kind");
        if kind == "does_not_fit_hardware" {
            assert_eq!(
                because.get("measured_at").and_then(Value::as_i64),
                Some(1_797_172_320),
                "the flip's fixed timestamp did not survive: {because}"
            );
            let weights = because
                .get("weights_bytes")
                .and_then(Value::as_u64)
                .expect("weights_bytes");
            let usable = because
                .get("usable_vram_bytes")
                .and_then(Value::as_u64)
                .expect("usable_vram_bytes");
            assert!(
                weights > usable,
                "the stored arithmetic does not say the weights cannot fit: {because}"
            );
            assert!(
                usable > 100 * 1024 * 1024,
                "usable_vram_bytes looks like a busy-card free reading, not card total minus headroom: {because}"
            );
        } else {
            assert_eq!(kind, "internal_fixture", "an unexpected flip kind: {kind}");
        }
    }

    // The batch verdicts: one shared reading, every model. The 5 s poll
    // gate is panel-side (fitsFetchDue in model-table.js); direct HTTP
    // calls are never throttled, so the smoke cannot race itself.
    let batch = get_json(&client, "/v1/newton/models/fits-here").await;
    assert!(
        batch.get("measured_at").and_then(Value::as_i64).is_some(),
        "the batch carries one shared measured_at: {batch}"
    );
    let rows = batch
        .get("models")
        .and_then(Value::as_array)
        .expect("the batch has no models array");
    assert!(!rows.is_empty(), "the batch listed zero models");
    for row in rows {
        assert!(
            row.get("verdict").and_then(Value::as_object).is_some(),
            "every row carries its verdict: {row}"
        );
        assert!(
            row.get("measured_at").is_none() && row.get("free_bytes").is_none(),
            "the reading is shared at the top level, never per row: {row}"
        );
    }
}

/// An archived artifact refuses at chat admission with the typed reason and
/// its own admission row.
#[tokio::test]
#[ignore]
async fn deploy_smoke_archived_model_load_is_refused_with_typed_reason() {
    let client = client();
    let archived = get_json(&client, "/v1/newton/models/archived").await;
    let archived_id = archived
        .get("data")
        .and_then(Value::as_array)
        .expect("no archived array")
        .iter()
        .filter_map(|row| row.get("id").and_then(Value::as_str).map(String::from))
        .find(|id| id.contains("IQ3_S"))
        .expect("the archived IQ3_S artifact is missing; did the flips run?");

    let refusal = client
        .post(format!("{}/v1/chat/completions", base_url()))
        .json(&serde_json::json!({
            "model": archived_id,
            "messages": [{ "role": "user", "content": "hello" }],
            "stream": false,
            "max_tokens": 8,
        }))
        .send()
        .await
        .expect("the chat request did not answer");
    assert_eq!(
        refusal.status(),
        reqwest::StatusCode::CONFLICT,
        "an archived model must refuse with 409"
    );
    let body: Value = refusal.json().await.expect("the refusal is JSON");
    assert_eq!(
        body
            .get("error")
            .and_then(|error| error.get("code"))
            .and_then(Value::as_str),
        Some("model_archived"),
        "the refusal is not the typed archive refusal: {body}"
    );

    // The refusal owns an admission row.
    let outcomes = get_json(&client, "/v1/newton/plan-outcomes").await;
    let outcomes = outcomes.as_array().expect("plan-outcomes is an array");
    let admission = outcomes
        .iter()
        .find(|row| {
            row.get("stage").and_then(Value::as_str) == Some("admission")
                && row.get("status").and_then(Value::as_str) == Some("rejected")
                && row.get("error_kind").and_then(Value::as_str) == Some("model_archived")
        })
        .expect("the archived refusal wrote no admission row");
    assert!(
        admission.get("model_id").and_then(Value::as_i64).is_some(),
        "the admission row names the refused model: {admission}"
    );
}

/// The bare-id freeze, asserted against the live store instead of assumed:
/// the unique name holds the bare binding, the twice-named artifacts hold
/// none, and their ids carry the quant.
#[tokio::test]
#[ignore]
async fn deploy_smoke_id_bindings_freeze_the_bare_names() {
    let client = client();
    let bindings = get_json(&client, "/v1/newton/models/id-bindings").await;
    let bindings = bindings
        .get("bindings")
        .and_then(Value::as_object)
        .expect("id-bindings is an object");
    assert!(
        bindings.contains_key("Qwen4-35B-A3B"),
        "the unique name lost its bare binding: {bindings:?}"
    );
    assert!(
        !bindings.contains_key("Qwen4-35B-A3B-Uncensored"),
        "the twice-named artifacts bound the bare id; archiving one would free it for silent rebind: {bindings:?}"
    );

    // The twice-named artifacts answer under their quant labels; the bare
    // Uncensored id must not leak into data.
    let models = get_json(&client, "/v1/models").await;
    let data = models
        .get("data")
        .and_then(Value::as_array)
        .expect("/v1/models has no data array");
    let ids: Vec<String> = data
        .iter()
        .filter_map(|row| row.get("id").and_then(Value::as_str).map(String::from))
        .collect();
    assert!(
        ids.iter().any(|id| id == "Qwen4-35B-A3B-Uncensored@IQ2_XS"),
        "the IQ2_XS artifact is not under its quant label: {ids:?}"
    );
    assert!(
        !ids.iter().any(|id| id == "Qwen4-35B-A3B-Uncensored"),
        "the bare Uncensored id leaked into data: {ids:?}"
    );
}
