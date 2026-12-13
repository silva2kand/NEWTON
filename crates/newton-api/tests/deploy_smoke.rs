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
/// answered locally and never called a backend /tokenize. When the card is
/// held, the chat test's load is refused at admission and the newest row is
/// that typed refusal instead — also a row the pipeline wrote, so accept
/// either. The row closes a beat after the HTTP answer, so poll for it
/// instead of racing it.
#[tokio::test]
#[ignore]
async fn newest_row_says_estimated() {
    let client = client();
    for _ in 0..10 {
        let outcomes = get_json(&client, "/v1/newton/plan-outcomes").await;
        let rows = outcomes.as_array().expect("plan-outcomes is not an array");
        if let Some(newest) = rows.first() {
            match newest.get("count_method").and_then(Value::as_str) {
                Some("estimated") => return,
                other => {
                    let outcome = newest.get("outcome").and_then(Value::as_str);
                    let error_kind = newest.get("error_kind").and_then(Value::as_str);
                    if outcome == Some("rejected") && error_kind == Some("insufficient_vram") {
                        eprintln!(
                            "NOTE: the newest row is the typed insufficient_vram \
                             refusal from the held-card load, not a chat row"
                        );
                        return;
                    }
                    eprintln!("newest row count_method is {other:?}; polling for the chat row");
                }
            }
        }
        tokio::time::sleep(Duration::from_secs(1)).await;
    }
    let outcomes = get_json(&client, "/v1/newton/plan-outcomes").await;
    panic!("the newest outcome row never said count_method estimated: {outcomes:?}");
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
