//! The DFlash2 losslessness check, and the determinism baseline it needs.
//!
//! Both tests are `#[ignore]`d on purpose: they need artifacts this machine
//! does not have (a llama-server build whose `--spec-type` lists
//! `draft-dflash2`, and the DFlash2 drafter GGUF). Writing the check now means
//! the day a build lands it runs by un-ignoring, not by writing a new test
//! against a moving binary.
//!
//! Shape of the check: three greedy runs with drafting off, three with
//! DFlash2 on, at `--temp 0 --top-k 1`:
//!
//! 1. **Determinism baseline:** each triplet must be internally identical. If
//!    llama.cpp at temp 0 is already non-deterministic, losslessness has no
//!    baseline and the verdict is `lossless_verified: None` with that reason --
//!    not a fabricated pass.
//! 2. **Losslessness:** the drafting-off stream must equal the DFlash2 stream.
//!
//! The determinism baseline is **engine-specific**. `strata-poly 0.1.66` at
//! temp 0 produced three different streams (`deterministic_at_temp_zero:
//! false`), and that finding does not transfer: it was that engine's MTP
//! drafter, not llama.cpp's standard sampling path.

use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

/// The artifacts the check needs.
const NEEDED_BUILD: &str = "a llama-server build whose --spec-type lists draft-dflash2";
const NEEDED_DRAFTER: &str = "the DFlash2 drafter GGUF (--model-draft)";

fn llama_server() -> PathBuf {
    std::env::var("NEWTON_LLAMA_SERVER").map(PathBuf::from).unwrap_or_else(|_| {
        PathBuf::from(r"C:\Users\Silva\WorkSpace\spark-x25\bin-b10872\llama-server.exe")
    })
}

fn target_model() -> Option<PathBuf> {
    std::env::var("NEWTON_DFLASH2_TARGET").ok().map(PathBuf::from)
}

fn drafter() -> Option<PathBuf> {
    std::env::var("NEWTON_DFLASH2_DRAFTER").ok().map(PathBuf::from)
}

/// What the installed build accepts for `--spec-type`, read from its own help.
fn spec_types(server: &Path) -> Result<Vec<String>, String> {
    let output = Command::new(server)
        .arg("--help")
        .output()
        .map_err(|error| format!("cannot run {}: {error}", server.display()))?;
    let text = format!(
        "{}{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    let line = text
        .lines()
        .find(|line| line.starts_with("--spec-type"))
        .ok_or_else(|| "the build has no --spec-type flag".to_string())?;
    Ok(line
        .trim_start_matches("--spec-type")
        .split(',')
        .map(|value| value.trim().to_string())
        .filter(|value| !value.is_empty())
        .collect())
}

/// Why the check cannot run here, or None when it can. The message names the
/// artifacts rather than saying "ignored".
fn missing_artifacts() -> Option<String> {
    let server = llama_server();
    if !server.exists() {
        return Some(format!(
            "missing: {} (no build at {})",
            NEEDED_BUILD,
            server.display()
        ));
    }
    match spec_types(&server) {
        Ok(types) if types.iter().any(|value| value == "draft-dflash2") => {}
        Ok(types) => {
            return Some(format!(
                "missing: {} ({} accepts {})",
                NEEDED_BUILD,
                server.display(),
                types.join(",")
            ))
        }
        Err(error) => return Some(format!("missing: {} ({error})", NEEDED_BUILD)),
    }
    let Some(drafter) = drafter() else {
        return Some(format!(
            "missing: {} (set NEWTON_DFLASH2_DRAFTER)",
            NEEDED_DRAFTER
        ));
    };
    if !drafter.exists() {
        return Some(format!("missing: {} at {}", NEEDED_DRAFTER, drafter.display()));
    }
    if target_model().is_none() {
        return Some("missing: NEWTON_DFLASH2_TARGET (the model to draft against)".to_string());
    }
    None
}

#[test]
fn the_check_reports_the_missing_artifact_rather_than_saying_ignored() {
    match missing_artifacts() {
        Some(message) => {
            println!("skip: {message}");
            assert!(
                message.starts_with("missing:"),
                "the skip message must name what is missing: {message}"
            );
        }
        None => println!("both artifacts are present; the check can run with --ignored"),
    }
}

fn free_port() -> u16 {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("a free port");
    let port = listener.local_addr().expect("the bound address").port();
    drop(listener);
    port
}

struct ServerGuard {
    child: Child,
    port: u16,
    log: Arc<Mutex<String>>,
}

impl Drop for ServerGuard {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

/// Start llama-server on a free port and wait for its own `/health` to say ok.
/// The client is reqwest, not a hand-rolled socket reader: llama.cpp answers
/// with `Keep-Alive`, so a reader that waits for EOF hangs instead of reading
/// the body.
async fn start_server(model: &Path, spec_args: &[String]) -> ServerGuard {
    let port = free_port();
    let mut child = Command::new(llama_server())
        .arg("--model")
        .arg(model)
        .arg("--port")
        .arg(port.to_string())
        .arg("--host")
        .arg("127.0.0.1")
        .arg("--ctx-size")
        .arg("2048")
        .arg("--n-gpu-layers")
        .arg("0")
        .args(spec_args)
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()
        .expect("llama-server starts");
    let log = Arc::new(Mutex::new(String::new()));
    if let Some(stderr) = child.stderr.take() {
        let sink = log.clone();
        std::thread::spawn(move || {
            use std::io::{BufRead, BufReader};
            let mut reader = BufReader::new(stderr);
            let mut line = String::new();
            while reader.read_line(&mut line).unwrap_or(0) > 0 {
                if let Ok(mut tail) = sink.lock() {
                    tail.push_str(&line);
                    if tail.len() > 8000 {
                        let cut = tail.len() - 8000;
                        *tail = tail[cut..].to_string();
                    }
                }
                line.clear();
            }
        });
    }
    let mut guard = ServerGuard { child, port, log };
    let client = reqwest::Client::new();
    let health = format!("http://127.0.0.1:{}/health", guard.port);
    let deadline = Instant::now() + Duration::from_secs(300);
    while Instant::now() < deadline {
        if let Ok(response) = client.get(&health).send().await {
            if response.status().is_success() {
                // llama.cpp's shape is {"status":"ok"}; a bare socket accept is
                // not readiness, and a stranger service on a colliding port
                // answers a different body.
                if let Ok(body) = response.text().await {
                    if body.contains("\"status\"") && body.contains("\"ok\"") {
                        return guard;
                    }
                }
            }
        }
        if let Some(status) = guard.child.try_wait().ok().flatten() {
            let tail = guard.log.lock().map(|log| log.clone()).unwrap_or_default();
            panic!("llama-server exited ({status}) before becoming ready:\n{tail}");
        }
        tokio::time::sleep(Duration::from_millis(200)).await;
    }
    let tail = guard.log.lock().map(|log| log.clone()).unwrap_or_default();
    panic!("llama-server did not report /health ok within 300 s:\n{tail}");
}

/// One greedy completion. A completion that produced nothing is a harness
/// failure, never a pass: an empty string compares equal to an empty string.
async fn greedy_completion(port: u16, prompt: &str, n_predict: u32) -> String {
    let body = serde_json::json!({
        "prompt": prompt,
        "n_predict": n_predict,
        "temperature": 0.0,
        "top_k": 1,
        "top_p": 1.0,
        "seed": 42,
        "cache_prompt": false,
        "stream": false,
    });
    let response = reqwest::Client::new()
        .post(format!("http://127.0.0.1:{port}/completion"))
        .json(&body)
        .timeout(Duration::from_secs(600))
        .send()
        .await
        .expect("the completion request is answered");
    let status = response.status();
    let raw = response.text().await.expect("the body is read");
    assert!(status.is_success(), "the completion failed ({status}): {raw}");
    let value: serde_json::Value =
        serde_json::from_str(&raw).unwrap_or_else(|error| panic!("not a JSON body ({error}): {raw}"));
    let content = value["content"]
        .as_str()
        .unwrap_or_else(|| panic!("the completion carries no content: {value}"));
    assert!(
        !content.trim().is_empty(),
        "the completion is empty, so the harness measured nothing: {value}"
    );
    content.to_string()
}

async fn three_runs(model: &Path, spec_args: &[String]) -> [String; 3] {
    let server = start_server(model, spec_args).await;
    let prompt = "Count from one to twenty in words.";
    let runs = [
        greedy_completion(server.port, prompt, 48).await,
        greedy_completion(server.port, prompt, 48).await,
        greedy_completion(server.port, prompt, 48).await,
    ];
    drop(server);
    runs
}

/// The baseline alone, which needs no drafter: three greedy runs of one model
/// with drafting off. This is the measurement the DFlash2 check rests on, and
/// it is engine-specific -- llama.cpp's standard sampling path is expected to
/// be deterministic at temp 0, while `strata-poly 0.1.66` was not.
///
/// Run with `NEWTON_BASELINE_MODEL=<file.gguf>` and:
/// `cargo test -p newton-backends --test dflash2_lossless -- --ignored baseline`
#[tokio::test]
#[ignore = "needs NEWTON_BASELINE_MODEL, a GGUF this build can load"]
async fn llama_cpp_temp_zero_baseline_is_three_identical_runs() {
    let model = std::env::var("NEWTON_BASELINE_MODEL")
        .map(PathBuf::from)
        .expect("set NEWTON_BASELINE_MODEL to a GGUF");
    assert!(model.exists(), "no model at {}", model.display());
    let runs = three_runs(&model, &["--spec-type".to_string(), "none".to_string()]).await;
    println!(
        "run 1: {:?}\nrun 2: {:?}\nrun 3: {:?}",
        runs[0], runs[1], runs[2]
    );
    assert!(
        runs[0] == runs[1] && runs[1] == runs[2],
        "llama.cpp at --temp 0 --top-k 1 is not deterministic on this build"
    );
}

/// The check itself. Ignored until both artifacts exist; run with
/// `cargo test -p newton-backends --test dflash2_lossless -- --ignored dflash2_lossless`.
#[tokio::test]
#[ignore = "needs a llama-server build with --spec-type draft-dflash2 and the DFlash2 drafter GGUF"]
async fn dflash2_lossless_check_three_greedy_runs() {
    if let Some(missing) = missing_artifacts() {
        panic!("cannot run the check: {missing}");
    }
    let model = target_model().expect("checked above");
    let drafter = drafter().expect("checked above");

    // 1. The baseline: drafting off must be three-identical at temp 0. If it is
    //    not, losslessness has no baseline and no verdict is claimed.
    let plain = three_runs(&model, &["--spec-type".to_string(), "none".to_string()]).await;
    assert!(
        plain[0] == plain[1] && plain[1] == plain[2],
        "llama.cpp at temp 0 is not deterministic on this build/model: no baseline, so \
         lossless_verified stays None\n{:?}",
        plain
    );

    // 2. The same three runs with DFlash2 drafting on.
    let drafted = three_runs(
        &model,
        &[
            "--spec-type".to_string(),
            "draft-dflash2".to_string(),
            "--model-draft".to_string(),
            drafter.display().to_string(),
        ],
    )
    .await;
    assert!(
        drafted[0] == drafted[1] && drafted[1] == drafted[2],
        "the DFlash2 runs are not deterministic at temp 0: {:?}",
        drafted
    );

    // 3. Losslessness: the same stream with and without the drafter.
    assert_eq!(
        plain[0], drafted[0],
        "the drafting-off and DFlash2 streams differ, so the advertised losslessness does \
         not hold on this build"
    );
}
