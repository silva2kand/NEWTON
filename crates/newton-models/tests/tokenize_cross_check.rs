//! The `/tokenize` cross-check: the engine is the ground truth for ids. The
//! local BPE must produce identical ids for identical strings, or everything
//! `GEN` receives is wrong in a way that looks like a quality regression.
//!
//! The test is `#[ignore]`d because it needs a live llama-server serving the
//! target GGUF. Mandatory once on the target GGUF before the `strata_poly`
//! adapter is declared usable (RFC 0013 §5.2); optional to rerun after.
//!
//! Run: start llama-server with the target GGUF on any port, dump
//! `/tokenize` results for the pinned samples to a JSON file shaped
//! `{"gguf": "<path>", "samples": [{"text": "...", "ids": [..]}]}`, then
//! `NEWTON_CROSSCHECK_JSON=<file> cargo test -p newton-models
//! --test tokenize_cross_check -- --ignored`.

use std::path::PathBuf;

use newton_models::{bpe::Bpe, read_gguf_info};

#[test]
#[ignore]
fn tokenize_cross_check_against_llama_server_on_the_target_gguf() {
    let Some(path) = std::env::var_os("NEWTON_CROSSCHECK_JSON").map(PathBuf::from) else {
        panic!(
            "set NEWTON_CROSSCHECK_JSON to the dumped /tokenize results; \
             this test runs against a live llama-server dump"
        );
    };
    let dump: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&path).expect("read the dump"))
            .expect("the dump is JSON");
    let gguf_path = dump["gguf"].as_str().expect("the dump names the gguf");
    let info = read_gguf_info(std::path::Path::new(gguf_path)).expect("read the gguf");
    let parts = info.tokenizer_parts.expect("the gguf carries tokenizer metadata");
    let bpe = Bpe::from_parts(&parts).expect("the target gguf counts locally");

    let samples = dump["samples"].as_array().expect("samples");
    assert!(!samples.is_empty(), "the dump has no samples");
    let mut mismatches = Vec::new();
    for sample in samples {
        let text = sample["text"].as_str().expect("sample text");
        let server_ids: Vec<u32> = sample["ids"]
            .as_array()
            .expect("sample ids")
            .iter()
            .map(|id| id.as_u64().expect("integer id") as u32)
            .collect();
        let local = bpe.encode(text).expect("local encode");
        if local != server_ids {
            mismatches.push(format!(
                "MISMATCH for {text:?}:\n  server: {server_ids:?}\n  local:  {local:?}"
            ));
        }
    }
    assert!(
        mismatches.is_empty(),
        "the local BPE disagrees with llama-server on {} of {} samples:\n{}",
        mismatches.len(),
        samples.len(),
        mismatches.join("\n")
    );
}

/// Print a GGUF's pre-tokenizer identity (model type and `pre` name) with
/// Newton's own reader. Probe: `NEWTON_GGUF_PROBE=<path> cargo test -p
/// newton-models --test tokenize_cross_check -- --ignored gguf_pre`.
#[test]
#[ignore]
fn print_gguf_pre_tokenizer_identity() {
    let path = std::env::var_os("NEWTON_GGUF_PROBE")
        .map(PathBuf::from)
        .expect("set NEWTON_GGUF_PROBE to the gguf path");
    let info = read_gguf_info(&path).expect("read the gguf");
    let parts = info.tokenizer_parts.as_ref().expect("tokenizer metadata");
    println!(
        "model={:?} pre={:?} tokens={} merges={} added={}",
        parts.model,
        parts.pre,
        parts.tokens.len(),
        parts.merges.len(),
        parts.added_tokens.len()
    );
    println!(
        "counts_locally (gguf_with_bpe): {}",
        newton_models::bpe::counts_locally(parts)
    );
}

/// The per-prompt cost of local counting with a lookahead pre-tokenizer.
/// `counts_locally = true` means every `strata_poly` prompt pays this and
/// the 80 percent gate does not apply, so the number is recorded in RFC
/// 0013 §5.2. Runs against the repo's target GGUF; no server needed.
#[test]
fn bpe_count_time_on_a_75k_prompt_is_measured() {
    let gguf = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../data/models/qwen2.5-3b-instruct-q4_k_m.gguf");
    let info = read_gguf_info(&gguf).expect("read the target gguf");
    let parts = info.tokenizer_parts.expect("tokenizer metadata");
    let bpe = Bpe::from_parts(&parts).expect("the target gguf counts locally");

    let unit = "The scheduler derives what memory actually holds, and the admission gate refuses a load the card cannot hold; the agent loop carries tens of thousands of tokens of system prompt. ";
    let text = unit.repeat(2_300);
    let start = std::time::Instant::now();
    let ids = bpe.encode(&text).expect("encode");
    let elapsed = start.elapsed();
    println!(
        "counted {} tokens from {} chars in {:.1} ms ({:.0} tok/ms)",
        ids.len(),
        text.len(),
        elapsed.as_secs_f64() * 1000.0,
        ids.len() as f64 / (elapsed.as_secs_f64() * 1000.0)
    );
    assert!(ids.len() > 70_000, "the prompt must be in the 75k class: {}", ids.len());
}

/// The Qwen4 pack measurement: the adapter's `counts_locally = true`
/// declaration for the Qwen4 path is a blocker until this number exists.
/// The Qwen4 pack's regex (`\p{M}`, single-digit grouping) is structurally
/// different from qwen2's, so the qwen2.5 number does not transfer.
/// `NEWTON_QWEN4_GGUF` and `NEWTON_QWEN4_PACK_JSON` override the defaults.
#[test]
#[ignore]
fn qwen4_pack_counts_a_75k_prompt_and_round_trips_combining_marks() {
    let gguf = std::env::var_os("NEWTON_QWEN4_GGUF")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            PathBuf::from(r"D:\AI\PolyStrata-data\models\qwen4-UD-IQ2_XS\Qwen4-35B-A3B-UD-IQ2_XS-00001-of-00002.gguf")
        });
    let pack = std::env::var_os("NEWTON_QWEN4_PACK_JSON")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            PathBuf::from(r"D:\AI\strata-models\packs\qwen4-35b-a3b-balanced\tokenizer-hf\tokenizer.json")
        });
    let info = read_gguf_info(&gguf).expect("read the qwen4 gguf");
    let parts = info.tokenizer_parts.expect("qwen4 gguf tokenizer metadata");
    let pack_json = std::fs::read_to_string(&pack).expect("read the pack tokenizer.json");
    let value: serde_json::Value =
        serde_json::from_str(&pack_json).expect("the pack tokenizer.json parses");
    // The pack wins: its regex is what the ids were trained against.
    let pattern = newton_models::bpe::pattern_from_tokenizer_json(&value)
        .expect("the pack pre-tokenizer is readable")
        .expect("the pack declares a pre-tokenizer");
    let bpe = Bpe::from_pattern(&parts, &pattern).expect("the qwen4 pack builds a BPE");

    // Round-trip on real text with combining marks: the \p{M} class exists
    // for exactly these, and qwen2's regex would never surface them.
    let marked = [
        "cafe\u{0301} na\u{00ef}ve d\u{00e9}j\u{00e0}",          // Latin combining acute
        "\u{0939}\u{093f}\u{0928}\u{094d}\u{0926}\u{0940}",       // Devanagari with virama
        "\u{0645}\u{064f}\u{062d}\u{064e}\u{0645}\u{064e}\u{0651}\u{062f}\u{064c}", // Arabic harakat
        "\u{01b0}\u{0323}\u{0316}a\u{0301}",                      // stacked marks
        "NFD: a\u{0308}o\u{0308}u\u{0308}",
    ];
    for text in marked {
        let ids = bpe.encode(text).expect("qwen4 encodes combining marks");
        assert_eq!(
            bpe.decode(&ids).unwrap(),
            text,
            "qwen4 round trip failed for {text:?}"
        );
    }

    let unit = "The scheduler derives what memory actually holds, and the admission gate refuses a load the card cannot hold; the agent loop carries tens of thousands of tokens of system prompt. ";
    let text = unit.repeat(2_300);
    let start = std::time::Instant::now();
    let ids = bpe.encode(&text).expect("encode");
    let elapsed = start.elapsed();
    println!(
        "qwen4 pack: counted {} tokens from {} chars in {:.1} ms ({:.0} tok/ms)",
        ids.len(),
        text.len(),
        elapsed.as_secs_f64() * 1000.0,
        ids.len() as f64 / (elapsed.as_secs_f64() * 1000.0)
    );
    assert!(ids.len() > 70_000, "the prompt must be in the 75k class: {}", ids.len());
}
