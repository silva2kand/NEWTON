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
