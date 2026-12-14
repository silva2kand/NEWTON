//! The `strata_poly` adapter's API-side wiring: the prompt codec over the
//! pack's verified BPE, and the launcher's registration decision. The
//! adapter never encodes with anything unverified, so the codec is built
//! only from a tokenizer the pack identity check already accepted.

use std::sync::Arc;

use newton_backends::strata_poly::{DecodeBuffer, PromptCodec};
use newton_models::bpe::Bpe;

/// The pack's BPE, as the adapter's codec.
pub struct PackCodec {
    pub bpe: Arc<Bpe>,
}

impl PromptCodec for PackCodec {
    fn encode(&self, text: &str) -> Result<Vec<u32>, String> {
        self.bpe.encode(text).map_err(|error| error.to_string())
    }

    fn id_bytes(&self, id: u32) -> Result<Vec<u8>, String> {
        self.bpe.token_bytes(id).map_err(|error| error.to_string())
    }
}

/// The codec factory the backend holds: at load time it reads the GGUF's
/// own tokenizer metadata, verifies it field-by-field against the pack's
/// tokenizer files (`verify_pack_tokenizer`), and builds the BPE over the
/// pack's regex. A disagreement is a load refusal, never a silent choice.
pub fn pack_codec_factory(
    pack_root: std::path::PathBuf,
) -> impl Fn(&std::path::Path) -> Result<Arc<dyn PromptCodec>, String> + Send + Sync {
    move |gguf: &std::path::Path| {
        let info = newton_models::read_gguf_info(gguf).map_err(|error| error.to_string())?;
        let Some(parts) = info.tokenizer_parts else {
            return Err(format!(
                "the GGUF {} carries no tokenizer metadata; the pack cannot be verified against it",
                gguf.display()
            ));
        };
        newton_models::bpe::verify_pack_tokenizer(&parts, &pack_root)
            .map_err(|error| error.to_string())?;
        // The GGUF's pre name is not always pinned (Qwen4's `qwen4` is the
        // case that motivated the rule): the pack's tokenizer.json is then
        // authoritative, and the codec builds with the pack's own pattern
        // -- the pack wins, its ids are what the engine was trained
        // against.
        let bpe = match newton_models::bpe::Bpe::from_parts(&parts) {
            Ok(bpe) => bpe,
            Err(parts_error) => {
                let manifest =
                    std::fs::read_to_string(pack_root.join("tokenizer.json")).map_err(|error| {
                        format!(
                            "the GGUF's pre name is unpinned and the pack's tokenizer.json                              cannot be read: {error} (underlying: {parts_error})"
                        )
                    })?;
                let value: serde_json::Value = serde_json::from_str(&manifest)
                    .map_err(|error| format!("the pack's tokenizer.json does not parse: {error}"))?;
                let pattern = newton_models::bpe::pattern_from_tokenizer_json(&value)
                    .map_err(|error| error.to_string())?
                    .ok_or_else(|| {
                        "the pack's tokenizer.json supplies no pre-tokenizer pattern".to_string()
                    })?;
                newton_models::bpe::Bpe::from_pattern(&parts, &pattern)
                    .map_err(|error| error.to_string())?
            }
        };
        Ok(Arc::new(PackCodec { bpe: Arc::new(bpe) }) as Arc<dyn PromptCodec>)
    }
}

/// The launcher's registration decision for `strata_poly`. The backend
/// registers only when BOTH roots resolve: the engine root must hold a
/// discoverable `strata-poly.exe` and the pack root must be a directory. An
/// install with one root missing is a typed startup failure
/// (`strata_poly_install_incomplete`), never an adapter bug at first load;
/// with neither root configured the install simply is not there and nothing
/// registers.
#[derive(Debug, Clone, PartialEq)]
pub enum StrataRegistration {
    Registered {
        engine_root: std::path::PathBuf,
        pack_root: std::path::PathBuf,
    },
    InstallIncomplete {
        detail: String,
    },
    NotConfigured,
}

pub fn strata_registration(
    engine_root: Option<&std::path::Path>,
    pack_root: Option<&std::path::Path>,
) -> StrataRegistration {
    match (engine_root, pack_root) {
        (None, None) => StrataRegistration::NotConfigured,
        (engine_root, pack_root) => {
            let engine_ok = engine_root
                .map(|root| {
                    newton_backends::strata_poly::discover_engine(&[root.to_path_buf()]).is_ok()
                })
                .unwrap_or(false);
            let pack_ok = pack_root.map(|root| root.is_dir()).unwrap_or(false);
            match (engine_ok, pack_ok) {
                (true, true) => StrataRegistration::Registered {
                    engine_root: engine_root.expect("checked").to_path_buf(),
                    pack_root: pack_root.expect("checked").to_path_buf(),
                },
                (false, true) => StrataRegistration::InstallIncomplete {
                    detail: format!(
                        "the pack root is configured but no strata-poly.exe with a readable BUILD.json was found under {}",
                        engine_root
                            .map(|root| root.display().to_string())
                            .unwrap_or_default()
                    ),
                },
                (true, false) => StrataRegistration::InstallIncomplete {
                    detail: format!(
                        "the engine root is configured but the pack root {} is not a directory",
                        pack_root
                            .map(|root| root.display().to_string())
                            .unwrap_or_default()
                    ),
                },
                (false, false) => StrataRegistration::InstallIncomplete {
                    detail: "neither strata root resolves".to_string(),
                },
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_streaming_decode_holds_a_split_multibyte_character() {
        // A two-byte character split across two token ids must hold its
        // partial bytes until the rest arrives: the stream never shows a
        // replacement character the next token would have repaired.
        let mut decode = DecodeBuffer::default();
        assert_eq!(decode.push_bytes(&[0xC3]), "", "the partial byte holds");
        assert_eq!(
            decode.push_bytes(&[0xA9]),
            "é",
            "the held half completed the character"
        );
        assert_eq!(decode.push_bytes(b"x"), "x");
        assert_eq!(
            decode.push_bytes(&[0xFF]),
            "\u{FFFD}",
            "invalid bytes go out lossily"
        );
        assert_eq!(decode.push_bytes(b"y"), "y");
        assert_eq!(
            decode.push_bytes("é".as_bytes()),
            "é",
            "a complete sequence emits whole"
        );
    }

    #[test]
    fn strata_poly_registration_requires_both_roots() {
        // The engine without the pack: a typed startup failure, named --
        // the first strata_poly load on a machine with the pack but no
        // engine binary must not look like an adapter bug.
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/test-tmp");
        std::fs::create_dir_all(&root).unwrap();
        let unique = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let engine_tree = root.join(format!("strata-reg-engine-{}-{unique}", std::process::id()));
        let engine_dir = engine_tree.join("engine-poly");
        std::fs::create_dir_all(&engine_dir).unwrap();
        std::fs::write(engine_dir.join("strata-poly.exe"), b"binary").unwrap();
        std::fs::write(
            engine_dir.join("BUILD.json"),
            r#"{"version": "0.1.66", "src": "da0e075dee237a14"}"#,
        )
        .unwrap();
        let pack = root.join(format!("strata-reg-pack-{}-{unique}", std::process::id()));
        std::fs::create_dir_all(&pack).unwrap();

        // Engine present, pack absent: typed, at startup.
        match strata_registration(Some(&engine_tree), Some(&pack.join("missing"))) {
            StrataRegistration::InstallIncomplete { detail } => {
                assert!(detail.contains("not a directory"), "{detail}");
            }
            other => panic!("the partial install must be InstallIncomplete: {other:?}"),
        }
        // Pack present, engine absent: same.
        match strata_registration(Some(&root.join("no-such-engine")), Some(&pack)) {
            StrataRegistration::InstallIncomplete { .. } => {}
            other => panic!("the partial install must be InstallIncomplete: {other:?}"),
        }
        // Both present: registered.
        assert!(matches!(
            strata_registration(Some(&engine_tree), Some(&pack)),
            StrataRegistration::Registered { .. }
        ));
        // Neither configured: not registered, no error.
        assert_eq!(
            strata_registration(None, None),
            StrataRegistration::NotConfigured
        );
        std::fs::remove_dir_all(&engine_tree).ok();
        std::fs::remove_dir_all(&pack).ok();
    }
}
