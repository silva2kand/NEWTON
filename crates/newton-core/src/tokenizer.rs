//! Tokenizer identity for speculative decoding compatibility.
//!
//! A draft model must share the exact token list of its target. `vocab_size`
//! alone is not proof: two different token lists can have the same size. The
//! hash makes the check exact, and the model type and size make a mismatch
//! diagnosable.
//!
//! The hash format is versioned. `tokenizer_hash` is `v1:<hex>` and covers the
//! token list, token types, merges and added tokens. `special_tokens_hash` is
//! `v1:<hex>` and covers BOS, EOS, PAD and UNK. Added tokens are not repeated
//! in the special-token hash.

use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TokenizerHashVersion {
    V1,
    /// A versioned hash with another number, for example `v2:`.
    Other(u32),
    /// No version prefix. A legacy plain hash. Not comparable to a versioned
    /// hash.
    Unknown,
}

/// Parse the version prefix. A legacy plain hash is `Unknown`; a `v2:` hash is
/// `Other(2)` and is incompatible with `V1`.
pub fn hash_version(hash: &str) -> TokenizerHashVersion {
    let Some((version, _)) = hash.split_once(':') else {
        return TokenizerHashVersion::Unknown;
    };
    let Some(number) = version.strip_prefix('v') else {
        return TokenizerHashVersion::Unknown;
    };
    match number.parse::<u32>() {
        Ok(1) => TokenizerHashVersion::V1,
        Ok(other) => TokenizerHashVersion::Other(other),
        Err(_) => TokenizerHashVersion::Unknown,
    }
}

/// Typed import and claim warnings. Codes, not free text, so the UI and
/// autotune can read them.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TokenizerWarning {
    VocabSizeMismatch,
    TokenListMissing,
    SpecialTokensPartial,
    #[serde(rename = "tokenizer_identity_drift")]
    IdentityDrift,
}

impl TokenizerWarning {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::VocabSizeMismatch => "vocab_size_mismatch",
            Self::TokenListMissing => "token_list_missing",
            Self::SpecialTokensPartial => "special_tokens_partial",
            Self::IdentityDrift => "tokenizer_identity_drift",
        }
    }
}

/// Identity of a model's tokenizer. Every field comes from the
/// `tokenizer.ggml.*` metadata.
///
/// A `per_layer_token_embd.weight` tensor (the PLE, a per-layer token
/// embedding table used by the Qwen4 builds) is model data, not tokenizer
/// data. It never enters these fields or either hash.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct TokenizerIdentity {
    /// GGUF `tokenizer.ggml.model`, for example `gpt2`, `llama` or `bpe`.
    pub model_type: String,
    /// Always the token list length when the list is present. A separate
    /// declared size never overrides it.
    pub vocab_size: u32,
    /// `v1:<hex>`. The version is part of the value.
    pub tokenizer_hash: String,
    /// `v1:<hex>` for BOS, EOS, PAD and UNK. `None` when the file has none.
    /// A partial identity cannot enable speculative decoding.
    #[serde(default)]
    pub special_tokens_hash: Option<String>,
}

impl TokenizerIdentity {
    /// True when Newton cannot prove compatibility. This includes a legacy
    /// hash without a `v1:` prefix and a missing special-token set.
    pub fn is_partial(&self) -> bool {
        self.special_tokens_hash.is_none()
            || hash_version(&self.tokenizer_hash) != TokenizerHashVersion::V1
            || self
                .special_tokens_hash
                .as_deref()
                .is_some_and(|hash| hash_version(hash) != TokenizerHashVersion::V1)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DraftIncompatibilityReason {
    /// One or both artifacts have no stored tokenizer identity. Newton does
    /// not guess compatibility.
    TokenizerIdentityMissing,
    /// The identity exists but the special-token set is unknown.
    TokenizerIdentityPartial,
    ModelTypeMismatch,
    VocabSizeMismatch,
    /// The hash has no version or a different version. A legacy plain hash is
    /// not comparable to a versioned hash.
    TokenizerHashVersionUnsupported,
    /// Both hashes are versioned but use different versions.
    TokenizerHashVersionMismatch,
    TokenizerHashMismatch,
    SpecialTokensMismatch,
}

impl DraftIncompatibilityReason {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::TokenizerIdentityMissing => "tokenizer_identity_missing",
            Self::TokenizerIdentityPartial => "tokenizer_identity_partial",
            Self::ModelTypeMismatch => "model_type_mismatch",
            Self::VocabSizeMismatch => "vocab_size_mismatch",
            Self::TokenizerHashVersionUnsupported => "tokenizer_hash_version_unsupported",
            Self::TokenizerHashVersionMismatch => "tokenizer_hash_version_mismatch",
            Self::TokenizerHashMismatch => "tokenizer_hash_mismatch",
            Self::SpecialTokensMismatch => "special_tokens_mismatch",
        }
    }
}

/// Check that a draft artifact can share the target tokenizer. Both identities
/// must be present and equal on model type, vocabulary size, token hash and
/// special-token hash.
///
/// Legacy hashes without a `v1:` prefix are rejected with
/// `TokenizerHashVersionUnsupported`. Two legacy hashes are not equal just
/// because neither has a version.
///
/// `special_tokens_hash` rules:
/// - both `None`: the field compares equal, but the identity is partial and
///   speculative decoding is rejected with `TokenizerIdentityPartial`.
/// - one `None`, one `Some`: `SpecialTokensMismatch`.
/// - both `Some` and equal: `Ok`.
/// - both `Some` and different: `SpecialTokensMismatch`.
pub fn draft_compatible(
    target: &Option<TokenizerIdentity>,
    draft: &Option<TokenizerIdentity>,
) -> Result<(), DraftIncompatibilityReason> {
    let target = target
        .as_ref()
        .ok_or(DraftIncompatibilityReason::TokenizerIdentityMissing)?;
    let draft = draft
        .as_ref()
        .ok_or(DraftIncompatibilityReason::TokenizerIdentityMissing)?;
    if target.model_type != draft.model_type {
        return Err(DraftIncompatibilityReason::ModelTypeMismatch);
    }
    if target.vocab_size != draft.vocab_size {
        return Err(DraftIncompatibilityReason::VocabSizeMismatch);
    }
    match (
        hash_version(&target.tokenizer_hash),
        hash_version(&draft.tokenizer_hash),
    ) {
        (TokenizerHashVersion::V1, TokenizerHashVersion::V1) => {}
        (TokenizerHashVersion::Unknown, _) | (_, TokenizerHashVersion::Unknown) => {
            return Err(DraftIncompatibilityReason::TokenizerHashVersionUnsupported);
        }
        _ => return Err(DraftIncompatibilityReason::TokenizerHashVersionMismatch),
    }
    if target.tokenizer_hash != draft.tokenizer_hash {
        return Err(DraftIncompatibilityReason::TokenizerHashMismatch);
    }
    match (&target.special_tokens_hash, &draft.special_tokens_hash) {
        (None, None) => Err(DraftIncompatibilityReason::TokenizerIdentityPartial),
        (None, Some(_)) | (Some(_), None) => {
            Err(DraftIncompatibilityReason::SpecialTokensMismatch)
        }
        (Some(target_hash), Some(draft_hash)) => {
            match (hash_version(target_hash), hash_version(draft_hash)) {
                (TokenizerHashVersion::V1, TokenizerHashVersion::V1) => {}
                (TokenizerHashVersion::Unknown, _) | (_, TokenizerHashVersion::Unknown) => {
                    return Err(DraftIncompatibilityReason::TokenizerHashVersionUnsupported);
                }
                _ => return Err(DraftIncompatibilityReason::TokenizerHashVersionMismatch),
            }
            if target_hash != draft_hash {
                return Err(DraftIncompatibilityReason::SpecialTokensMismatch);
            }
            Ok(())
        }
    }
}

/// True when the model-row mirror and the artifact row disagree. The artifact
/// row is the source of truth; the caller records `identity_drift`.
pub fn tokenizer_identity_drift(
    model: &Option<TokenizerIdentity>,
    artifact: &Option<TokenizerIdentity>,
) -> bool {
    model != artifact
}

#[cfg(test)]
mod tests {
    use super::*;

    fn identity(model_type: &str, tokens: &[&str], special: Option<&str>) -> TokenizerIdentity {
        TokenizerIdentity {
            model_type: model_type.into(),
            vocab_size: tokens.len() as u32,
            tokenizer_hash: format!("v1:{}", tokens.join("\0")),
            special_tokens_hash: special.map(|value| format!("v1:{value}")),
        }
    }

    #[test]
    fn same_vocab_size_with_different_tokens_is_incompatible() {
        let target = identity("llama", &["a", "b", "c"], Some("special"));
        let draft = identity("llama", &["a", "b", "d"], Some("special"));
        assert_eq!(target.vocab_size, draft.vocab_size);
        assert_eq!(
            draft_compatible(&Some(target), &Some(draft)),
            Err(DraftIncompatibilityReason::TokenizerHashMismatch)
        );
    }

    #[test]
    fn model_type_mismatch_is_reported() {
        let target = identity("llama", &["a", "b"], Some("special"));
        let draft = identity("gpt2", &["a", "b"], Some("special"));
        assert_eq!(
            draft_compatible(&Some(target), &Some(draft)),
            Err(DraftIncompatibilityReason::ModelTypeMismatch)
        );
    }

    #[test]
    fn missing_identity_disables_speculative_decoding() {
        let target = identity("llama", &["a"], Some("special"));
        assert_eq!(
            draft_compatible(&Some(target.clone()), &None),
            Err(DraftIncompatibilityReason::TokenizerIdentityMissing)
        );
        assert_eq!(
            draft_compatible(&None, &Some(target)),
            Err(DraftIncompatibilityReason::TokenizerIdentityMissing)
        );
        assert_eq!(
            draft_compatible(&None, &None),
            Err(DraftIncompatibilityReason::TokenizerIdentityMissing)
        );
    }

    #[test]
    fn vocab_size_mismatch_is_reported() {
        let target = identity("llama", &["a", "b"], Some("special"));
        let draft = identity("llama", &["a", "b", "c"], Some("special"));
        assert_eq!(
            draft_compatible(&Some(target), &Some(draft)),
            Err(DraftIncompatibilityReason::VocabSizeMismatch)
        );
    }

    #[test]
    fn special_tokens_mismatch_is_a_rejection() {
        let target = identity("llama", &["a", "b"], Some("bos-eos-1"));
        let draft = identity("llama", &["a", "b"], Some("bos-eos-2"));
        assert_eq!(
            draft_compatible(&Some(target), &Some(draft)),
            Err(DraftIncompatibilityReason::SpecialTokensMismatch)
        );
    }

    #[test]
    fn one_missing_special_hash_is_a_mismatch() {
        let target = identity("llama", &["a", "b"], None);
        let draft = identity("llama", &["a", "b"], Some("special"));
        assert_eq!(
            draft_compatible(&Some(target), &Some(draft)),
            Err(DraftIncompatibilityReason::SpecialTokensMismatch)
        );
    }

    #[test]
    fn both_missing_special_hashes_are_partial_and_block_speculative() {
        let target = identity("llama", &["a", "b"], None);
        let draft = identity("llama", &["a", "b"], None);
        assert!(target.is_partial());
        assert_eq!(
            draft_compatible(&Some(target), &Some(draft)),
            Err(DraftIncompatibilityReason::TokenizerIdentityPartial)
        );
    }

    #[test]
    fn legacy_plain_hash_is_unsupported() {
        let mut target = identity("llama", &["a", "b"], Some("special"));
        let mut draft = identity("llama", &["a", "b"], Some("special"));
        target.tokenizer_hash = "plainhex".into();
        assert!(target.is_partial());
        assert_eq!(
            draft_compatible(&Some(target), &Some(draft.clone())),
            Err(DraftIncompatibilityReason::TokenizerHashVersionUnsupported)
        );
        draft.tokenizer_hash = "anotherplainhex".into();
        assert!(draft.is_partial());
        assert_eq!(
            draft_compatible(&Some(draft.clone()), &Some(draft)),
            Err(DraftIncompatibilityReason::TokenizerHashVersionUnsupported)
        );
    }

    #[test]
    fn different_versioned_hash_versions_are_incompatible() {
        let target = identity("llama", &["a", "b"], Some("special"));
        let mut draft = identity("llama", &["a", "b"], Some("special"));
        draft.tokenizer_hash = draft.tokenizer_hash.replacen("v1:", "v2:", 1);
        assert_eq!(
            draft_compatible(&Some(target), &Some(draft)),
            Err(DraftIncompatibilityReason::TokenizerHashVersionMismatch)
        );
    }

    #[test]
    fn same_version_different_hex_is_a_hash_mismatch() {
        let target = identity("llama", &["a", "b"], Some("special"));
        let mut draft = identity("llama", &["a", "b"], Some("special"));
        draft.tokenizer_hash = format!("v1:{}", "f".repeat(64));
        assert_eq!(
            draft_compatible(&Some(target), &Some(draft)),
            Err(DraftIncompatibilityReason::TokenizerHashMismatch)
        );
    }

    #[test]
    fn equal_identities_are_compatible() {
        let target = identity("llama", &["a", "b"], Some("special"));
        let draft = identity("llama", &["a", "b"], Some("special"));
        assert_eq!(draft_compatible(&Some(target), &Some(draft)), Ok(()));
    }

    #[test]
    fn hash_version_parses_prefixes() {
        assert_eq!(hash_version("v1:abc"), TokenizerHashVersion::V1);
        assert_eq!(
            hash_version("v2:abc"),
            TokenizerHashVersion::Other(2)
        );
        assert_eq!(hash_version("plainhex"), TokenizerHashVersion::Unknown);
        assert_eq!(hash_version("vx:abc"), TokenizerHashVersion::Unknown);
    }

    #[test]
    fn reason_labels_are_stable() {
        assert_eq!(
            DraftIncompatibilityReason::TokenizerIdentityMissing.as_str(),
            "tokenizer_identity_missing"
        );
        assert_eq!(
            DraftIncompatibilityReason::TokenizerHashMismatch.as_str(),
            "tokenizer_hash_mismatch"
        );
        assert_eq!(
            DraftIncompatibilityReason::TokenizerHashVersionUnsupported.as_str(),
            "tokenizer_hash_version_unsupported"
        );
        assert_eq!(
            DraftIncompatibilityReason::TokenizerHashVersionMismatch.as_str(),
            "tokenizer_hash_version_mismatch"
        );
        assert_eq!(
            DraftIncompatibilityReason::TokenizerIdentityPartial.as_str(),
            "tokenizer_identity_partial"
        );
    }

    #[test]
    fn drift_uses_the_artifact_row_as_the_source_of_truth() {
        let artifact = identity("llama", &["a", "b"], Some("special"));
        let model = identity("llama", &["a", "b", "c"], Some("special"));
        assert!(tokenizer_identity_drift(&Some(model), &Some(artifact.clone())));
        assert!(!tokenizer_identity_drift(&Some(artifact.clone()), &Some(artifact)));
        assert!(!tokenizer_identity_drift(&None, &None));
    }

    #[test]
    fn warning_codes_are_stable() {
        assert_eq!(
            TokenizerWarning::VocabSizeMismatch.as_str(),
            "vocab_size_mismatch"
        );
        assert_eq!(
            TokenizerWarning::TokenListMissing.as_str(),
            "token_list_missing"
        );
        assert_eq!(
            TokenizerWarning::SpecialTokensPartial.as_str(),
            "special_tokens_partial"
        );
        assert_eq!(
            TokenizerWarning::IdentityDrift.as_str(),
            "tokenizer_identity_drift"
        );
        assert_eq!(
            serde_json::to_string(&TokenizerWarning::IdentityDrift).unwrap(),
            "\"tokenizer_identity_drift\""
        );
    }
}
