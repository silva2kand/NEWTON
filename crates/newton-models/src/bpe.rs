//! Byte-level BPE counting, built from GGUF tokenizer metadata.
//!
//! RFC 0013 pins this module carries: the pre-tokenizer pattern comes from
//! the tokenizer's own identity (`tokenizer.ggml.pre`, else the GPT-2
//! pattern for a `gpt2`-type vocabulary), the byte-to-unicode mapping is the
//! GPT-2 table, added and special tokens are matched before BPE runs, and
//! anything the implementation cannot represent is a typed
//! [`BpeError::Unsupported`] " never wrong ids that look like a quality
//! regression. Wrong ids are the one failure that reads as a model problem,
//! so this module refuses rather than guesses.

use std::collections::HashMap;
use std::path::Path;

use fancy_regex::Regex;

/// The GPT-2 pre-tokenizer pattern (HF `ByteLevel`, GPT-2 and friends).
const GPT2_PATTERN: &str =
    r"'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+";

/// The Qwen2 pre-tokenizer pattern, as llama.cpp applies it for
/// `tokenizer.ggml.pre = "qwen2"`: digit runs group in threes, contractions
/// are case-insensitive, and a leading space attaches to letters only.
const QWEN2_PATTERN: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

/// Why a vocabulary cannot be counted locally. Every variant is typed so a
/// caller can route it: `Unsupported` means "count some other way",
/// `IdentityMismatch` means "this pack does not belong to this model".
#[derive(Debug, Clone, thiserror::Error)]
pub enum BpeError {
    #[error("tokenizer_unsupported: {reason}")]
    Unsupported { reason: String },
    #[error("tokenizer_identity_mismatch: {detail}")]
    IdentityMismatch { detail: String },
}

/// The raw tokenizer metadata a GGUF carries, enough to build a BPE. This is
/// the same data the tokenizer identity hash covers, so a pack can be
/// compared against it field by field.
#[derive(Debug, Clone, Default)]
pub struct TokenizerParts {
    /// `tokenizer.ggml.model`, e.g. "gpt2".
    pub model: Option<String>,
    /// `tokenizer.ggml.pre`, e.g. "qwen2".
    pub pre: Option<String>,
    /// The vocabulary, id order.
    pub tokens: Vec<String>,
    /// `tokenizer.ggml.merges`, space-separated mapped pairs.
    pub merges: Vec<String>,
    /// Added tokens as content strings, in file order.
    pub added_tokens: Vec<String>,
}

/// An added or special token: matched against raw text before any BPE work,
/// emitted as its own id.
#[derive(Debug, Clone)]
pub struct AddedToken {
    pub content: String,
    pub id: u32,
    pub lstrip: bool,
    pub rstrip: bool,
    pub single_word: bool,
}

/// A byte-level BPE tokenizer ready to count.
#[derive(Debug)]
pub struct Bpe {
    /// id " mapped token string, in vocabulary order.
    vocab: Vec<String>,
    /// mapped token string " id.
    token_ids: HashMap<String, u32>,
    /// merge pair " rank (lower merges first).
    ranks: HashMap<(String, String), u32>,
    /// Added tokens, longest content first for matching.
    added: Vec<AddedToken>,
    pattern: Regex,
    byte_to_char: HashMap<u8, char>,
    char_to_byte: HashMap<char, u8>,
}

/// The GPT-2 byte-to-unicode table: printable bytes map to themselves, the
/// rest to code points 256 and up, so every vocabulary string is valid
/// unicode with no control bytes.
fn byte_maps() -> (HashMap<u8, char>, HashMap<char, u8>) {
    let mut byte_to_char = HashMap::with_capacity(256);
    let mut extra: u32 = 0;
    for byte in 0u32..256 {
        let printable = (33..=126).contains(&byte)
            || (161..=172).contains(&byte)
            || (174..=255).contains(&byte);
        let ch = if printable {
            char::from_u32(byte).expect("printable byte is a char")
        } else {
            let ch = char::from_u32(256 + extra).expect("256+92 is a char");
            extra += 1;
            ch
        };
        byte_to_char.insert(byte as u8, ch);
    }
    let char_to_byte = byte_to_char.iter().map(|(b, c)| (*c, *b)).collect();
    (byte_to_char, char_to_byte)
}

/// The pinned pattern a GGUF's `pre` name selects. `Err` when the name is
/// absent (and the model type does not pin GPT-2) or unknown to the table.
/// An unknown name is not an error for a pack-backed load: the pack's own
/// tokenizer.json is then authoritative.
fn pinned_pattern(pre: Option<&str>, model: Option<&str>) -> Result<&'static str, BpeError> {
    match pre {
        Some("qwen2") => Ok(QWEN2_PATTERN),
        Some("gpt2") => Ok(GPT2_PATTERN),
        Some(_) => Err(BpeError::Unsupported {
            reason: "the GGUF's pre name has no pinned pattern; the pack's tokenizer.json must supply the pattern".to_string(),
        }),
        None => match model {
            Some("gpt2") | Some("bpe") => Ok(GPT2_PATTERN),
            _ => Err(BpeError::Unsupported {
                reason: "no tokenizer.ggml.pre and no pinning model type".to_string(),
            }),
        },
    }
}

/// Extract the pre-tokenizer pattern a pack's tokenizer.json declares: the
/// regex of a Split step, the GPT-2 pattern for a ByteLevel step that still
/// splits, or the first of those inside a Sequence. `Ok(None)` when the pack
/// declares no pre-tokenizer at all; an unsupported shape is a refusal,
/// because an unreadable pattern cannot be verified against the GGUF.
pub fn pattern_from_tokenizer_json(value: &serde_json::Value) -> Result<Option<String>, BpeError> {
    // A manifest-style tokenizer.json (the Strata pack layout) carries the
    // compiled pattern directly as `pre_pattern`, with the HF layout it
    // was derived from named alongside. It is authoritative the same way.
    if let Some(pattern) = value
        .get("pre_pattern")
        .and_then(serde_json::Value::as_str)
        .filter(|pattern| !pattern.is_empty())
    {
        return Ok(Some(pattern.to_string()));
    }
    let Some(pre) = value.get("pre_tokenizer") else {
        return Ok(None);
    };
    pattern_from_pre_tokenizer(pre)
}

/// Read one pre-tokenizer definition (a step of a sequence, or the whole
/// field): the regex of a Split, the GPT-2 pattern for a splitting
/// ByteLevel, or the first of those inside a Sequence.
fn pattern_from_pre_tokenizer(pre: &serde_json::Value) -> Result<Option<String>, BpeError> {
    match pre {
        serde_json::Value::Null => Ok(None),
        serde_json::Value::Object(map) => {
            let kind = map.get("type").and_then(serde_json::Value::as_str);
            match kind {
                Some("ByteLevel") => {
                    let splits = map
                        .get("use_regex")
                        .and_then(serde_json::Value::as_bool)
                        .unwrap_or(true);
                    Ok(splits.then(|| GPT2_PATTERN.to_string()))
                }
                Some("Split") => {
                    let regex = map
                        .get("pattern")
                        .and_then(|pattern| pattern.get("Regex"))
                        .and_then(serde_json::Value::as_str)
                        .ok_or_else(|| BpeError::Unsupported {
                            reason: "the pack's Split pre-tokenizer has no Regex pattern"
                                .to_string(),
                        })?;
                    Ok(Some(regex.to_string()))
                }
                Some("Sequence") => {
                    let steps = map
                        .get("pretokenizers")
                        .and_then(serde_json::Value::as_array)
                        .ok_or_else(|| BpeError::Unsupported {
                            reason: "the pack's Sequence pre-tokenizer has no steps".to_string(),
                        })?;
                    for step in steps {
                        if let Some(regex) = pattern_from_pre_tokenizer(step)? {
                            return Ok(Some(regex));
                        }
                    }
                    Ok(None)
                }
                _ => Err(BpeError::Unsupported {
                    reason: "the pack's pre_tokenizer is a shape this reader does not know"
                        .to_string(),
                }),
            }
        }
        _ => Err(BpeError::Unsupported {
            reason: "the pack's pre_tokenizer is not an object".to_string(),
        }),
    }
}

impl Bpe {
    /// Build a BPE from raw tokenizer metadata. `pre` selects the
    /// Build a BPE from raw tokenizer metadata. `pre` selects the
    /// pre-tokenizer pattern; a missing `pre` falls back to the GPT-2
    /// pattern only for a `gpt2`-type model, and an unknown `pre` is
    /// refused — the pattern is the tokenizer's identity, not a default.
    pub fn from_parts(parts: &TokenizerParts) -> Result<Bpe, BpeError> {
        let pattern_source = pinned_pattern(parts.pre.as_deref(), parts.model.as_deref())?;
        Bpe::from_pattern(parts, pattern_source)
    }

    /// Build a BPE with an explicit pre-tokenizer pattern — the pack's own,
    /// when its tokenizer.json carries one the GGUF's `pre` name does not
    /// pin. The pack wins: its ids are what the engine was trained against.
    pub fn from_pattern(parts: &TokenizerParts, pattern_source: &str) -> Result<Bpe, BpeError> {
        if parts.tokens.is_empty() {
            return Err(BpeError::Unsupported {
                reason: "the vocabulary is empty".to_string(),
            });
        }
        if parts.merges.is_empty() {
            return Err(BpeError::Unsupported {
                reason: "no merges; a byte-level BPE without merges is not countable"
                    .to_string(),
            });
        }
        let mut ranks = HashMap::with_capacity(parts.merges.len());
        for (rank, merge) in parts.merges.iter().enumerate() {
            let Some((left, right)) = merge.split_once(' ') else {
                return Err(BpeError::Unsupported {
                    reason: format!("merge {rank} is not a space-separated pair: {merge:?}"),
                });
            };
            // Mapped vocabulary strings never contain a raw space (space is
            // mapped to U+0120), so a two-part split is unambiguous.
            if left.contains(' ') || right.contains(' ') {
                return Err(BpeError::Unsupported {
                    reason: format!("merge {rank} has more than two parts: {merge:?}"),
                });
            }
            ranks.insert((left.to_string(), right.to_string()), rank as u32);
        }
        let mut token_ids = HashMap::with_capacity(parts.tokens.len());
        for (id, token) in parts.tokens.iter().enumerate() {
            // First occurrence wins: a duplicate string maps to the lowest id.
            token_ids.entry(token.clone()).or_insert(id as u32);
        }
        let mut added: Vec<AddedToken> = parts
            .added_tokens
            .iter()
            .filter_map(|content| {
                let id = parts
                    .tokens
                    .iter()
                    .position(|token| token == content)
                    .map(|index| index as u32)?;
                Some(AddedToken {
                    content: content.clone(),
                    id,
                    lstrip: false,
                    rstrip: false,
                    single_word: false,
                })
            })
            .collect();
        added.sort_by(|a, b| b.content.len().cmp(&a.content.len()));
        let (byte_to_char, char_to_byte) = byte_maps();
        Ok(Bpe {
            vocab: parts.tokens.clone(),
            token_ids,
            ranks,
            added,
            pattern: Regex::new(pattern_source).map_err(|error| BpeError::Unsupported {
                reason: format!("the pre-tokenizer pattern failed to compile: {error}"),
            })?,
            byte_to_char,
            char_to_byte,
        })
    }

    /// Encode raw text to ids. Added tokens match first; everything else
    /// goes through the pre-tokenizer pattern and byte-level merges.
    pub fn encode(&self, text: &str) -> Result<Vec<u32>, BpeError> {
        let mut ids = Vec::new();
        self.encode_into(text, &mut ids)?;
        Ok(ids)
    }

    fn encode_into(&self, text: &str, ids: &mut Vec<u32>) -> Result<(), BpeError> {
        if text.is_empty() {
            return Ok(());
        }
        if let Some((start, end, token)) = self.find_added(text) {
            self.encode_plain(&text[..start], ids)?;
            ids.push(token.id);
            self.encode_into(&text[end..], ids)?;
            return Ok(());
        }
        self.encode_plain(text, ids)
    }

    /// The earliest added-token match that its flags allow, with the match
    /// extended over the whitespace `lstrip`/`rstrip` consume.
    fn find_added(&self, text: &str) -> Option<(usize, usize, &AddedToken)> {
        let mut best: Option<(usize, usize, &AddedToken)> = None;
        for token in &self.added {
            let mut from = 0;
            while let Some(at) = text[from..].find(&token.content) {
                let start = from + at;
                let end = start + token.content.len();
                // Advance past the first character of the match, which keeps
                // the search on a char boundary for multi-byte content.
                from = start + text[start..].chars().next().map(char::len_utf8).unwrap_or(1);
                if token.single_word {
                    let before = text[..start].chars().next_back();
                    let after = text[end..].chars().next();
                    let word = |ch: Option<char>| {
                        ch.map(|ch| ch.is_alphanumeric()).unwrap_or(false)
                    };
                    if word(before) || word(after) {
                        continue;
                    }
                }
                let mut start = start;
                let mut end = end;
                if token.lstrip {
                    while start > 0 && text[..start].ends_with(char::is_whitespace) {
                        start -= 1;
                    }
                }
                if token.rstrip {
                    while end < text.len() && text[end..].starts_with(char::is_whitespace) {
                        end += 1;
                    }
                }
                if best.map_or(true, |(bs, _, _)| start < bs) {
                    best = Some((start, end, token));
                }
            }
        }
        best
    }

    fn encode_plain(&self, text: &str, ids: &mut Vec<u32>) -> Result<(), BpeError> {
        for mat in self.pattern.find_iter(text) {
            // Look-around can fail at match time in fancy-regex; a matcher
            // failure is a refusal, never a silent skip of a piece.
            let mat = mat.map_err(|error| BpeError::Unsupported {
                reason: format!("the pre-tokenizer failed while matching: {error}"),
            })?;
            let piece = &text[mat.start()..mat.end()];
            let mapped: String = piece
                .bytes()
                .map(|byte| self.byte_to_char[&byte])
                .collect();
            for symbol in self.merge_piece(&mapped) {
                let Some(&id) = self.token_ids.get(&symbol) else {
                    return Err(BpeError::Unsupported {
                        reason: format!(
                            "the vocabulary is missing {symbol:?} after merging; counting would invent ids"
                        ),
                    });
                };
                ids.push(id);
            }
        }
        Ok(())
    }

    /// Classic BPE: repeatedly merge the pair with the lowest rank.
    fn merge_piece(&self, mapped: &str) -> Vec<String> {
        let mut parts: Vec<String> = mapped.chars().map(String::from).collect();
        loop {
            let mut best: Option<(u32, usize)> = None;
            for index in 0..parts.len().saturating_sub(1) {
                if let Some(&rank) = self.ranks.get(&(
                    parts[index].as_str().to_string(),
                    parts[index + 1].as_str().to_string(),
                )) {
                    if best.map_or(true, |(best_rank, _)| rank < best_rank) {
                        best = Some((rank, index));
                    }
                }
            }
            let Some((_, index)) = best else { break };
            let merged = format!("{}{}", parts[index], parts[index + 1]);
            parts.splice(index..index + 2, [merged]);
        }
        parts
    }

    /// Decode ids back to text. The inverse byte map returns raw bytes, so
    /// the round trip is exact for any input the vocabulary can represent.
    /// One id's raw bytes in the byte alphabet. Public for the
    /// adapter's streaming decode buffer.
    pub fn token_bytes(&self, id: u32) -> Result<Vec<u8>, BpeError> {
        let Some(token) = self.vocab.get(id as usize) else {
            return Err(BpeError::Unsupported {
                reason: format!("id {id} is outside the vocabulary"),
            });
        };
        let mut bytes = Vec::with_capacity(token.len());
        for ch in token.chars() {
            match self.char_to_byte.get(&ch) {
                Some(&byte) => bytes.push(byte),
                None => {
                    return Err(BpeError::Unsupported {
                        reason: format!(
                            "vocabulary token {token:?} has a character outside the byte alphabet"
                        ),
                    })
                }
            }
        }
        Ok(bytes)
    }

    pub fn decode(&self, ids: &[u32]) -> Result<String, BpeError> {
        let mut bytes = Vec::with_capacity(ids.len() * 4);
        for &id in ids {
            let Some(token) = self.vocab.get(id as usize) else {
                return Err(BpeError::Unsupported {
                    reason: format!("id {id} is outside the vocabulary"),
                });
            };
            for ch in token.chars() {
                match self.char_to_byte.get(&ch) {
                    Some(&byte) => bytes.push(byte),
                    None => {
                        return Err(BpeError::Unsupported {
                            reason: format!(
                                "vocabulary token {token:?} has a character outside the byte alphabet"
                            ),
                        })
                    }
                }
            }
        }
        Ok(String::from_utf8_lossy(&bytes).into_owned())
    }
}

/// Verify a pack's tokenizer files against the GGUF's own metadata, field by
/// field: the vocabulary in id order and the merge list. A content
/// comparison is stronger than a hash comparison and fails with the field
/// that diverged, so the operator sees what disagrees. The pinned rule: a
/// pack whose ids differ produces garbage that looks like a quality
/// regression, so the mismatch is a typed rejection before any engine starts.
pub fn verify_pack_tokenizer(parts: &TokenizerParts, pack_dir: &Path) -> Result<(), BpeError> {
    let json_path = pack_dir.join("tokenizer.json");
    let raw = if json_path.exists() {
        std::fs::read_to_string(&json_path).map_err(|error| BpeError::Unsupported {
            reason: format!("tokenizer.json cannot be read: {error}"),
        })?
    } else {
        let vocab_path = pack_dir.join("vocab.json");
        let merges_path = pack_dir.join("merges.txt");
        if !(vocab_path.exists() && merges_path.exists()) {
            return Err(BpeError::Unsupported {
                reason: "the pack carries neither tokenizer.json nor vocab.json with merges.txt"
                    .to_string(),
            });
        }
        read_vocab_merges_pair(&vocab_path, &merges_path)?
    };
    let mut value: serde_json::Value =
        serde_json::from_str(&raw).map_err(|error| BpeError::Unsupported {
            reason: format!("tokenizer.json does not parse: {error}"),
        })?;
    // A manifest-style tokenizer.json names the model and carries the pre
    // pattern, while the vocabulary lives in vocab.json beside it. When
    // model.vocab is absent, read the pair; a tokenizer.json that carries
    // no vocabulary and a pack with no pair is the unsupported case.
    let has_vocab = value
        .get("model")
        .and_then(|model| model.get("vocab"))
        .is_some();
    if !has_vocab {
        let vocab_path = pack_dir.join("vocab.json");
        let merges_path = pack_dir.join("merges.txt");
        if !(vocab_path.exists() && merges_path.exists()) {
            return Err(BpeError::Unsupported {
                reason: "tokenizer.json has no vocabulary and the pack carries no                          vocab.json with merges.txt"
                    .to_string(),
            });
        }
        let combined = read_vocab_merges_pair(&vocab_path, &merges_path)?;
        value = serde_json::from_str(&combined).map_err(|error| BpeError::Unsupported {
            reason: format!("vocab.json does not parse: {error}"),
        })?;
    }
    let model = value.get("model").ok_or_else(|| BpeError::Unsupported {
        reason: "tokenizer.json has no model section".to_string(),
    })?;
    let vocab = model.get("vocab").ok_or_else(|| BpeError::Unsupported {
        reason: "tokenizer.json has no vocabulary".to_string(),
    })?;
    let mut entries: Vec<(u32, &str)> = vocab
        .as_object()
        .ok_or_else(|| BpeError::Unsupported {
            reason: "tokenizer.json vocabulary is not an object".to_string(),
        })?
        .iter()
        .filter_map(|(token, id)| id.as_u64().map(|id| (id as u32, token.as_str())))
        .collect();
    entries.sort();
    for (index, (id, _)) in entries.iter().enumerate() {
        if *id != index as u32 {
            return Err(BpeError::IdentityMismatch {
                detail: format!(
                    "the pack vocabulary is not contiguous: id slot {index} holds id {id}"
                ),
            });
        }
    }
    // The GGUF may carry more tokens than the pack's base vocabulary: the
    // real Qwen4-35B-A3B pack ends at 248077 while the GGUF pads the vocab
    // to 248320 with `[PAD<id>]` placeholders. Padding cannot produce
    // garbage for real text (the pack's ids and the shared prefix agree),
    // so trailing GGUF tokens must be exactly that pattern -- anything
    // else is identity drift, named by the first divergent token.
    if entries.len() > parts.tokens.len() {
        return Err(BpeError::IdentityMismatch {
            detail: format!(
                "vocabulary size differs: the pack has {} tokens, the GGUF has {}",
                entries.len(),
                parts.tokens.len()
            ),
        });
    }
    for (index, (_, pack_token)) in entries.iter().enumerate() {
        if *pack_token != parts.tokens[index] {
            return Err(BpeError::IdentityMismatch {
                detail: format!(
                    "token id {index} differs: the pack has {pack_token:?}, the GGUF has {:?}",
                    parts.tokens[index]
                ),
            });
        }
    }
    for index in entries.len()..parts.tokens.len() {
        let expected = format!("[PAD{index}]");
        if parts.tokens[index] != expected {
            return Err(BpeError::IdentityMismatch {
                detail: format!(
                    "token id {index} is beyond the pack's vocabulary and is not padding: \
                     the GGUF has {:?}, expected {expected:?}",
                    parts.tokens[index]
                ),
            });
        }
    }
    let pack_merges = model
        .get("merges")
        .and_then(serde_json::Value::as_array)
        .ok_or_else(|| BpeError::Unsupported {
            reason: "tokenizer.json has no merges".to_string(),
        })?
        .iter()
        .filter_map(|merge| match merge {
            serde_json::Value::String(pair) => Some(pair.clone()),
            serde_json::Value::Array(pair) => {
                let left = pair.first()?.as_str()?;
                let right = pair.get(1)?.as_str()?;
                Some(format!("{left} {right}"))
            }
            _ => None,
        })
        .collect::<Vec<String>>();
    if pack_merges != parts.merges {
        let first = pack_merges
            .iter()
            .zip(parts.merges.iter())
            .position(|(a, b)| a != b);
        return Err(BpeError::IdentityMismatch {
            detail: match first {
                Some(at) => format!("merge {at} differs between the pack and the GGUF"),
                None => format!(
                    "merge count differs: the pack has {}, the GGUF has {}",
                    pack_merges.len(),
                    parts.merges.len()
                ),
            },
        });
    }
    // The pre-tokenizer: the pack's tokenizer.json is the source of truth
    // for what the ids were trained against. When the GGUF's `pre` name
    // pins a pattern and the pack's regex differs, the two metadata sources
    // disagree, and that is a typed mismatch, not a silent choice. When the
    // name is absent or unknown to the table, the pack's regex is
    // authoritative and the caller records the absent or unpinned GGUF
    // field.
    if let Some(pack_pattern) = pattern_from_tokenizer_json(&value)? {
        if let Ok(pinned) = pinned_pattern(parts.pre.as_deref(), parts.model.as_deref()) {
            if pack_pattern != pinned {
                return Err(BpeError::IdentityMismatch {
                    detail: format!(
                        "the pack's pre-tokenizer regex differs from what the GGUF's pre name {:?} pins",
                        parts.pre
                    ),
                });
            }
        }
    }
    Ok(())
}

/// A pack that ships `vocab.json` + `merges.txt` instead of
/// `tokenizer.json`. The pair is folded into tokenizer.json shape so the
/// same field-by-field comparison runs.
fn read_vocab_merges_pair(vocab_path: &Path, merges_path: &Path) -> Result<String, BpeError> {
    let vocab_raw = std::fs::read_to_string(vocab_path).map_err(|error| BpeError::Unsupported {
        reason: format!("vocab.json cannot be read: {error}"),
    })?;
    let vocab: serde_json::Value =
        serde_json::from_str(&vocab_raw).map_err(|error| BpeError::Unsupported {
            reason: format!("vocab.json does not parse: {error}"),
        })?;
    let merges_raw =
        std::fs::read_to_string(merges_path).map_err(|error| BpeError::Unsupported {
            reason: format!("merges.txt cannot be read: {error}"),
        })?;
    let merges: Vec<String> = merges_raw
        .lines()
        .filter(|line| !line.is_empty() && !line.starts_with("#version"))
        .map(|line| line.to_string())
        .collect();
    let document = serde_json::json!({
        "model": { "vocab": vocab, "merges": merges },
    });
    Ok(document.to_string())
}

/// Whether a GGUF's tokenizer metadata is enough to count locally: this is
/// the per-format `gguf_with_bpe` capability. Formats without the metadata
/// keep the estimate path; the capability is declared per format, never per
/// backend.
pub fn counts_locally(parts: &TokenizerParts) -> bool {
    Bpe::from_parts(parts).is_ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A character-level vocabulary over the full byte alphabet, so any text
    /// round-trips. Merges and added tokens are layered on top for the
    /// tests that need them.
    fn char_vocab() -> TokenizerParts {
        let (byte_to_char, _) = byte_maps();
        let mut tokens: Vec<String> = Vec::with_capacity(300);
        for byte in 0u32..256 {
            tokens.push(byte_to_char[&(byte as u8)].to_string());
        }
        TokenizerParts {
            model: Some("gpt2".to_string()),
            pre: None,
            tokens,
            // A merge between the byte-0 and byte-1 mappings: it can never
            // fire on test text, so the vocabulary stays character-level
            // while the no-merges refusal stays testable separately.
            merges: vec!["\u{0100} \u{0101}".to_string()],
            added_tokens: Vec::new(),
        }
    }

    fn vocab_with_merges(merges: &[(&str, &str)], extra_tokens: &[&str]) -> TokenizerParts {
        let mut parts = char_vocab();
        for token in extra_tokens {
            parts.tokens.push(token.to_string());
        }
        parts.merges = merges
            .iter()
            .map(|(a, b)| format!("{a} {b}"))
            .collect();
        parts
    }

    #[test]
    fn round_trip_on_fixed_corpus() {
        let parts = char_vocab();
        let bpe = Bpe::from_parts(&parts).expect("a full byte alphabet builds");
        let corpus = [
            "plain text about a runtime and its engine",
            "unicode: caf\u{e9} na\u{ef}ve \u{4e2d}\u{6587}\u{6d4b}\u{8bd5} \u{0623}\u{0644}\u{0639}\u{0631}\u{0628}\u{064a}\u{0629}",
            "emoji: \u{1f9a6} \u{1f680} \u{1f1e9}\u{1f1ea} \u{2764}\u{fe0f}",
            "code: fn main() { let x = vec![1, 2, 3]; }\n\tindented();",
            "whitespace runs:   \t\t a\n\n\n b   \r\n c ",
            "mixed: caf\u{e9}\u{1f9a6} \u{4e2d}\u{6587} 42px  \nend",
            "",
        ];
        for text in corpus {
            let ids = bpe.encode(text).expect("every byte is in the alphabet");
            assert_eq!(bpe.decode(&ids).unwrap(), text, "round trip failed for {text:?}");
        }
    }

    #[test]
    fn merges_apply_before_ids_are_assigned() {
        // The mapped space is U+0120 (byte 32 is not printable), so the
        // merges fold the space into the word.
        let mut parts = char_vocab();
        parts.tokens.push("\u{0120}he".to_string());
        parts.tokens.push("\u{0120}hello".to_string());
        parts.merges = vec!["\u{0120} h".to_string(), "\u{0120}h e".to_string()];
        let bpe = Bpe::from_parts(&parts).expect("builds");
        let ids = bpe.encode(" he").expect("encode");
        // " he" maps to U+0120 h e; merge 0 gives U+0120h e, merge 1 gives
        // U+0120he " one token, the one we added.
        assert_eq!(ids.len(), 1, "the merges must fold the piece: {ids:?}");
        assert_eq!(ids[0] as usize, 256, "the folded token is the one we added");
        assert_eq!(bpe.decode(&ids).unwrap(), " he");
    }

    #[test]
    fn special_tokens_match_before_bpe() {
        let mut parts = char_vocab();
        parts.tokens.push("<|im_start|>".to_string());
        parts.added_tokens.push("<|im_start|>".to_string());
        let bpe = Bpe::from_parts(&parts).expect("builds");
        let text = "hello<|im_start|>world";
        let ids = bpe.encode(text).expect("encode");
        // The added token is one id in the middle, not a run of per-char ids.
        assert_eq!(ids[5] as usize, 256, "the added token id lands at its position");
        assert_eq!(bpe.decode(&ids).unwrap(), text);
    }

    #[test]
    fn added_token_flags_lstrip_rstrip_single_word() {
        let mut parts = char_vocab();
        parts.tokens.push("<end>".to_string());
        parts.added_tokens.push("<end>".to_string());
        let mut bpe = Bpe::from_parts(&parts).expect("builds");
        // With flags off, surrounding whitespace is ordinary text.
        let ids = bpe.encode("a <end> b").expect("encode");
        assert_eq!(bpe.decode(&ids).unwrap(), "a <end> b");
        // With rstrip, the trailing space after the token is consumed.
        bpe.added[0].rstrip = true;
        let ids = bpe.encode("a <end> b").expect("encode");
        assert_eq!(bpe.decode(&ids).unwrap(), "a <end>b", "rstrip consumed the space");
        // single_word refuses a match glued to a letter.
        bpe.added[0].single_word = true;
        let text = "x<end>y";
        let ids = bpe.encode(text).expect("encode");
        assert_eq!(bpe.decode(&ids).unwrap(), text, "single_word must not match here");
        // ...but still matches with clean boundaries.
        let ids = bpe.encode("x <end> y").expect("encode");
        assert_eq!(ids[2] as usize, 256, "clean boundaries still match");
    }

    #[test]
    fn pre_tokenizer_comes_from_the_declared_identity() {
        // The same vocabulary, two declared patterns: the digit grouping and
        // the leading-space handling must differ, proving the pattern is
        // selected from the tokenizer's identity, not hardcoded.
        let mut gpt2_parts = char_vocab();
        gpt2_parts.pre = Some("gpt2".to_string());
        gpt2_parts.tokens.push("\u{0120}1".to_string());
        gpt2_parts.merges = vec!["\u{0120} 1".to_string()];
        let gpt2 = Bpe::from_parts(&gpt2_parts).expect("builds");
        let mut qwen2_parts = gpt2_parts.clone();
        qwen2_parts.pre = Some("qwen2".to_string());
        let qwen2 = Bpe::from_parts(&qwen2_parts).expect("builds");
        let gpt2_ids = gpt2.encode(" 123").expect("encode");
        let qwen2_ids = qwen2.encode(" 123").expect("encode");
        assert_ne!(
            gpt2_ids, qwen2_ids,
            "the declared pattern must decide the segmentation"
        );
        // GPT-2 attaches the space to the digit run, so the merge fires.
        assert_eq!(gpt2_ids[0] as usize, 256);
        assert_eq!(gpt2_ids.len(), 3);
        // Qwen2 keeps the space alone (its letter rule excludes digits).
        assert_eq!(qwen2_ids.len(), 4);
    }

    #[test]
    fn unknown_pre_tokenizer_is_refused() {
        let mut parts = char_vocab();
        parts.pre = Some("deepseek_custom".to_string());
        let error = Bpe::from_parts(&parts).expect_err("an unknown pattern is refused");
        assert!(matches!(error, BpeError::Unsupported { .. }), "{error}");
        assert!(error.to_string().contains("tokenizer_unsupported"));
    }

    #[test]
    fn missing_merges_are_refused() {
        let mut parts = char_vocab();
        parts.merges.clear();
        let error = Bpe::from_parts(&parts).expect_err("no merges is refused");
        assert!(matches!(error, BpeError::Unsupported { .. }), "{error}");
    }

    #[test]
    fn tokenizer_identity_mismatch_rejects_the_pack() {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../target/test-tmp/bpe-mismatch");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let parts = vocab_with_merges(&[("\u{0120}", "h")], &["\u{0120}h"]);
        let document = pack_document(&parts, None);
        std::fs::write(dir.join("tokenizer.json"), &document).unwrap();
        assert!(
            matches!(verify_pack_tokenizer(&parts, &dir), Ok(())),
            "the faithful pack passes"
        );

        // One token swapped: ids after it are wrong, so this must refuse.
        let mut changed = parts.clone();
        let victim = changed.tokens.iter_mut().find(|t| **t == "x").unwrap();
        *victim = "y".to_string();
        let document = pack_document(&changed, None);
        std::fs::write(dir.join("tokenizer.json"), &document).unwrap();
        let error = verify_pack_tokenizer(&parts, &dir).expect_err("a changed token refuses");
        assert!(matches!(error, BpeError::IdentityMismatch { .. }), "{error}");
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn tokenizer_unsupported_on_unparseable_pack() {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../target/test-tmp/bpe-broken");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("tokenizer.json"), "{ not json").unwrap();
        let parts = char_vocab();
        let error = verify_pack_tokenizer(&parts, &dir).expect_err("garbage refuses");
        assert!(matches!(error, BpeError::Unsupported { .. }), "{error}");
        assert!(error.to_string().contains("tokenizer_unsupported"));
        std::fs::remove_dir_all(&dir).ok();
    }

    /// A tokenizer.json that faithfully represents `parts`, built through the
    /// same shape the real packs use (vocab map + merge list).
    fn pack_document(parts: &TokenizerParts, pre_pattern: Option<&str>) -> String {
        let mut vocab = serde_json::Map::new();
        for (id, token) in parts.tokens.iter().enumerate() {
            vocab.insert(token.clone(), serde_json::json!(id));
        }
        let merges: Vec<String> = parts.merges.clone();
        let mut document = serde_json::json!({
            "model": { "type": "BPE", "vocab": vocab, "merges": merges },
            "added_tokens": parts.added_tokens.iter()
                .map(|content| serde_json::json!({ "content": content }))
                .collect::<Vec<_>>(),
        });
        if let Some(pattern) = pre_pattern {
            document["pre_tokenizer"] = serde_json::json!({
                "type": "Split",
                "pattern": { "Regex": pattern },
            });
        }
        document.to_string()
    }

    #[test]
    fn pack_regex_wins_when_the_gguf_pre_name_is_unknown() {
        // The real Qwen4 case: the GGUF's pre name has no pinned pattern,
        // and the pack's tokenizer.json carries the regex. The pack wins;
        // the unknown GGUF name is recorded, not a refusal.
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../target/test-tmp/bpe-pack-wins");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let mut parts = vocab_with_merges(&[("\u{0120}", "h")], &["\u{0120}h"]);
        parts.pre = Some("qwen4".to_string());
        std::fs::write(
            dir.join("tokenizer.json"),
            pack_document(&parts, Some(QWEN2_PATTERN)),
        )
        .unwrap();
        assert!(
            matches!(verify_pack_tokenizer(&parts, &dir), Ok(())),
            "an unknown GGUF pre name defers to the pack's regex"
        );
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn pack_regex_disagreeing_with_a_pinned_gguf_pre_is_a_mismatch() {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../target/test-tmp/bpe-pack-mismatch");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let mut parts = vocab_with_merges(&[("\u{0120}", "h")], &["\u{0120}h"]);
        parts.pre = Some("qwen2".to_string());
        // The pack's regex is the GPT-2 one while the GGUF pins qwen2: the
        // two sources disagree, and that is a typed mismatch.
        std::fs::write(
            dir.join("tokenizer.json"),
            pack_document(&parts, Some(GPT2_PATTERN)),
        )
        .unwrap();
        let error = verify_pack_tokenizer(&parts, &dir).expect_err("disagreement refuses");
        assert!(matches!(error, BpeError::IdentityMismatch { .. }), "{error}");
        assert!(error.to_string().contains("tokenizer_identity_mismatch"));
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn pack_regex_matching_the_pinned_gguf_pre_passes() {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../target/test-tmp/bpe-pack-agree");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let mut parts = vocab_with_merges(&[("\u{0120}", "h")], &["\u{0120}h"]);
        parts.pre = Some("qwen2".to_string());
        std::fs::write(
            dir.join("tokenizer.json"),
            pack_document(&parts, Some(QWEN2_PATTERN)),
        )
        .unwrap();
        assert!(matches!(verify_pack_tokenizer(&parts, &dir), Ok(())));
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn bpe_builds_with_the_pack_regex() {
        // The real Qwen4 pack shape: a Sequence whose Split regex includes
        // \p{M} and single-digit grouping. from_pattern must compile it and
        // the round trip must hold.
        let parts = vocab_with_merges(&[("\u{0120}", "h")], &["\u{0120}h"]);
        let qwen4_style = "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?[\\p{L}\\p{M}]+|\\p{N}| ?[^\\s\\p{L}\\p{M}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";
        let bpe = Bpe::from_pattern(&parts, qwen4_style).expect("the pack regex compiles");
        let text = "caf\u{e9} \u{0915}\u{094d}\u{0937} 12345 rest";
        let ids = bpe.encode(text).expect("encode");
        assert_eq!(bpe.decode(&ids).unwrap(), text);
    }
}
