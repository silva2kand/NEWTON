//! Minimal GGUF metadata reader.
//!
//! It reads the header and metadata only. Tensor data is never loaded, so a
//! model can be inspected before it is opened by a backend.

use std::collections::HashMap;
use std::fs::File;
use std::io::{BufReader, Read};
use std::path::Path;

use newton_core::{TokenizerIdentity, TokenizerWarning};
use sha2::{Digest, Sha256};

use crate::store::ModelError;

const MAX_KEY_BYTES: u64 = 64 * 1024;
const MAX_STRING_BYTES: u64 = 16 * 1024 * 1024;
const MAX_ARRAY_ITEMS: u64 = 50_000_000;
const MAX_DEPTH: usize = 8;

#[derive(Debug, Clone, Default)]
pub struct GgufInfo {
    pub version: u32,
    pub tensor_count: u64,
    pub metadata_count: u64,
    pub architecture: Option<String>,
    pub name: Option<String>,
    pub license: Option<String>,
    pub parameter_count: Option<u64>,
    pub file_type: Option<u32>,
    pub quantization: Option<String>,
    pub context_length: Option<u32>,
    pub block_count: Option<u32>,
    pub embedding_length: Option<u32>,
    pub head_count: Option<u32>,
    pub head_count_kv: Option<u32>,
    pub key_length: Option<u32>,
    pub value_length: Option<u32>,
    pub tokenizer_model: Option<String>,
    /// Tokenizer identity for draft compatibility. `None` when the file has
    /// no token list. Newton never guesses compatibility from a missing value.
    pub tokenizer: Option<TokenizerIdentity>,
    /// Typed tokenizer metadata warnings found at import. They do not block
    /// the import; they stop speculative decoding from a guessed identity.
    pub tokenizer_warnings: Vec<TokenizerWarning>,
    /// Raw tokenizer metadata, enough to build a local BPE counter
    /// (`crate::bpe`) and to verify a pack's tokenizer field by field.
    /// `None` when the file has no token list.
    pub tokenizer_parts: Option<crate::bpe::TokenizerParts>,
    /// Number of routed experts in each MoE layer.
    pub expert_count: Option<u32>,
    /// Per-layer-embedding (PLE) parameter count, documentation only: the
    /// artifact's file size already includes the PLE shard's bytes.
    pub ple_params: Option<u64>,
    /// Latent-attention width for latent MoE architectures, when the
    /// export writes one. The real Qwen4-35B-A3B GGUF carries no
    /// `{arch}.latent_width` key; the live width fact is
    /// `per_layer_input_width`.
    pub latent_width: Option<u32>,
    /// Shared-expert size, from `{arch}.expert_shared_feed_forward_length`
    /// (the real Qwen4 key; value 512 on the live pack). Shared-expert
    /// weights ride in the artifact's file size like every other weight.
    pub shared_expert: Option<u32>,
    /// The per-layer input embedding width, from
    /// `{arch}.embedding_length_per_layer_input` (128 on the live Qwen4
    /// pack): the PLE path's compressed width.
    pub per_layer_input_width: Option<u32>,
    /// Number of experts active for one token.
    pub expert_used_count: Option<u32>,
    /// Number of layers with per-expert weight tensors.
    pub moe_layer_count: Option<u32>,
    /// Smallest bytes for one expert in one MoE layer. It counts the gate, up
    /// and down expert tensors only. `None` means the size is unknown.
    pub expert_bytes_min: Option<u64>,
    /// Largest bytes for one expert in one MoE layer. The planner uses this
    /// conservative value.
    pub expert_bytes_max: Option<u64>,
}

/// Raw tokenizer metadata. It becomes a [`TokenizerIdentity`] only when the
/// model type and the token list are both present.
#[derive(Debug, Default)]
struct TokenizerRaw {
    model: Option<String>,
    pre: Option<String>,
    tokens: Option<Vec<String>>,
    token_types: Option<Vec<i32>>,
    merges: Option<Vec<String>>,
    bos_token_id: Option<u32>,
    eos_token_id: Option<u32>,
    pad_token_id: Option<u32>,
    unk_token_id: Option<u32>,
    added_tokens: Option<Vec<String>>,
    declared_vocab_size: Option<u32>,
}

impl TokenizerRaw {
    fn identity(&self) -> Option<TokenizerIdentity> {
        let model_type = self.model.clone()?;
        let tokens = self.tokens.as_ref()?;
        if tokens.is_empty() {
            return None;
        }
        // The token list is the vocabulary. A separate declared size never
        // overrides it.
        let vocab_size = u32::try_from(tokens.len()).ok()?;
        let mut hasher = Sha256::new();
        hasher.update(b"newton-tokenizer-v1\0");
        push_len_prefixed(&mut hasher, model_type.as_bytes());
        hasher.update(vocab_size.to_le_bytes());
        hasher.update((tokens.len() as u32).to_le_bytes());
        for token in tokens {
            push_len_prefixed(&mut hasher, token.as_bytes());
        }
        let token_types = self.token_types.as_deref().unwrap_or(&[]);
        hasher.update((token_types.len() as u32).to_le_bytes());
        for token_type in token_types {
            hasher.update([u8::try_from(*token_type).unwrap_or(0)]);
        }
        let merges = self.merges.as_deref().unwrap_or(&[]);
        hasher.update((merges.len() as u32).to_le_bytes());
        for merge in merges {
            push_len_prefixed(&mut hasher, merge.as_bytes());
        }
        // Added tokens are sorted by id. The id is the position in the token
        // list. An added token that is not in the list sorts last.
        let mut added: Vec<(u32, u8, &str)> = self
            .added_tokens
            .as_deref()
            .unwrap_or(&[])
            .iter()
            .map(|content| {
                let id = tokens
                    .iter()
                    .position(|token| token == content)
                    .and_then(|index| u32::try_from(index).ok())
                    .unwrap_or(u32::MAX);
                let token_type = token_types
                    .get(id as usize)
                    .copied()
                    .and_then(|value| u8::try_from(value).ok())
                    .unwrap_or(0);
                (id, token_type, content.as_str())
            })
            .collect();
        added.sort_by_key(|(id, _, _)| *id);
        hasher.update((added.len() as u32).to_le_bytes());
        for (id, token_type, content) in added {
            push_len_prefixed(&mut hasher, content.as_bytes());
            hasher.update(id.to_le_bytes());
            hasher.update([token_type]);
        }
        Some(TokenizerIdentity {
            model_type,
            vocab_size,
            tokenizer_hash: format!("v1:{:x}", hasher.finalize()),
            special_tokens_hash: self.special_tokens_hash(),
        })
    }

    /// BOS, EOS, PAD and UNK, sorted by name. Added tokens are in the main
    /// tokenizer hash, not here.
    fn special_tokens_hash(&self) -> Option<String> {
        let mut special = Vec::new();
        if let Some(id) = self.bos_token_id {
            special.push(("bos", id));
        }
        if let Some(id) = self.eos_token_id {
            special.push(("eos", id));
        }
        if let Some(id) = self.pad_token_id {
            special.push(("pad", id));
        }
        if let Some(id) = self.unk_token_id {
            special.push(("unk", id));
        }
        if special.is_empty() {
            return None;
        }
        special.sort_by(|left, right| left.0.cmp(right.0));
        let mut hasher = Sha256::new();
        hasher.update(b"newton-special-tokens-v1\0");
        hasher.update((special.len() as u32).to_le_bytes());
        for (name, id) in special {
            push_len_prefixed(&mut hasher, name.as_bytes());
            hasher.update(id.to_le_bytes());
            // All four are control tokens.
            hasher.update([2u8]);
        }
        Some(format!("v1:{:x}", hasher.finalize()))
    }

    fn warnings(&self) -> Vec<TokenizerWarning> {
        let mut warnings = Vec::new();
        match (self.tokens.as_ref(), self.declared_vocab_size) {
            (Some(tokens), Some(declared)) if declared != tokens.len() as u32 => {
                warnings.push(TokenizerWarning::VocabSizeMismatch);
            }
            (None, _) => warnings.push(TokenizerWarning::TokenListMissing),
            _ => {}
        }
        if self.tokens.is_some() && self.special_tokens_hash().is_none() {
            warnings.push(TokenizerWarning::SpecialTokensPartial);
        }
        warnings
    }
}

fn push_len_prefixed(hasher: &mut Sha256, bytes: &[u8]) {
    let length = u32::try_from(bytes.len()).unwrap_or(u32::MAX);
    hasher.update(length.to_le_bytes());
    hasher.update(bytes);
}

#[derive(Debug, Clone)]
#[allow(dead_code)]
enum MetaValue {
    UInt(u64),
    Int(i64),
    Float(f64),
    Bool(bool),
    Text(String),
}

impl MetaValue {
    fn as_u64(&self) -> Option<u64> {
        match self {
            Self::UInt(value) => Some(*value),
            Self::Int(value) if *value >= 0 => Some(*value as u64),
            _ => None,
        }
    }

    fn as_string(&self) -> Option<String> {
        match self {
            Self::Text(value) => Some(value.clone()),
            _ => None,
        }
    }
}

/// The split metadata from one GGUF header: `(split.no, split.count)`,
/// zero-based shard number first. `None` when the file is not a GGUF this
/// reader knows or does not carry the keys. The walk reads metadata
/// key/value pairs only, skipping values, and stops once both keys are
/// found. This is the canonical reader; the strata adapter maps its
/// errors onto the pack error.
pub fn read_split_metadata(path: &Path) -> Result<Option<(u32, u32)>, ModelError> {
    let file = File::open(path)?;
    let mut reader = BufReader::new(file);
    let mut magic = [0u8; 4];
    reader.read_exact(&mut magic)?;
    if &magic != b"GGUF" {
        return Ok(None);
    }
    let version = read_u32(&mut reader)?;
    if !(1..=3).contains(&version) {
        return Ok(None);
    }
    let _tensor_count = read_u64(&mut reader)?;
    let metadata_count = read_u64(&mut reader)?;
    if metadata_count > 1_000_000 {
        return Err(ModelError::Invalid(format!(
            "metadata count {metadata_count} is not plausible"
        )));
    }
    let mut split_no: Option<u32> = None;
    let mut split_count: Option<u32> = None;
    for _ in 0..metadata_count {
        let key = read_string(&mut reader, MAX_KEY_BYTES)?;
        let value_type = read_u32(&mut reader)?;
        // The keys are bare (`split.no`) or architecture-prefixed
        // (`llama.split.no`): match on the ending, not the last segment.
        let is_split_key = key.ends_with(".split.no") || key == "split.no";
        let is_count_key = key.ends_with(".split.count") || key == "split.count";
        if is_split_key || is_count_key {
            if let Some(value) = read_scalar(&mut reader, value_type)?.as_u64() {
                if is_split_key {
                    split_no = Some(value as u32);
                } else {
                    split_count = Some(value as u32);
                }
                continue;
            }
        }
        skip_value(&mut reader, value_type, 0)?;
        if split_no.is_some() && split_count.is_some() {
            break;
        }
    }
    Ok(match (split_no, split_count) {
        (Some(split_no), Some(split_count)) => Some((split_no, split_count)),
        _ => None,
    })
}

/// The artifact's whole size across its shards: the imported file's size
/// plus every sibling shard the GGUF split convention names that is
/// present beside it. A non-split file totals to its own size. A missing
/// sibling undercounts here and is refused at load by the adapter's
/// completeness check -- this number is the identity, the load is the
/// gate.
pub fn total_split_artifact_bytes(path: &Path) -> Result<u64, ModelError> {
    let self_size = std::fs::metadata(path)?.len();
    let Some((split_no, split_count)) = read_split_metadata(path)? else {
        return Ok(self_size);
    };
    if split_count <= 1 {
        return Ok(self_size);
    }
    let file_name = path
        .file_name()
        .and_then(|name| name.to_str())
        .unwrap_or_default();
    let shard_number = |index: u32| format!("{:05}", index + 1);
    let total = format!("{:05}", split_count);
    let own = shard_number(split_no);
    let (stem, extension) = match file_name.rsplit_once('.') {
        Some((stem, extension)) => (stem.to_string(), extension.to_string()),
        None => (file_name.to_string(), String::new()),
    };
    let own_pattern = format!("-{own}-of-{total}");
    let mut total_bytes = self_size;
    if !stem.contains(&own_pattern) {
        // No split naming to derive siblings from: the file's own size is
        // all this reader can vouch for.
        return Ok(self_size);
    }
    for index in 0..split_count {
        if index == split_no {
            continue;
        }
        let shard_pattern = format!("-{}-of-{}", shard_number(index), total);
        let sibling = path.with_file_name(format!(
            "{}.{}",
            stem.replace(&own_pattern, &shard_pattern),
            extension
        ));
        if sibling.is_file() {
            total_bytes = total_bytes.saturating_add(std::fs::metadata(&sibling)?.len());
        }
    }
    Ok(total_bytes)
}

pub fn read_gguf_info(path: &Path) -> Result<GgufInfo, ModelError> {
    let file = File::open(path)?;
    let mut reader = BufReader::new(file);
    read_gguf_info_from(&mut reader)
}

fn read_gguf_info_from<R: Read>(reader: &mut R) -> Result<GgufInfo, ModelError> {
    let mut magic = [0u8; 4];
    reader.read_exact(&mut magic)?;
    if &magic != b"GGUF" {
        return Err(ModelError::Invalid(
            "file does not start with the GGUF magic bytes".into(),
        ));
    }

    let version = read_u32(reader)?;
    if !(1..=3).contains(&version) {
        return Err(ModelError::Invalid(format!(
            "unsupported GGUF version {version}; expected 1, 2 or 3"
        )));
    }

    let tensor_count = read_u64(reader)?;
    let metadata_count = read_u64(reader)?;
    if metadata_count > 1_000_000 {
        return Err(ModelError::Invalid(format!(
            "metadata count {metadata_count} is not plausible"
        )));
    }

    let mut values: HashMap<String, MetaValue> = HashMap::new();
    let mut tokenizer = TokenizerRaw::default();
    for _ in 0..metadata_count {
        let key = read_string(reader, MAX_KEY_BYTES)?;
        let value_type = read_u32(reader)?;
        if key.starts_with("tokenizer.ggml.") {
            read_tokenizer_field(reader, &key, value_type, &mut tokenizer)?;
        } else if is_relevant_key(&key) && value_type != 9 {
            let value = read_scalar(reader, value_type)?;
            values.insert(key, value);
        } else {
            skip_value(reader, value_type, 0)?;
        }
    }

    let architecture = values
        .get("general.architecture")
        .and_then(MetaValue::as_string);
    let prefix = architecture.as_ref().map(|arch| format!("{arch}."));
    let has_architecture = architecture.is_some();
    let arch_key = |suffix: &str| prefix.as_ref().map(|p| format!("{p}{suffix}"));
    let get_u32 = |suffix: &str| -> Option<u32> {
        let value = arch_key(suffix)
            .and_then(|key| values.get(&key))
            .or_else(|| {
                // A legacy file may omit general.architecture. Fall back to
                // any matching suffix only when the architecture is absent.
                if !has_architecture {
                    let suffix = format!(".{suffix}");
                    values
                        .iter()
                        .find(|(key, _)| key.ends_with(&suffix))
                        .map(|(_, value)| value)
                } else {
                    None
                }
            });
        value.and_then(MetaValue::as_u64).map(|value| value as u32)
    };

    let file_type = values
        .get("general.file_type")
        .and_then(MetaValue::as_u64)
        .map(|value| value as u32);
    // Per-layer-embedding (PLE) parameter count, from the header. The
    // PLE tensor lives in the pack's second shard, so the artifact's file
    // size already includes its bytes; this count is documentation for
    // the row, never an additive term in the fit sum.
    let ple_params = arch_key("ple_params")
        .and_then(|key| values.get(&key))
        .and_then(MetaValue::as_u64)
        .or_else(|| {
            values
                .iter()
                .find(|(key, _)| key.ends_with(".ple_params"))
                .and_then(|(_, value)| value.as_u64())
        });
    let expert_count = get_u32("expert_count");
    let expert_used_count = get_u32("expert_used_count");
    // Some architectures run the same block stack more than once. llama.cpp
    // reports `n_layer = block_count * num_loops` and offloads that many
    // layer passes. Newton must use the same count, or half the passes stay on
    // the CPU and generation runs at CPU speed.
    let num_loops = get_u32("num_loops").unwrap_or(1).max(1);
    // A multi-token-prediction block is an extra block that llama.cpp ignores
    // for normal generation. Its `n_layer` is block_count - nextn layers, and
    // `n_layer_all` keeps the extra block. Use the same repeating count.
    let nextn_layers = get_u32("nextn_predict_layers").unwrap_or(0);
    let block_count = get_u32("block_count").map(|count| {
        count
            .saturating_sub(nextn_layers)
            .max(1)
            .saturating_mul(num_loops)
    });
    let (moe_layer_count, expert_bytes_min, expert_bytes_max) = if version >= 2 {
        read_expert_tensor_info(reader, tensor_count, expert_count)?
    } else {
        (None, None, None)
    };

    Ok(GgufInfo {
        version,
        tensor_count,
        metadata_count,
        architecture,
        name: values
            .get("general.name")
            .and_then(MetaValue::as_string),
        license: values
            .get("general.license")
            .and_then(MetaValue::as_string),
        parameter_count: values
            .get("general.parameter_count")
            .and_then(MetaValue::as_u64),
        file_type,
        quantization: file_type.map(quantization_name),
        context_length: get_u32("context_length"),
        block_count,
        embedding_length: get_u32("embedding_length"),
        head_count: get_u32("attention.head_count"),
        head_count_kv: get_u32("attention.head_count_kv"),
        key_length: get_u32("attention.key_length"),
        value_length: get_u32("attention.value_length"),
        tokenizer_model: tokenizer.model.clone(),
        tokenizer: tokenizer.identity(),
        tokenizer_warnings: tokenizer.warnings(),
        tokenizer_parts: tokenizer.tokens.as_ref().map(|_| crate::bpe::TokenizerParts {
            model: tokenizer.model.clone(),
            pre: tokenizer.pre.clone(),
            tokens: tokenizer.tokens.clone().unwrap_or_default(),
            merges: tokenizer.merges.clone().unwrap_or_default(),
            added_tokens: tokenizer.added_tokens.clone().unwrap_or_default(),
        }),
        expert_count,
        expert_used_count,
        moe_layer_count,
        expert_bytes_min,
        expert_bytes_max,
        ple_params,
        latent_width: get_u32("latent_width"),
        shared_expert: get_u32("expert_shared_feed_forward_length")
            .or_else(|| get_u32("shared_expert")),
        per_layer_input_width: get_u32("embedding_length_per_layer_input"),
    })
}

/// Read one tokenizer metadata value. Unknown tokenizer keys are skipped so
/// the stream stays aligned.
fn read_tokenizer_field<R: Read>(
    reader: &mut R,
    key: &str,
    value_type: u32,
    raw: &mut TokenizerRaw,
) -> Result<(), ModelError> {
    match key {
        "tokenizer.ggml.model" => {
            if value_type == 8 {
                raw.model = Some(read_string(reader, MAX_STRING_BYTES)?);
            } else {
                skip_value(reader, value_type, 0)?;
            }
        }
        "tokenizer.ggml.pre" => {
            if value_type == 8 {
                raw.pre = Some(read_string(reader, MAX_STRING_BYTES)?);
            } else {
                skip_value(reader, value_type, 0)?;
            }
        }
        "tokenizer.ggml.tokens" => {
            if value_type == 9 {
                raw.tokens = read_string_array(reader)?;
            } else {
                skip_value(reader, value_type, 0)?;
            }
        }
        "tokenizer.ggml.token_type" => {
            if value_type == 9 {
                raw.token_types = read_i32_array(reader)?;
            } else {
                skip_value(reader, value_type, 0)?;
            }
        }
        "tokenizer.ggml.merges" => {
            if value_type == 9 {
                raw.merges = read_string_array(reader)?;
            } else {
                skip_value(reader, value_type, 0)?;
            }
        }
        "tokenizer.ggml.bos_token_id" => {
            raw.bos_token_id = read_token_id(reader, value_type)?;
        }
        "tokenizer.ggml.eos_token_id" => {
            raw.eos_token_id = read_token_id(reader, value_type)?;
        }
        "tokenizer.ggml.pad_token_id" => {
            raw.pad_token_id = read_token_id(reader, value_type)?;
        }
        "tokenizer.ggml.unk_token_id" => {
            raw.unk_token_id = read_token_id(reader, value_type)?;
        }
        "tokenizer.ggml.vocab_size" => {
            raw.declared_vocab_size = read_token_id(reader, value_type)?;
        }
        "tokenizer.ggml.added_tokens" => {
            if value_type == 9 {
                raw.added_tokens = read_string_array(reader)?;
            } else {
                skip_value(reader, value_type, 0)?;
            }
        }
        _ => skip_value(reader, value_type, 0)?,
    }
    Ok(())
}

fn read_token_id<R: Read>(reader: &mut R, value_type: u32) -> Result<Option<u32>, ModelError> {
    let value = read_scalar(reader, value_type)?;
    Ok(value.as_u64().and_then(|value| u32::try_from(value).ok()))
}

fn read_string_array<R: Read>(reader: &mut R) -> Result<Option<Vec<String>>, ModelError> {
    let item_type = read_u32(reader)?;
    let count = read_u64(reader)?;
    if count > MAX_ARRAY_ITEMS {
        return Err(ModelError::Invalid(format!(
            "metadata array of {count} items exceeds the limit"
        )));
    }
    if item_type != 8 {
        for _ in 0..count {
            skip_value(reader, item_type, 1)?;
        }
        return Ok(None);
    }
    let mut items = Vec::with_capacity(count.min(1_000_000) as usize);
    for _ in 0..count {
        items.push(read_string(reader, MAX_STRING_BYTES)?);
    }
    Ok(Some(items))
}

fn read_i32_array<R: Read>(reader: &mut R) -> Result<Option<Vec<i32>>, ModelError> {
    let item_type = read_u32(reader)?;
    let count = read_u64(reader)?;
    if count > MAX_ARRAY_ITEMS {
        return Err(ModelError::Invalid(format!(
            "metadata array of {count} items exceeds the limit"
        )));
    }
    if !matches!(item_type, 4 | 5) {
        for _ in 0..count {
            skip_value(reader, item_type, 1)?;
        }
        return Ok(None);
    }
    let mut items = Vec::with_capacity(count.min(1_000_000) as usize);
    for _ in 0..count {
        if item_type == 4 {
            items.push(read_u32(reader)? as i32);
        } else {
            let mut buffer = [0u8; 4];
            reader.read_exact(&mut buffer)?;
            items.push(i32::from_le_bytes(buffer));
        }
    }
    Ok(Some(items))
}

fn is_relevant_key(key: &str) -> bool {
    key.starts_with("general.")
        || [
            ".context_length",
            ".block_count",
            ".embedding_length",
            ".attention.head_count",
            ".attention.head_count_kv",
            ".attention.key_length",
            ".attention.value_length",
            ".expert_count",
            ".num_loops",
            ".nextn_predict_layers",
            ".expert_used_count",
            ".ple_params",
            ".latent_width",
            ".shared_expert",
            ".expert_shared_feed_forward_length",
            ".embedding_length_per_layer_input",
        ]
        .iter()
        .any(|suffix| key.ends_with(suffix))
}

/// Read the tensor table after the metadata. Only expert weight tensors are
/// measured. The data section is never read.
fn read_expert_tensor_info<R: Read>(
    reader: &mut R,
    tensor_count: u64,
    expert_count: Option<u32>,
) -> Result<(Option<u32>, Option<u64>, Option<u64>), ModelError> {
    const MAX_TENSORS: u64 = 10_000_000;
    if tensor_count > MAX_TENSORS {
        return Err(ModelError::Invalid(format!(
            "tensor count {tensor_count} is not plausible"
        )));
    }

    // (total bytes, expert tensor count) for each layer.
    let mut layer_bytes: HashMap<u32, (u64, u32)> = HashMap::new();
    let mut unknown_type = false;
    for _ in 0..tensor_count {
        let name = read_string(reader, MAX_KEY_BYTES)?;
        let dimensions = read_u32(reader)?;
        if dimensions > 8 {
            return Err(ModelError::Invalid(format!(
                "tensor '{name}' has {dimensions} dimensions"
            )));
        }
        let mut elements = 1u64;
        for _ in 0..dimensions {
            let dimension = read_u64(reader)?;
            elements = elements.checked_mul(dimension).ok_or_else(|| {
                ModelError::Invalid(format!("tensor '{name}' size overflows"))
            })?;
        }
        let tensor_type = read_u32(reader)?;
        let _offset = read_u64(reader)?;

        let Some(layer) = expert_layer(&name) else {
            continue;
        };
        let Some((block_elements, block_bytes)) = ggml_type_layout(tensor_type) else {
            // Do not skip silently: a partial sum would look like a valid and
            // too-small expert size. The plan must be disabled instead.
            unknown_type = true;
            continue;
        };
        let blocks = elements.div_ceil(block_elements);
        let bytes = blocks.checked_mul(block_bytes).ok_or_else(|| {
            ModelError::Invalid(format!("tensor '{name}' byte size overflows"))
        })?;
        let entry = layer_bytes.entry(layer).or_insert((0, 0));
        entry.0 = entry.0.saturating_add(bytes);
        entry.1 = entry.1.saturating_add(1);
    }

    let layer_count = layer_bytes.len() as u32;
    if layer_count == 0 {
        return Ok((None, None, None));
    }
    let Some(expert_count) = expert_count.filter(|count| *count > 0) else {
        return Ok((Some(layer_count), None, None));
    };
    // A valid MoE layer has the gate, up and down expert tensors. A layer with
    // fewer tensors is incomplete, so its size is not comparable.
    let complete = !unknown_type
        && layer_bytes
            .values()
            .all(|(_, tensor_count)| *tensor_count == 3);
    if !complete {
        return Ok((Some(layer_count), None, None));
    }
    let divisor = u64::from(expert_count);
    let sizes: Vec<u64> = layer_bytes
        .values()
        .map(|(bytes, _)| bytes.div_ceil(divisor))
        .collect();
    let min = sizes.iter().copied().min();
    let max = sizes.iter().copied().max();
    Ok((Some(layer_count), min, max))
}

fn expert_layer(name: &str) -> Option<u32> {
    let rest = name.strip_prefix("blk.")?;
    let (layer, tensor) = rest.split_once('.')?;
    if !matches!(
        tensor,
        "ffn_gate_exps.weight" | "ffn_up_exps.weight" | "ffn_down_exps.weight"
    ) {
        return None;
    }
    layer.parse().ok()
}

/// Elements per block and bytes per block for the common GGML tensor types.
/// An unknown type leaves the expert size unknown, so no cache plan is made.
fn ggml_type_layout(value: u32) -> Option<(u64, u64)> {
    match value {
        0 => Some((1, 4)),
        1 => Some((1, 2)),
        2 => Some((32, 18)),
        3 => Some((32, 20)),
        6 => Some((32, 22)),
        7 => Some((32, 24)),
        8 => Some((32, 34)),
        9 => Some((32, 36)),
        10 => Some((256, 84)),
        11 | 21 => Some((256, 110)),
        12 => Some((256, 144)),
        13 => Some((256, 176)),
        14 => Some((256, 210)),
        15 => Some((256, 292)),
        16 => Some((256, 66)),
        17 => Some((256, 74)),
        18 => Some((256, 98)),
        19 => Some((256, 50)),
        20 => Some((32, 18)),
        22 => Some((256, 82)),
        23 => Some((256, 136)),
        24 => Some((1, 1)),
        25 => Some((1, 2)),
        26 => Some((1, 4)),
        27 | 28 => Some((1, 8)),
        29 => Some((256, 56)),
        30 => Some((1, 2)),
        31 | 32 | 33 => Some((32, 18)),
        34 => Some((256, 54)),
        35 => Some((256, 66)),
        _ => None,
    }
}

fn read_u32<R: Read>(reader: &mut R) -> Result<u32, ModelError> {
    let mut buffer = [0u8; 4];
    reader.read_exact(&mut buffer)?;
    Ok(u32::from_le_bytes(buffer))
}

fn read_u64<R: Read>(reader: &mut R) -> Result<u64, ModelError> {
    let mut buffer = [0u8; 8];
    reader.read_exact(&mut buffer)?;
    Ok(u64::from_le_bytes(buffer))
}

fn read_i64<R: Read>(reader: &mut R) -> Result<i64, ModelError> {
    let mut buffer = [0u8; 8];
    reader.read_exact(&mut buffer)?;
    Ok(i64::from_le_bytes(buffer))
}

fn read_string<R: Read>(reader: &mut R, max_bytes: u64) -> Result<String, ModelError> {
    let length = read_u64(reader)?;
    if length > max_bytes {
        return Err(ModelError::Invalid(format!(
            "string length {length} exceeds limit {max_bytes}"
        )));
    }
    let mut buffer = vec![0u8; length as usize];
    reader.read_exact(&mut buffer)?;
    String::from_utf8(buffer)
        .map_err(|err| ModelError::Invalid(format!("metadata string is not UTF-8: {err}")))
}

fn read_scalar<R: Read>(reader: &mut R, value_type: u32) -> Result<MetaValue, ModelError> {
    let value = match value_type {
        0 => {
            let mut b = [0u8; 1];
            reader.read_exact(&mut b)?;
            MetaValue::UInt(b[0] as u64)
        }
        1 => {
            let mut b = [0u8; 1];
            reader.read_exact(&mut b)?;
            MetaValue::Int(b[0] as i8 as i64)
        }
        2 => {
            let mut b = [0u8; 2];
            reader.read_exact(&mut b)?;
            MetaValue::UInt(u16::from_le_bytes(b) as u64)
        }
        3 => {
            let mut b = [0u8; 2];
            reader.read_exact(&mut b)?;
            MetaValue::Int(i16::from_le_bytes(b) as i64)
        }
        4 => MetaValue::UInt(read_u32(reader)? as u64),
        5 => {
            let mut b = [0u8; 4];
            reader.read_exact(&mut b)?;
            MetaValue::Int(i32::from_le_bytes(b) as i64)
        }
        6 => {
            let mut b = [0u8; 4];
            reader.read_exact(&mut b)?;
            MetaValue::Float(f32::from_le_bytes(b) as f64)
        }
        7 => {
            let mut b = [0u8; 1];
            reader.read_exact(&mut b)?;
            MetaValue::Bool(b[0] != 0)
        }
        8 => MetaValue::Text(read_string(reader, MAX_STRING_BYTES)?),
        10 => MetaValue::UInt(read_u64(reader)?),
        11 => MetaValue::Int(read_i64(reader)?),
        12 => {
            let mut b = [0u8; 8];
            reader.read_exact(&mut b)?;
            MetaValue::Float(f64::from_le_bytes(b))
        }
        other => {
            return Err(ModelError::Invalid(format!(
                "unknown GGUF metadata value type {other}"
            )))
        }
    };
    Ok(value)
}

fn skip_value<R: Read>(reader: &mut R, value_type: u32, depth: usize) -> Result<(), ModelError> {
    if depth > MAX_DEPTH {
        return Err(ModelError::Invalid("GGUF metadata is nested too deeply".into()));
    }

    let fixed_size = match value_type {
        0 | 1 | 7 => Some(1),
        2 | 3 => Some(2),
        4 | 5 | 6 => Some(4),
        10 | 11 | 12 => Some(8),
        8 => {
            let length = read_u64(reader)?;
            if length > MAX_STRING_BYTES {
                return Err(ModelError::Invalid(format!(
                    "metadata string of {length} bytes exceeds the limit"
                )));
            }
            return skip_bytes(reader, length);
        }
        9 => {
            let item_type = read_u32(reader)?;
            let count = read_u64(reader)?;
            if count > MAX_ARRAY_ITEMS {
                return Err(ModelError::Invalid(format!(
                    "metadata array of {count} items exceeds the limit"
                )));
            }
            for _ in 0..count {
                skip_value(reader, item_type, depth + 1)?;
            }
            return Ok(());
        }
        other => {
            return Err(ModelError::Invalid(format!(
                "unknown GGUF metadata value type {other}"
            )))
        }
    };

    skip_bytes(reader, fixed_size.unwrap_or(0))
}

fn skip_bytes<R: Read>(reader: &mut R, mut remaining: u64) -> Result<(), ModelError> {
    let mut buffer = [0u8; 8192];
    while remaining > 0 {
        let take = remaining.min(buffer.len() as u64) as usize;
        reader.read_exact(&mut buffer[..take])?;
        remaining -= take as u64;
    }
    Ok(())
}

/// Quantization label for `general.file_type`, from llama.cpp `enum llama_ftype`.
///
/// This is not the `ggml_type` numbering. The two agree up to IQ2_XS (20),
/// then diverge: 21 is Q2_K_S, IQ3_S is 26, IQ4_XS is 30 (b12977).
fn quantization_name(file_type: u32) -> String {
    let name = match file_type {
        0 => "F32",
        1 => "F16",
        2 => "Q4_0",
        3 => "Q4_1",
        // Removed from current llama.cpp, kept for older files.
        4 => "Q4_1_SOME_F16",
        7 => "Q8_0",
        8 => "Q5_0",
        9 => "Q5_1",
        10 => "Q2_K",
        11 => "Q3_K_S",
        12 => "Q3_K_M",
        13 => "Q3_K_L",
        14 => "Q4_K_S",
        15 => "Q4_K_M",
        16 => "Q5_K_S",
        17 => "Q5_K_M",
        18 => "Q6_K",
        19 => "IQ2_XXS",
        20 => "IQ2_XS",
        21 => "Q2_K_S",
        22 => "IQ3_XS",
        23 => "IQ3_XXS",
        24 => "IQ1_S",
        25 => "IQ4_NL",
        26 => "IQ3_S",
        27 => "IQ3_M",
        28 => "IQ2_S",
        29 => "IQ2_M",
        30 => "IQ4_XS",
        31 => "IQ1_M",
        32 => "BF16",
        // 33..=35 were Q4_0 repack types and are no longer written.
        36 => "TQ1_0",
        37 => "TQ2_0",
        38 => "MXFP4_MOE",
        39 => "NVFP4",
        40 => "Q1_0",
        41 => "Q2_0",
        42 => "F8_E4M3",
        1024 => "GUESSED",
        other => return format!("UNKNOWN({other})"),
    };
    name.to_string()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    fn push_text(buffer: &mut Vec<u8>, text: &str) {
        buffer.extend_from_slice(&(text.len() as u64).to_le_bytes());
        buffer.extend_from_slice(text.as_bytes());
    }

    fn push_text_value(buffer: &mut Vec<u8>, key: &str, value: &str) {
        push_text(buffer, key);
        buffer.extend_from_slice(&8u32.to_le_bytes());
        push_text(buffer, value);
    }

    fn push_u32_value(buffer: &mut Vec<u8>, key: &str, value: u32) {
        push_text(buffer, key);
        buffer.extend_from_slice(&4u32.to_le_bytes());
        buffer.extend_from_slice(&value.to_le_bytes());
    }

    fn push_string_array(buffer: &mut Vec<u8>, key: &str, values: &[&str]) {
        push_text(buffer, key);
        buffer.extend_from_slice(&9u32.to_le_bytes());
        buffer.extend_from_slice(&8u32.to_le_bytes());
        buffer.extend_from_slice(&(values.len() as u64).to_le_bytes());
        for value in values {
            push_text(buffer, value);
        }
    }

    fn push_i32_array(buffer: &mut Vec<u8>, key: &str, values: &[i32]) {
        push_text(buffer, key);
        buffer.extend_from_slice(&9u32.to_le_bytes());
        buffer.extend_from_slice(&5u32.to_le_bytes());
        buffer.extend_from_slice(&(values.len() as u64).to_le_bytes());
        for value in values {
            buffer.extend_from_slice(&value.to_le_bytes());
        }
    }

    fn tokenizer_gguf(tokens: &[&str]) -> Vec<u8> {
        tokenizer_gguf_with_declared(tokens, None)
    }

    fn tokenizer_gguf_with_added(tokens: &[&str], added: &[&str]) -> Vec<u8> {
        let mut buffer = Vec::new();
        buffer.extend_from_slice(b"GGUF");
        buffer.extend_from_slice(&3u32.to_le_bytes());
        buffer.extend_from_slice(&0u64.to_le_bytes());
        buffer.extend_from_slice(&8u64.to_le_bytes());
        push_text_value(&mut buffer, "general.architecture", "llama");
        push_text_value(&mut buffer, "tokenizer.ggml.model", "llama");
        push_string_array(&mut buffer, "tokenizer.ggml.tokens", tokens);
        let types = vec![1i32; tokens.len()];
        push_i32_array(&mut buffer, "tokenizer.ggml.token_type", &types);
        push_string_array(&mut buffer, "tokenizer.ggml.merges", &["a b"]);
        push_string_array(&mut buffer, "tokenizer.ggml.added_tokens", added);
        push_u32_value(&mut buffer, "tokenizer.ggml.bos_token_id", 1);
        push_u32_value(&mut buffer, "tokenizer.ggml.eos_token_id", 2);
        buffer
    }

    fn tokenizer_gguf_with_declared(tokens: &[&str], declared_vocab_size: Option<u32>) -> Vec<u8> {
        let mut buffer = Vec::new();
        buffer.extend_from_slice(b"GGUF");
        buffer.extend_from_slice(&3u32.to_le_bytes());
        buffer.extend_from_slice(&0u64.to_le_bytes());
        let count = 7 + u64::from(declared_vocab_size.is_some());
        buffer.extend_from_slice(&count.to_le_bytes());
        push_text_value(&mut buffer, "general.architecture", "llama");
        push_text_value(&mut buffer, "tokenizer.ggml.model", "llama");
        push_string_array(&mut buffer, "tokenizer.ggml.tokens", tokens);
        let types = vec![1i32; tokens.len()];
        push_i32_array(&mut buffer, "tokenizer.ggml.token_type", &types);
        push_string_array(&mut buffer, "tokenizer.ggml.merges", &["a b"]);
        push_u32_value(&mut buffer, "tokenizer.ggml.bos_token_id", 1);
        push_u32_value(&mut buffer, "tokenizer.ggml.eos_token_id", 2);
        if let Some(declared) = declared_vocab_size {
            push_u32_value(&mut buffer, "tokenizer.ggml.vocab_size", declared);
        }
        buffer
    }

    fn push_tensor(buffer: &mut Vec<u8>, name: &str, dimensions: &[u64], tensor_type: u32) {
        push_text(buffer, name);
        buffer.extend_from_slice(&(dimensions.len() as u32).to_le_bytes());
        for dimension in dimensions {
            buffer.extend_from_slice(&dimension.to_le_bytes());
        }
        buffer.extend_from_slice(&tensor_type.to_le_bytes());
        buffer.extend_from_slice(&0u64.to_le_bytes());
    }

    fn tiny_moe_gguf() -> Vec<u8> {
        let mut buffer = Vec::new();
        buffer.extend_from_slice(b"GGUF");
        buffer.extend_from_slice(&3u32.to_le_bytes());
        buffer.extend_from_slice(&6u64.to_le_bytes());
        buffer.extend_from_slice(&5u64.to_le_bytes());
        push_text_value(&mut buffer, "general.architecture", "llama");
        push_u32_value(&mut buffer, "llama.block_count", 2);
        push_u32_value(&mut buffer, "llama.expert_count", 8);
        push_u32_value(&mut buffer, "llama.expert_used_count", 2);
        push_u32_value(&mut buffer, "llama.context_length", 4096);
        for layer in 0..2 {
            for tensor in ["ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"] {
                push_tensor(
                    &mut buffer,
                    &format!("blk.{layer}.{tensor}"),
                    &[4, 8, 8],
                    1,
                );
            }
        }
        buffer
    }

    fn looped_gguf() -> Vec<u8> {
        let mut buffer = Vec::new();
        buffer.extend_from_slice(b"GGUF");
        buffer.extend_from_slice(&3u32.to_le_bytes());
        buffer.extend_from_slice(&0u64.to_le_bytes());
        buffer.extend_from_slice(&5u64.to_le_bytes());
        push_text_value(&mut buffer, "general.architecture", "nanbeige");
        push_u32_value(&mut buffer, "nanbeige.block_count", 2);
        push_u32_value(&mut buffer, "nanbeige.num_loops", 3);
        push_u32_value(&mut buffer, "nanbeige.context_length", 4096);
        push_u32_value(&mut buffer, "nanbeige.embedding_length", 64);
        buffer
    }

    fn nextn_gguf() -> Vec<u8> {
        let mut buffer = Vec::new();
        buffer.extend_from_slice(b"GGUF");
        buffer.extend_from_slice(&3u32.to_le_bytes());
        buffer.extend_from_slice(&0u64.to_le_bytes());
        buffer.extend_from_slice(&4u64.to_le_bytes());
        push_text_value(&mut buffer, "general.architecture", "qwen4exp");
        push_u32_value(&mut buffer, "qwen4exp.block_count", 4);
        push_u32_value(&mut buffer, "qwen4exp.nextn_predict_layers", 1);
        push_u32_value(&mut buffer, "qwen4exp.context_length", 4096);
        buffer
    }

    fn push_u64_value(buffer: &mut Vec<u8>, key: &str, value: u64) {
        push_text(buffer, key);
        buffer.extend_from_slice(&10u32.to_le_bytes());
        buffer.extend_from_slice(&value.to_le_bytes());
    }

    fn qwen4_header_gguf() -> Vec<u8> {
        // Keys named as the real Qwen4-35B-A3B GGUF carries them
        // (architecture `qwen4exp`).
        let mut buffer = Vec::new();
        buffer.extend_from_slice(b"GGUF");
        buffer.extend_from_slice(&3u32.to_le_bytes());
        buffer.extend_from_slice(&0u64.to_le_bytes());
        buffer.extend_from_slice(&4u64.to_le_bytes());
        push_text_value(&mut buffer, "general.architecture", "qwen4exp");
        push_u32_value(&mut buffer, "qwen4exp.expert_shared_feed_forward_length", 512);
        push_u32_value(&mut buffer, "qwen4exp.embedding_length_per_layer_input", 128);
        push_u64_value(&mut buffer, "qwen4exp.ple_params", 1_000_000_000);
        buffer
    }

    /// The latent-MoE architecture facts the expert planner and the row
    /// need, read from the Qwen4 header: the latent attention width, the
    /// shared-expert size, and the PLE parameter count. The PLE count is
    /// documentation only -- the artifact's file size already includes the
    /// PLE shard's bytes, so the fit sum never adds it.
    #[test]
    fn moe_metadata_reads_latent_width_and_shared_expert_for_qwen4() {
        // The real Qwen4-35B-A3B header carries the shared expert under
        // `expert_shared_feed_forward_length` and the PLE path's width
        // under `embedding_length_per_layer_input`; there is no
        // `{arch}.latent_width` key on the live pack, so a header that
        // only carries the real keys parses shared_expert and the
        // per-layer width, and latent_width stays None.
        let mut reader = std::io::Cursor::new(qwen4_header_gguf());
        let info = read_gguf_info_from(&mut reader).unwrap();
        assert_eq!(info.shared_expert, Some(512));
        assert_eq!(info.per_layer_input_width, Some(128));
        assert_eq!(info.latent_width, None);
        assert_eq!(info.ple_params, Some(1_000_000_000));

        // An export that does write an explicit latent width parses it.
        let mut rebuilt = Vec::new();
        rebuilt.extend_from_slice(b"GGUF");
        rebuilt.extend_from_slice(&3u32.to_le_bytes());
        rebuilt.extend_from_slice(&0u64.to_le_bytes());
        rebuilt.extend_from_slice(&5u64.to_le_bytes());
        push_text_value(&mut rebuilt, "general.architecture", "qwen4");
        push_u32_value(&mut rebuilt, "qwen4.expert_shared_feed_forward_length", 512);
        push_u32_value(&mut rebuilt, "qwen4.embedding_length_per_layer_input", 128);
        push_u32_value(&mut rebuilt, "qwen4.latent_width", 1792);
        push_u64_value(&mut rebuilt, "qwen4.ple_params", 1_000_000_000);
        let mut reader = std::io::Cursor::new(rebuilt);
        let info = read_gguf_info_from(&mut reader).unwrap();
        assert_eq!(info.latent_width, Some(1792));
        assert_eq!(info.shared_expert, Some(512));
        assert_eq!(info.per_layer_input_width, Some(128));

        // A non-latent MoE carries none of the keys: None, never zero.
        let mut reader = std::io::Cursor::new(tokenizer_gguf(&["a", "b"]));
        let info = read_gguf_info_from(&mut reader).unwrap();
        assert_eq!(info.latent_width, None);
        assert_eq!(info.shared_expert, None);
        assert_eq!(info.per_layer_input_width, None);
        assert_eq!(info.ple_params, None);
    }

    /// The live header check, run against the real pack when it is on the
    /// machine: NEWTON_LIVE_GGUF names the split GGUF's shard 1. Ignored
    /// by default; the live registration run invokes it explicitly.
    #[test]
    #[ignore]
    fn qwen4_live_header_parses() {
        let path = std::env::var("NEWTON_LIVE_GGUF")
            .expect("set NEWTON_LIVE_GGUF to the live shard-1 path");
        let info = read_gguf_info(std::path::Path::new(&path)).unwrap();
        assert_eq!(info.architecture.as_deref(), Some("qwen4exp"));
        assert_eq!(info.expert_count, Some(256));
        assert_eq!(info.expert_used_count, Some(8));
        assert_eq!(info.shared_expert, Some(512));
        assert_eq!(info.per_layer_input_width, Some(128));
        // The header declares 41 blocks including the nextn block; the
        // parser subtracts it, matching llama.cpp's repeating-layer count.
        assert_eq!(info.block_count, Some(40));
        assert_eq!(info.context_length, Some(1_048_576));
    }

    #[test]
    fn a_nextn_block_is_not_a_repeating_layer() {
        let mut reader = std::io::Cursor::new(nextn_gguf());
        let info = read_gguf_info_from(&mut reader).unwrap();
        assert_eq!(info.block_count, Some(3));
    }

    #[test]
    fn looped_blocks_count_every_pass() {
        let mut reader = std::io::Cursor::new(looped_gguf());
        let info = read_gguf_info_from(&mut reader).unwrap();
        assert_eq!(info.block_count, Some(6));
    }

    #[test]
    fn reads_expert_tensor_sizes() {
        let mut reader = std::io::Cursor::new(tiny_moe_gguf());
        let info = read_gguf_info_from(&mut reader).unwrap();
        assert_eq!(info.expert_count, Some(8));
        assert_eq!(info.expert_used_count, Some(2));
        assert_eq!(info.moe_layer_count, Some(2));
        // 3 tensors x 256 F16 values = 1536 bytes per layer, then
        // 1536 / 8 experts = 192 bytes per expert in each layer.
        assert_eq!(info.expert_bytes_min, Some(192));
        assert_eq!(info.expert_bytes_max, Some(192));
    }

    fn mixed_layer_moe_gguf() -> Vec<u8> {
        let mut buffer = Vec::new();
        buffer.extend_from_slice(b"GGUF");
        buffer.extend_from_slice(&3u32.to_le_bytes());
        buffer.extend_from_slice(&6u64.to_le_bytes());
        buffer.extend_from_slice(&4u64.to_le_bytes());
        push_text_value(&mut buffer, "general.architecture", "llama");
        push_u32_value(&mut buffer, "llama.expert_count", 4);
        push_u32_value(&mut buffer, "llama.expert_used_count", 2);
        push_u32_value(&mut buffer, "llama.block_count", 2);
        for tensor in ["ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"] {
            push_tensor(&mut buffer, &format!("blk.0.{tensor}"), &[4, 8, 8], 1);
            push_tensor(&mut buffer, &format!("blk.1.{tensor}"), &[8, 8, 8], 1);
        }
        buffer
    }

    #[test]
    fn expert_size_can_differ_by_layer() {
        let mut reader = std::io::Cursor::new(mixed_layer_moe_gguf());
        let info = read_gguf_info_from(&mut reader).unwrap();
        assert_eq!(info.moe_layer_count, Some(2));
        // Layer 0: 1536 bytes / 4 experts = 384.
        // Layer 1: 3072 bytes / 4 experts = 768.
        assert_eq!(info.expert_bytes_min, Some(384));
        assert_eq!(info.expert_bytes_max, Some(768));
    }

    #[test]
    fn unknown_expert_type_does_not_produce_a_size() {
        let mut buffer = tiny_moe_gguf();
        // Replace the first tensor's F16 type with an unused type value.
        let marker = b"blk.0.ffn_gate_exps.weight";
        let start = buffer
            .windows(marker.len())
            .position(|window| window == marker)
            .unwrap();
        let type_offset = start + marker.len() + 4 + 3 * 8;
        buffer[type_offset..type_offset + 4].copy_from_slice(&999u32.to_le_bytes());
        let mut reader = std::io::Cursor::new(buffer);
        let info = read_gguf_info_from(&mut reader).unwrap();
        assert_eq!(info.expert_count, Some(8));
        assert_eq!(info.moe_layer_count, Some(2));
        assert_eq!(info.expert_bytes_min, None);
        assert_eq!(info.expert_bytes_max, None);
    }

    #[test]
    fn reads_a_real_mixtral_moe_fixture() {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/tinymoe2m.F16.gguf");
        let info = read_gguf_info(&path).unwrap();
        assert_eq!(info.architecture.as_deref(), Some("llama"));
        assert_eq!(info.expert_count, Some(4));
        assert_eq!(info.expert_used_count, Some(2));
        assert_eq!(info.moe_layer_count, Some(3));
        assert_eq!(info.expert_bytes_min, Some(270_336));
        assert_eq!(info.expert_bytes_max, Some(270_336));
        assert!(
            info.tokenizer.is_some(),
            "the real fixture must expose tokenizer metadata"
        );
    }

    fn tiny_gguf() -> Vec<u8> {
        let mut buffer = Vec::new();
        buffer.extend_from_slice(b"GGUF");
        buffer.extend_from_slice(&3u32.to_le_bytes());
        buffer.extend_from_slice(&0u64.to_le_bytes());
        buffer.extend_from_slice(&6u64.to_le_bytes());
        push_text_value(&mut buffer, "general.architecture", "llama");
        push_u32_value(&mut buffer, "general.file_type", 15);
        push_u32_value(&mut buffer, "llama.context_length", 8192);
        push_u32_value(&mut buffer, "llama.block_count", 32);
        push_u32_value(&mut buffer, "llama.embedding_length", 4096);
        push_u32_value(&mut buffer, "llama.attention.head_count", 32);
        buffer
    }

    #[test]
    fn reads_header_and_metadata() {
        let mut reader = std::io::Cursor::new(tiny_gguf());
        let info = read_gguf_info_from(&mut reader).unwrap();
        assert_eq!(info.version, 3);
        assert_eq!(info.architecture.as_deref(), Some("llama"));
        assert_eq!(info.quantization.as_deref(), Some("Q4_K_M"));
        assert_eq!(info.context_length, Some(8192));
        assert_eq!(info.block_count, Some(32));
        assert_eq!(info.embedding_length, Some(4096));
        assert_eq!(info.head_count, Some(32));
    }

    #[test]
    fn quantization_names_follow_llama_ftype() {
        // Values up to IQ2_XS agree with the ggml_type numbering; later
        // values do not, so 26 must be IQ3_S and 30 must be IQ4_XS.
        assert_eq!(quantization_name(20), "IQ2_XS");
        assert_eq!(quantization_name(21), "Q2_K_S");
        assert_eq!(quantization_name(22), "IQ3_XS");
        assert_eq!(quantization_name(23), "IQ3_XXS");
        assert_eq!(quantization_name(24), "IQ1_S");
        assert_eq!(quantization_name(25), "IQ4_NL");
        assert_eq!(quantization_name(26), "IQ3_S");
        assert_eq!(quantization_name(27), "IQ3_M");
        assert_eq!(quantization_name(28), "IQ2_S");
        assert_eq!(quantization_name(29), "IQ2_M");
        assert_eq!(quantization_name(30), "IQ4_XS");
        assert_eq!(quantization_name(31), "IQ1_M");
        assert_eq!(quantization_name(32), "BF16");
        assert_eq!(quantization_name(33), "UNKNOWN(33)");
        assert_eq!(quantization_name(36), "TQ1_0");
        assert_eq!(quantization_name(37), "TQ2_0");
        assert_eq!(quantization_name(1024), "GUESSED");
    }

    #[test]
    fn reads_tokenizer_identity() {
        let mut reader = std::io::Cursor::new(tokenizer_gguf(&["<s>", "</s>", "hello"]));
        let info = read_gguf_info_from(&mut reader).unwrap();
        let identity = info.tokenizer.expect("tokenizer identity");
        assert_eq!(identity.model_type, "llama");
        assert_eq!(identity.vocab_size, 3);
        assert!(identity.tokenizer_hash.starts_with("v1:"));
        assert_eq!(identity.tokenizer_hash.len(), 67);
        assert!(identity.special_tokens_hash.is_some());
        assert!(info.tokenizer_warnings.is_empty());
    }

    #[test]
    fn tokenizer_hash_is_versioned() {
        let mut reader = std::io::Cursor::new(tokenizer_gguf(&["a", "b"]));
        let info = read_gguf_info_from(&mut reader).unwrap();
        let identity = info.tokenizer.expect("tokenizer identity");
        assert!(identity.tokenizer_hash.starts_with("v1:"));
        assert!(identity
            .special_tokens_hash
            .expect("special tokens")
            .starts_with("v1:"));
    }

    #[test]
    fn declared_vocab_size_does_not_override_the_token_list() {
        let tokens: Vec<String> = (0..999).map(|index| format!("t{index}")).collect();
        let token_refs: Vec<&str> = tokens.iter().map(String::as_str).collect();
        let mut reader = std::io::Cursor::new(tokenizer_gguf_with_declared(
            &token_refs,
            Some(1000),
        ));
        let info = read_gguf_info_from(&mut reader).unwrap();
        let identity = info.tokenizer.expect("tokenizer identity");
        assert_eq!(identity.vocab_size, 999);
        assert!(info
            .tokenizer_warnings
            .contains(&TokenizerWarning::VocabSizeMismatch));
    }

    #[test]
    fn missing_token_list_with_declared_size_is_not_an_identity() {
        let mut buffer = Vec::new();
        buffer.extend_from_slice(b"GGUF");
        buffer.extend_from_slice(&3u32.to_le_bytes());
        buffer.extend_from_slice(&0u64.to_le_bytes());
        buffer.extend_from_slice(&2u64.to_le_bytes());
        push_text_value(&mut buffer, "general.architecture", "llama");
        push_u32_value(&mut buffer, "tokenizer.ggml.vocab_size", 1000);
        let mut reader = std::io::Cursor::new(buffer);
        let info = read_gguf_info_from(&mut reader).unwrap();
        assert!(info.tokenizer.is_none());
        assert!(info
            .tokenizer_warnings
            .contains(&TokenizerWarning::TokenListMissing));
    }

    #[test]
    fn length_prefixed_tokens_do_not_collide() {
        let first = read_gguf_info_from(&mut std::io::Cursor::new(tokenizer_gguf(&["ab", "c"])))
            .unwrap()
            .tokenizer
            .unwrap();
        let second = read_gguf_info_from(&mut std::io::Cursor::new(tokenizer_gguf(&["a", "bc"])))
            .unwrap()
            .tokenizer
            .unwrap();
        assert_eq!(first.vocab_size, second.vocab_size);
        assert_ne!(first.tokenizer_hash, second.tokenizer_hash);
    }

    #[test]
    fn added_token_order_does_not_change_the_hash() {
        let first = read_gguf_info_from(&mut std::io::Cursor::new(tokenizer_gguf_with_added(
            &["x", "y", "z"],
            &["z", "x"],
        )))
        .unwrap()
        .tokenizer
        .unwrap();
        let second = read_gguf_info_from(&mut std::io::Cursor::new(tokenizer_gguf_with_added(
            &["x", "y", "z"],
            &["x", "z"],
        )))
        .unwrap()
        .tokenizer
        .unwrap();
        assert_eq!(first.tokenizer_hash, second.tokenizer_hash);
    }

    #[test]
    fn same_vocab_size_with_different_tokens_has_different_hashes() {
        let first = read_gguf_info_from(&mut std::io::Cursor::new(tokenizer_gguf(&[
            "a", "b", "c",
        ])))
        .unwrap()
        .tokenizer
        .unwrap();
        let second = read_gguf_info_from(&mut std::io::Cursor::new(tokenizer_gguf(&[
            "a", "b", "d",
        ])))
        .unwrap()
        .tokenizer
        .unwrap();
        assert_eq!(first.vocab_size, second.vocab_size);
        assert_ne!(first.tokenizer_hash, second.tokenizer_hash);
        assert_eq!(
            newton_core::draft_compatible(&Some(first), &Some(second)),
            Err(newton_core::DraftIncompatibilityReason::TokenizerHashMismatch)
        );
    }

    #[test]
    fn missing_token_list_leaves_identity_none() {
        let mut reader = std::io::Cursor::new(tiny_gguf());
        let info = read_gguf_info_from(&mut reader).unwrap();
        assert!(info.tokenizer.is_none());
    }

    #[test]
    fn rejects_non_gguf() {
        let mut reader = std::io::Cursor::new(b"NOPE".to_vec());
        assert!(read_gguf_info_from(&mut reader).is_err());
    }

    fn test_dir() -> std::path::PathBuf {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../target/test-tmp");
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn reads_from_disk() {
        let path = test_dir().join(format!(
            "newton-gguf-test-{}-{}.gguf",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        {
            let mut file = File::create(&path).unwrap();
            file.write_all(&tiny_gguf()).unwrap();
        }
        let info = read_gguf_info(&path).unwrap();
        assert_eq!(info.block_count, Some(32));
        let _ = std::fs::remove_file(path);
    }
}
