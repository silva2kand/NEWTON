use std::fmt;

use serde::{Deserialize, Serialize};

use crate::capabilities::ModelFormat;
use crate::profile::ModelVariant;

/// Stable public identity for a logical model. Database row IDs must not be
/// used in public contracts.
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(transparent)]
pub struct ModelId(String);

impl ModelId {
    pub fn new(value: impl Into<String>) -> Self {
        Self(value.into())
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for ModelId {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.0)
    }
}

/// Identity of exact model bytes. Use `from_sha256` so the ID is
/// content-addressed and does not change when a database is migrated.
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(transparent)]
pub struct ArtifactId(String);

impl ArtifactId {
    pub fn new(value: impl Into<String>) -> Self {
        Self(value.into())
    }

    pub fn from_sha256(sha256: &str) -> Self {
        Self(format!("sha256:{}", sha256.to_ascii_lowercase()))
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for ArtifactId {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.0)
    }
}

/// Identity of a named model configuration. The definition includes the
/// artifact and the variant label.
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(transparent)]
pub struct VariantId(String);

impl VariantId {
    pub fn new(value: impl Into<String>) -> Self {
        Self(value.into())
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for VariantId {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.0)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VerificationLevel {
    /// Size, modification time and file identity. This detects ordinary
    /// changes, not a deliberate rewrite with restored metadata.
    Fast,
    /// Recalculate SHA-256 and compare with the registered digest.
    Full,
}

/// A cheap fingerprint for the fast path. It is not cryptographic proof.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ArtifactFingerprint {
    pub size_bytes: u64,
    pub modified_at: u64,
    pub file_identity: Option<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct VerificationPolicy {
    pub level: VerificationLevel,
}

impl Default for VerificationPolicy {
    fn default() -> Self {
        Self {
            level: VerificationLevel::Full,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelProvenance {
    /// For example `local-import`, `huggingface` or `converted`.
    pub source: String,
    #[serde(default)]
    pub download_url: Option<String>,
    pub imported_at: u64,
    pub original_filename: String,
}

/// A physical model file. The hash is calculated by Newton, never trusted from
/// a backend.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModelArtifact {
    pub id: ArtifactId,
    pub sha256: String,
    pub path: String,
    pub size_bytes: u64,
    pub format: ModelFormat,
    /// Set after a successful local verification.
    #[serde(default)]
    pub verified_at: Option<u64>,
    pub provenance: ModelProvenance,
}

/// Logical model identity. It has no file path and no artifact hash; those
/// belong to `ModelArtifact`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RegisteredModel {
    pub id: ModelId,
    pub display_name: String,
    pub architecture: String,
    #[serde(default)]
    pub parameter_count: Option<u64>,
    #[serde(default)]
    pub license: Option<String>,
    #[serde(default)]
    pub backend_compatibility: Vec<String>,
}

/// A named relationship between a logical model and one verified artifact.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RegisteredVariant {
    pub id: VariantId,
    pub model_id: ModelId,
    pub artifact_id: ArtifactId,
    pub variant: ModelVariant,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MetricSource {
    Measured,
    /// The safe default: an unlabeled value cannot train policy.
    #[default]
    Estimated,
    BackendReported,
    Synthetic,
}

impl MetricSource {
    /// Only measured and backend-reported values may train production policy.
    pub fn may_train_policy(self) -> bool {
        matches!(self, Self::Measured | Self::BackendReported)
    }
}

/// Every important measurement carries its origin and timestamp.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Metric<T> {
    pub value: T,
    pub source: MetricSource,
    pub timestamp: u64,
}

impl<T> Metric<T> {
    pub fn new(value: T, source: MetricSource, timestamp: u64) -> Self {
        Self {
            value,
            source,
            timestamp,
        }
    }

    pub fn measured(value: T, timestamp: u64) -> Self {
        Self::new(value, MetricSource::Measured, timestamp)
    }

    pub fn estimated(value: T, timestamp: u64) -> Self {
        Self::new(value, MetricSource::Estimated, timestamp)
    }

    pub fn backend_reported(value: T, timestamp: u64) -> Self {
        Self::new(value, MetricSource::BackendReported, timestamp)
    }

    pub fn synthetic(value: T, timestamp: u64) -> Self {
        Self::new(value, MetricSource::Synthetic, timestamp)
    }
}

/// The scheduler's planned claim compared with the observed peak. This is the
/// input for ledger-drift learning.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RuntimeResourceDelta {
    pub model_id: ModelId,
    pub artifact_id: ArtifactId,
    pub backend: String,
    pub hardware_id: String,
    pub workload: String,
    pub planned_vram_bytes: u64,
    pub actual_peak_vram_bytes: Metric<u64>,
    pub planned_ram_bytes: u64,
    pub actual_peak_ram_bytes: Metric<u64>,
    /// KV bytes the backend moved to host RAM, when it splits the cache under
    /// `kv_offload`. `None` means the backend does not report a split; an
    /// unknown value is never written as zero.
    #[serde(default)]
    pub kv_host_bytes: Option<u64>,
}

impl RuntimeResourceDelta {
    pub fn vram_delta_bytes(&self) -> i64 {
        self.actual_peak_vram_bytes.value as i64 - self.planned_vram_bytes as i64
    }

    pub fn ram_delta_bytes(&self) -> i64 {
        self.actual_peak_ram_bytes.value as i64 - self.planned_ram_bytes as i64
    }

    pub fn may_train_policy(&self) -> bool {
        self.actual_peak_vram_bytes.source.may_train_policy()
            && self.actual_peak_ram_bytes.source.may_train_policy()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn artifact() -> ModelArtifact {
        ModelArtifact {
            id: ArtifactId::from_sha256("ABC123"),
            sha256: "abc123".into(),
            path: "C:/models/bonsai.Q4_K_M.gguf".into(),
            size_bytes: 16_000_000,
            format: ModelFormat::Gguf,
            verified_at: Some(1),
            provenance: ModelProvenance {
                source: "local-import".into(),
                download_url: None,
                imported_at: 1,
                original_filename: "bonsai.Q4_K_M.gguf".into(),
            },
        }
    }

    #[test]
    fn identities_are_transparent_in_json() {
        let id = ModelId::new("model_bonsai_27b");
        assert_eq!(serde_json::to_string(&id).unwrap(), "\"model_bonsai_27b\"");
        assert_eq!(
            ArtifactId::from_sha256("ABC123").as_str(),
            "sha256:abc123"
        );
        assert_eq!(VariantId::new("native").to_string(), "native");
    }

    #[test]
    fn artifact_identity_keeps_hash_separate_from_model_identity() {
        let model = RegisteredModel {
            id: ModelId::new("bonsai-27b"),
            display_name: "Bonsai 27B".into(),
            architecture: "bonsai".into(),
            parameter_count: Some(27_000_000_000),
            license: Some("apache-2.0".into()),
            backend_compatibility: vec!["llama.cpp".into()],
        };
        let variant = RegisteredVariant {
            id: VariantId::new("bonsai-27b-native-q4"),
            model_id: model.id.clone(),
            artifact_id: artifact().id,
            variant: ModelVariant::Native,
        };
        assert_eq!(variant.model_id, model.id);
        assert_eq!(variant.artifact_id.as_str(), "sha256:abc123");
    }

    #[test]
    fn synthetic_metrics_cannot_train_policy() {
        let metric = Metric::synthetic(42u64, 10);
        assert!(!metric.source.may_train_policy());
        assert!(Metric::backend_reported(42u64, 10)
            .source
            .may_train_policy());
        assert!(!Metric::estimated(42u64, 10).source.may_train_policy());
    }

    #[test]
    fn runtime_delta_is_signed_and_trust_aware() {
        let delta = RuntimeResourceDelta {
            model_id: ModelId::new("m"),
            artifact_id: ArtifactId::from_sha256("abc"),
            backend: "mock".into(),
            hardware_id: "gpu".into(),
            workload: "chat".into(),
            planned_vram_bytes: 100,
            actual_peak_vram_bytes: Metric::measured(140, 1),
            planned_ram_bytes: 500,
            actual_peak_ram_bytes: Metric::synthetic(400, 1),
            kv_host_bytes: None,
        };
        assert_eq!(delta.vram_delta_bytes(), 40);
        assert_eq!(delta.ram_delta_bytes(), -100);
        assert!(!delta.may_train_policy());
    }
}
