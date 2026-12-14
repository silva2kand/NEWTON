use std::collections::BTreeMap;
use std::fmt;

use serde::{Deserialize, Serialize};
use serde_json::Value;

/// The task family a virtual model can route. Names match the product lexicon.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Capability {
    #[serde(rename = "chat.general")]
    ChatGeneral,
    Reasoning,
    Coding,
    Vision,
    Ocr,
    #[serde(rename = "asr")]
    SpeechToText,
    #[serde(rename = "tts")]
    TextToSpeech,
    Memory,
}

/// Weights identity. `Native` is the original file; `Abliterated` is a
/// separately prepared model; `Custom` is any other named variant.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ModelVariant {
    #[default]
    Native,
    Abliterated,
    Custom {
        label: String,
    },
}

/// The refusal posture a profile declares. It is descriptive intent, never
/// an engine switch and never a measured fact: enforcement rides on a
/// backend's declared capabilities, and the compliance numbers live on the
/// artifact as `RefusalMeasurement` records, not here.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RefusalPolicy {
    /// The weights answer as they were trained.
    #[default]
    Native,
    /// Refusals are softened by prompt or template work on native weights.
    Softened,
    /// The profile runs abliterated weights.
    Abliterated,
    /// Refusal behaviour is steered at runtime by a backend that declares
    /// `refusal_control`. The strength is the recorded knob: a future
    /// backend that honors steering reads it, and the profile round-trips
    /// it -- a unit variant would drop the dial and leave nothing to honor.
    RuntimeSteering {
        /// 0.0 (no steering) ..= 1.0 (maximum steering).
        strength: f32,
    },
}

impl RefusalPolicy {
    /// The plain names for the unit variants, as stored in the profile
    /// column's legacy rows and in error text.
    pub fn from_str(value: &str) -> Option<Self> {
        match value {
            "native" => Some(Self::Native),
            "softened" => Some(Self::Softened),
            "abliterated" => Some(Self::Abliterated),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct GenerationSettings {
    #[serde(default)]
    pub temperature: Option<f32>,
    #[serde(default)]
    pub top_p: Option<f32>,
    #[serde(default)]
    pub max_tokens: Option<u32>,
    #[serde(default)]
    pub stop: Vec<String>,
}

/// Hints only. The Resource Scheduler has final authority over placement.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct RuntimeSettings {
    #[serde(default)]
    pub context_tokens: Option<u32>,
    #[serde(default)]
    pub gpu_layers: Option<u32>,
    #[serde(default)]
    pub threads: Option<u32>,
    #[serde(default)]
    pub extra: BTreeMap<String, Value>,
}

/// Behaviour profile. It is independent of the inference backend, so the same
/// profile can move between compatible backends.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModelProfile {
    pub id: String,
    pub name: String,
    pub model_id: i64,
    /// Registry identity of the exact variant this profile uses. When it is
    /// set, Newton resolves the artifact from the variant table. The numeric
    /// `model_id` stays for compatibility until the migration is complete.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub variant_id: Option<String>,
    #[serde(default)]
    pub variant: ModelVariant,
    #[serde(default)]
    pub system_prompt: String,
    #[serde(default)]
    pub generation: GenerationSettings,
    #[serde(default)]
    pub runtime: RuntimeSettings,
    /// Opaque behaviour metadata. Newton never treats an entry here as a magic
    /// engine switch; a backend must declare enforcement in its capabilities.
    #[serde(default)]
    pub metadata: BTreeMap<String, Value>,
    #[serde(default)]
    pub tool_permissions: Vec<String>,
    /// The declared refusal posture. Descriptive only: a compliance number
    /// never appears on a profile -- measurements live on the artifact.
    #[serde(default)]
    pub refusal_policy: RefusalPolicy,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CapabilityBinding {
    pub capability: Capability,
    pub model_id: i64,
    #[serde(default)]
    pub profile_id: Option<String>,
    /// Lower values win. Ties keep the order in the list.
    #[serde(default)]
    pub priority: u32,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VirtualModel {
    pub id: String,
    pub name: String,
    #[serde(default)]
    pub bindings: Vec<CapabilityBinding>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ResolvedBinding {
    pub virtual_model_id: String,
    pub virtual_model_name: String,
    pub capability: Capability,
    pub model_id: i64,
    pub profile: Option<ModelProfile>,
    pub variant: ModelVariant,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ResolveError {
    NoBinding(String),
    ProfileNotFound(String),
    ModelMismatch {
        binding_model_id: i64,
        profile_model_id: i64,
    },
    DuplicateProfile(String),
}

impl fmt::Display for ResolveError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NoBinding(capability) => {
                write!(f, "virtual model has no binding for {capability}")
            }
            Self::ProfileNotFound(id) => write!(f, "profile '{id}' was not found"),
            Self::ModelMismatch {
                binding_model_id,
                profile_model_id,
            } => write!(
                f,
                "profile targets model {profile_model_id}, but binding targets model {binding_model_id}"
            ),
            Self::DuplicateProfile(id) => write!(f, "duplicate profile id '{id}'"),
        }
    }
}

impl std::error::Error for ResolveError {}

/// Pick the highest-priority binding for a capability and attach its profile.
/// This function is deterministic; no scoring or model guessing.
pub fn resolve_binding(
    virtual_model: &VirtualModel,
    capability: Capability,
    profiles: &[ModelProfile],
) -> Result<ResolvedBinding, ResolveError> {
    let binding = virtual_model
        .bindings
        .iter()
        .filter(|binding| binding.capability == capability)
        .min_by_key(|binding| binding.priority)
        .ok_or_else(|| {
            ResolveError::NoBinding(format!(
                "{} ({capability:?})",
                virtual_model.name
            ))
        })?;

    let profile = match &binding.profile_id {
        Some(profile_id) => {
            let found = profiles
                .iter()
                .find(|profile| &profile.id == profile_id)
                .ok_or_else(|| ResolveError::ProfileNotFound(profile_id.clone()))?;
            if found.model_id != binding.model_id {
                return Err(ResolveError::ModelMismatch {
                    binding_model_id: binding.model_id,
                    profile_model_id: found.model_id,
                });
            }
            Some(found.clone())
        }
        None => None,
    };

    Ok(ResolvedBinding {
        virtual_model_id: virtual_model.id.clone(),
        virtual_model_name: virtual_model.name.clone(),
        capability,
        model_id: binding.model_id,
        variant: profile
            .as_ref()
            .map(|profile| profile.variant.clone())
            .unwrap_or_default(),
        profile,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn profile(id: &str, model_id: i64) -> ModelProfile {
        ModelProfile {
            id: id.into(),
            name: id.into(),
            model_id,
            variant_id: None,
            variant: ModelVariant::Native,
            system_prompt: "be terse".into(),
            generation: GenerationSettings::default(),
            runtime: RuntimeSettings::default(),
            metadata: BTreeMap::new(),
            tool_permissions: Vec::new(),
            refusal_policy: RefusalPolicy::Native,
        }
    }

    fn virtual_model() -> VirtualModel {
        VirtualModel {
            id: "hermes-prime".into(),
            name: "Hermes Prime".into(),
            bindings: vec![
                CapabilityBinding {
                    capability: Capability::Coding,
                    model_id: 2,
                    profile_id: Some("developer".into()),
                    priority: 0,
                },
                CapabilityBinding {
                    capability: Capability::Coding,
                    model_id: 3,
                    profile_id: None,
                    priority: 10,
                },
                CapabilityBinding {
                    capability: Capability::Reasoning,
                    model_id: 1,
                    profile_id: None,
                    priority: 0,
                },
            ],
        }
    }

    #[test]
    fn resolves_lowest_priority_binding() {
        let profiles = vec![profile("developer", 2)];
        let resolved =
            resolve_binding(&virtual_model(), Capability::Coding, &profiles).unwrap();
        assert_eq!(resolved.model_id, 2);
        assert_eq!(resolved.profile.unwrap().id, "developer");
        assert_eq!(resolved.variant, ModelVariant::Native);
    }

    #[test]
    fn rejects_missing_binding() {
        let error = resolve_binding(&virtual_model(), Capability::Vision, &[]).unwrap_err();
        assert!(matches!(error, ResolveError::NoBinding(_)));
    }

    #[test]
    fn rejects_profile_model_mismatch() {
        let profiles = vec![profile("developer", 99)];
        let error =
            resolve_binding(&virtual_model(), Capability::Coding, &profiles).unwrap_err();
        assert!(matches!(error, ResolveError::ModelMismatch { .. }));
    }
}
