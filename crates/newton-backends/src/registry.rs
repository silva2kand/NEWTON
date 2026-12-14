use std::sync::Arc;

use newton_core::{
    Accelerator, BackendCapabilities, BackendError, BackendMetrics, InferenceBackend,
    ModelFormat,
};
use serde::Serialize;

#[derive(Debug, Clone, Serialize)]
pub struct BackendSummary {
    pub name: String,
    pub capabilities: BackendCapabilities,
    pub metrics: BackendMetrics,
}

#[derive(Default)]
pub struct BackendRegistry {
    backends: Vec<Arc<dyn InferenceBackend>>,
}

impl BackendRegistry {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn is_empty(&self) -> bool {
        self.backends.is_empty()
    }

    /// Registers a backend after it declares itself honestly. A backend
    /// that declares `refusal_control` without its strength-scale doc is
    /// refused here, at startup: it would accept a
    /// `RuntimeSteering { strength }` profile and silently ignore the
    /// dial -- the spec_disabled_honored class, one layer over. The safe
    /// default is refusal, not silence.
    pub fn register(&mut self, backend: Arc<dyn InferenceBackend>) -> Result<(), BackendError> {
        let capabilities = backend.capabilities();
        if capabilities.refusal_control && capabilities.refusal_control_strength_doc.is_empty() {
            return Err(BackendError::new(
                "refusal_control_doc_required",
                format!(
                    "backend '{}' declares refusal_control but carries no strength-scale \
                     doc; a steering backend must document how it reads the normalized \
                     0.0..=1.0 scale (refusal_control_strength_doc)",
                    backend.name()
                ),
            ));
        }
        if let Some(index) = self
            .backends
            .iter()
            .position(|existing| existing.name() == backend.name())
        {
            self.backends[index] = backend;
        } else {
            self.backends.push(backend);
        }
        Ok(())
    }

    pub fn get(&self, name: &str) -> Option<Arc<dyn InferenceBackend>> {
        self.backends
            .iter()
            .find(|backend| backend.name() == name)
            .cloned()
    }

    pub fn list(&self) -> Vec<BackendSummary> {
        self.backends
            .iter()
            .map(|backend| BackendSummary {
                name: backend.name().to_string(),
                capabilities: backend.capabilities(),
                metrics: backend.metrics(),
            })
            .collect()
    }

    /// Pick the best backend for a format and accelerator. Capability
    /// negotiation happens here so callers never guess.
    pub fn select(
        &self,
        format: ModelFormat,
        accelerator: Accelerator,
    ) -> Option<Arc<dyn InferenceBackend>> {
        let mut best: Option<(i32, Arc<dyn InferenceBackend>)> = None;

        for backend in &self.backends {
            let capabilities = backend.capabilities();
            if !capabilities.supports_format(format) {
                continue;
            }
            let supports_target = capabilities.supports_accelerator(accelerator);
            let supports_cpu = capabilities.supports_accelerator(Accelerator::Cpu);
            if !supports_target && !supports_cpu {
                continue;
            }

            let mut score = 0;
            if acceleration_matches(accelerator, &capabilities) {
                score += 3;
            }
            if backend.name() != "mock" {
                score += 2;
            }
            if supports_cpu {
                score += 1;
            }

            match &best {
                Some((best_score, _)) if *best_score >= score => {}
                _ => best = Some((score, backend.clone())),
            }
        }

        best.map(|(_, backend)| backend)
    }
}

fn acceleration_matches(accelerator: Accelerator, capabilities: &BackendCapabilities) -> bool {
    match accelerator {
        Accelerator::Cpu => capabilities.supports_accelerator(Accelerator::Cpu),
        _ => capabilities.supports_accelerator(accelerator),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mock::MockBackend;
    use newton_core::HardwareInfo;

    #[test]
    fn refusal_control_with_empty_doc_refuses_at_startup() {
        // A steering backend that cannot say how it reads the dial is a
        // declaration no code path can honor honestly: the registry
        // refuses it at registration, naming the backend. With the doc,
        // the same backend registers.
        struct SteeringBackend {
            doc: String,
        }
        #[async_trait::async_trait]
        impl InferenceBackend for SteeringBackend {
            fn name(&self) -> &str {
                "steering"
            }
            fn capabilities(&self) -> BackendCapabilities {
                BackendCapabilities {
                    formats: vec![ModelFormat::Gguf],
                    accelerators: vec![Accelerator::Cpu],
                    refusal_control: true,
                    refusal_control_strength_doc: self.doc.clone(),
                    ..BackendCapabilities::default()
                }
            }
            fn metrics(&self) -> BackendMetrics {
                BackendMetrics::default()
            }
            async fn detect_hardware(&self) -> newton_core::Result<HardwareInfo> {
                Ok(HardwareInfo::default())
            }
            async fn load_model(
                &self,
                _config: newton_core::ModelLoadConfig,
            ) -> newton_core::Result<newton_core::ModelHandle> {
                Err(BackendError::new("bad_request", "not a real backend"))
            }
            async fn generate(
                &self,
                _handle: &newton_core::ModelHandle,
                _request: newton_core::GenerationRequest,
                _cancel: tokio_util::sync::CancellationToken,
            ) -> newton_core::Result<newton_core::GenerationStream> {
                Err(BackendError::new("bad_request", "not a real backend"))
            }
            async fn unload_model(
                &self,
                _handle: newton_core::ModelHandle,
            ) -> newton_core::Result<()> {
                Ok(())
            }
        }

        let mut registry = BackendRegistry::new();
        let error = registry
            .register(Arc::new(SteeringBackend { doc: String::new() }))
            .expect_err("an undocumented steering backend refuses");
        assert_eq!(error.code, "refusal_control_doc_required");
        assert!(
            error.message.contains("'steering'"),
            "the refusal names the backend: {}",
            error.message
        );
        assert!(
            registry.select(ModelFormat::Gguf, Accelerator::Cpu).is_none(),
            "the refused backend is not registered"
        );

        registry
            .register(Arc::new(SteeringBackend {
                doc: "linear 0.0..=1.0; see docs/steering".to_string(),
            }))
            .expect("a documented steering backend registers");
        assert!(
            registry
                .select(ModelFormat::Gguf, Accelerator::Cpu)
                .is_some(),
            "the documented backend is registered"
        );
    }

    #[test]
    fn selects_mock_for_gguf_on_cpu() {
        let mut registry = BackendRegistry::new();
        registry
            .register(Arc::new(MockBackend::new()))
            .expect("the mock registers");
        let selected = registry.select(ModelFormat::Gguf, Accelerator::Cpu).unwrap();
        assert_eq!(selected.name(), "mock");
    }

    #[test]
    fn returns_none_for_unsupported_format() {
        let registry = BackendRegistry::new();
        assert!(registry
            .select(ModelFormat::SafeTensors, Accelerator::Cpu)
            .is_none());
    }
}
