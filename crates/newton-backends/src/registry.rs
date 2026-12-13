use std::sync::Arc;

use newton_core::{
    Accelerator, BackendCapabilities, BackendMetrics, InferenceBackend, ModelFormat,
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

    pub fn register(&mut self, backend: Arc<dyn InferenceBackend>) {
        if let Some(index) = self
            .backends
            .iter()
            .position(|existing| existing.name() == backend.name())
        {
            self.backends[index] = backend;
        } else {
            self.backends.push(backend);
        }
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

    #[test]
    fn selects_mock_for_gguf_on_cpu() {
        let mut registry = BackendRegistry::new();
        registry.register(Arc::new(MockBackend::new()));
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
