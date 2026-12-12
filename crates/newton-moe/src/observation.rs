use std::fmt;

use newton_core::{Metric, MetricSource, RuntimeResourceDelta};

use crate::types::{
    BudgetObservation, ExpertCachePlan, MoeTelemetry, ObservationPolicy, ObservationWindow,
};

#[derive(Debug, Clone, PartialEq)]
pub enum ObservationError {
    SyntheticRejected(&'static str),
    EstimatedDecisionMetric(&'static str),
}

impl fmt::Display for ObservationError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::SyntheticRejected(metric) => {
                write!(formatter, "synthetic {metric} cannot train a budget decision")
            }
            Self::EstimatedDecisionMetric(metric) => {
                write!(formatter, "estimated {metric} cannot train a budget decision")
            }
        }
    }
}

impl std::error::Error for ObservationError {}

/// The only supported conversion from backend output to tuner input.
pub fn build_observation(
    plan: &ExpertCachePlan,
    telemetry: &MoeTelemetry,
    delta: &RuntimeResourceDelta,
    window: &ObservationWindow,
    policy: &ObservationPolicy,
) -> Result<BudgetObservation, ObservationError> {
    check_decision_source(
        "telemetry",
        telemetry.telemetry_source,
        policy.allow_synthetic,
    )?;
    let confidence = telemetry.confidence();
    check_any_source(
        "peak_vram",
        delta.actual_peak_vram_bytes.source,
        policy.allow_synthetic,
    )?;
    check_any_source(
        "peak_ram",
        delta.actual_peak_ram_bytes.source,
        policy.allow_synthetic,
    )?;

    let timestamp = window.timestamp;
    let vram_budget = plan.budget.vram_bytes;
    let budget_percent = if window.approved_vram_bytes == 0 {
        0.0
    } else {
        vram_budget as f32 / window.approved_vram_bytes as f32 * 100.0
    };

    Ok(BudgetObservation {
        budget_percent,
        vram_budget: Metric::backend_reported(vram_budget, timestamp),
        ram_budget: Metric::backend_reported(plan.budget.ram_bytes, timestamp),
        tokens_per_second: Metric::backend_reported(window.tokens_per_second, timestamp),
        hit_rate: Metric::backend_reported(telemetry.hit_rate(), timestamp),
        upload_bytes: Metric::backend_reported(telemetry.upload_bytes, timestamp),
        cpu_expert_pct: Metric::backend_reported(telemetry.cpu_pct(), timestamp),
        latency_ms: Metric::backend_reported(window.p99_latency_ms, timestamp),
        vram_peak_bytes: delta.actual_peak_vram_bytes.clone(),
        ram_peak_bytes: delta.actual_peak_ram_bytes.clone(),
        oom_events: Metric::backend_reported(window.oom_count, timestamp),
        telemetry_confidence: confidence,
    })
}

fn check_any_source(
    metric: &'static str,
    source: MetricSource,
    allow_synthetic: bool,
) -> Result<(), ObservationError> {
    if source == MetricSource::Synthetic && !allow_synthetic {
        return Err(ObservationError::SyntheticRejected(metric));
    }
    Ok(())
}

fn check_decision_source(
    metric: &'static str,
    source: MetricSource,
    allow_synthetic: bool,
) -> Result<(), ObservationError> {
    if source == MetricSource::Synthetic && !allow_synthetic {
        return Err(ObservationError::SyntheticRejected(metric));
    }
    if source == MetricSource::Estimated {
        return Err(ObservationError::EstimatedDecisionMetric(metric));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{
        ExpertCacheBudget, ExpertCacheMode, ColdExpertStrategy, ExpertEvictionPolicy,
        ExpertCachePlan, PrefetchPolicy,
    };
    use newton_core::{ArtifactId, ModelId};

    fn plan(vram_bytes: u64) -> ExpertCachePlan {
        ExpertCachePlan {
            mode: ExpertCacheMode::GlobalHot,
            budget: ExpertCacheBudget {
                vram_bytes,
                ..Default::default()
            },
            cold_strategy: ColdExpertStrategy::BackendManaged,
            eviction: ExpertEvictionPolicy::BackendManaged,
            prefetch: PrefetchPolicy::Disabled,
            budget_cap: crate::types::ExpertCacheBudgetCap::Uncapped,
            enforcement: crate::types::ExpertCacheEnforcement::Advisory,
            reasons: Vec::new(),
        }
    }

    fn telemetry(confidence: f32) -> MoeTelemetry {
        MoeTelemetry {
            cache_hits: 9,
            cache_misses: 1,
            upload_bytes: 1024,
            cpu_expert_ms: 20,
            elapsed_ms: 100,
            telemetry_confidence: confidence,
            telemetry_source: MetricSource::BackendReported,
            ..Default::default()
        }
    }

    fn delta() -> RuntimeResourceDelta {
        RuntimeResourceDelta {
            model_id: ModelId::new("model"),
            artifact_id: ArtifactId::from_sha256("abc"),
            backend: "mock".into(),
            hardware_id: "gpu".into(),
            workload: "chat".into(),
            planned_vram_bytes: 4 * 1024 * 1024 * 1024,
            actual_peak_vram_bytes: Metric::measured(4 * 1024 * 1024 * 1024, 1),
            planned_ram_bytes: 0,
            actual_peak_ram_bytes: Metric::measured(0, 1),
            kv_host_bytes: None,
        }
    }

    fn window() -> ObservationWindow {
        ObservationWindow {
            tokens_per_second: 21.0,
            p99_latency_ms: 40,
            oom_count: 0,
            timestamp: 1,
            approved_vram_bytes: 20 * 1024 * 1024 * 1024,
        }
    }

    #[test]
    fn builder_sets_backend_sources_and_percent() {
        let observation = build_observation(
            &plan(6 * 1024 * 1024 * 1024),
            &telemetry(1.0),
            &delta(),
            &window(),
            &ObservationPolicy::default(),
        )
        .unwrap();
        assert!((observation.budget_percent - 30.0).abs() < 0.01);
        assert_eq!(observation.tokens_per_second.value, 21.0);
        assert_eq!(observation.hit_rate.value, 0.9);
        assert_eq!(observation.cpu_expert_pct.value, 20.0);
        assert_eq!(
            observation.tokens_per_second.source,
            MetricSource::BackendReported
        );
        assert!(observation.may_train_policy());
    }

    #[test]
    fn low_confidence_is_built_for_the_tuner_to_filter() {
        let observation = build_observation(
            &plan(6 * 1024 * 1024 * 1024),
            &telemetry(0.2),
            &delta(),
            &window(),
            &ObservationPolicy::default(),
        )
        .unwrap();
        assert_eq!(observation.telemetry_confidence, 0.2);
    }

    #[test]
    fn synthetic_peak_is_rejected_by_default() {
        let mut delta = delta();
        delta.actual_peak_vram_bytes = Metric::synthetic(1, 1);
        let error = build_observation(
            &plan(6 * 1024 * 1024 * 1024),
            &telemetry(1.0),
            &delta,
            &window(),
            &ObservationPolicy::default(),
        )
        .unwrap_err();
        assert!(matches!(error, ObservationError::SyntheticRejected("peak_vram")));
    }

    #[test]
    fn synthetic_peak_is_allowed_with_explicit_flag() {
        let mut delta = delta();
        delta.actual_peak_vram_bytes = Metric::synthetic(1, 1);
        let policy = ObservationPolicy {
            allow_synthetic: true,
            ..Default::default()
        };
        let observation = build_observation(
            &plan(6 * 1024 * 1024 * 1024),
            &telemetry(1.0),
            &delta,
            &window(),
            &policy,
        )
        .unwrap();
        assert!(!observation.may_train_policy());
    }
}
