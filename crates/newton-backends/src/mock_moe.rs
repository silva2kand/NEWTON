use std::fmt;
use std::sync::atomic::{AtomicU64, Ordering};

use newton_core::{ArtifactId, Metric, ModelId, RuntimeResourceDelta};
use newton_moe::{
    ExpertCacheBudgetPolicy, ExpertCacheMode, ExpertCachePlan, MoeTelemetry, ObservationWindow,
};

const GIB: f64 = 1024.0 * 1024.0 * 1024.0;

#[derive(Debug, Clone, PartialEq)]
pub enum MockPerformanceProfile {
    /// 4 GB -> 18 t/s, 6 GB -> 21 t/s, 8 GB -> 21.3 t/s.
    DiminishingReturns,
    LinearThenFlat {
        per_gb_gain: f32,
        ceiling_tok_s: f32,
    },
    Flat,
    Degrading,
}

#[derive(Debug, Clone, PartialEq)]
pub struct MockBackendConfig {
    pub profile: MockPerformanceProfile,
    pub inject_noise: bool,
    pub noise_seed: u64,
    /// The Nth MoE observation returns an OOM result.
    pub oom_on_observation: Option<u64>,
    /// Backend telemetry confidence, 0.0 to 1.0.
    pub telemetry_confidence: f32,
}

impl Default for MockBackendConfig {
    fn default() -> Self {
        Self {
            profile: MockPerformanceProfile::DiminishingReturns,
            inject_noise: false,
            noise_seed: 1,
            oom_on_observation: None,
            telemetry_confidence: 1.0,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MockPerformance {
    pub tok_per_s: f64,
    pub upload_bytes: u64,
    pub hit_rate: f64,
}

impl MockPerformanceProfile {
    pub fn evaluate(&self, cache_bytes: u64) -> MockPerformance {
        let gb = cache_bytes as f64 / GIB;
        match self {
            Self::DiminishingReturns => interpolate(
                gb,
                &[
                    (0.0, 12.0, 4.0, 0.40),
                    (4.0, 18.0, 2.0, 0.80),
                    (6.0, 21.0, 1.0, 0.90),
                    (8.0, 21.3, 0.8, 0.93),
                ],
            ),
            Self::LinearThenFlat {
                per_gb_gain,
                ceiling_tok_s,
            } => MockPerformance {
                tok_per_s: (10.0 + gb * f64::from(*per_gb_gain))
                    .min(f64::from(*ceiling_tok_s)),
                upload_bytes: GIB as u64,
                hit_rate: 0.85,
            },
            Self::Flat => MockPerformance {
                tok_per_s: 20.0,
                upload_bytes: GIB as u64,
                hit_rate: 0.85,
            },
            Self::Degrading => MockPerformance {
                tok_per_s: (30.0 - 4.0 * gb).max(5.0),
                upload_bytes: (0.5 * GIB + gb * GIB) as u64,
                hit_rate: (0.9 - 0.05 * gb).max(0.4),
            },
        }
    }
}

fn interpolate(gb: f64, points: &[(f64, f64, f64, f64)]) -> MockPerformance {
    if gb <= points[0].0 {
        let point = points[0];
        return MockPerformance {
            tok_per_s: point.1,
            upload_bytes: (point.2 * GIB) as u64,
            hit_rate: point.3,
        };
    }
    for pair in points.windows(2) {
        let (left, right) = (pair[0], pair[1]);
        if gb <= right.0 {
            let span = right.0 - left.0;
            let t = if span == 0.0 { 0.0 } else { (gb - left.0) / span };
            return MockPerformance {
                tok_per_s: left.1 + (right.1 - left.1) * t,
                upload_bytes: ((left.2 + (right.2 - left.2) * t) * GIB) as u64,
                hit_rate: left.3 + (right.3 - left.3) * t,
            };
        }
    }
    let point = *points.last().unwrap();
    MockPerformance {
        tok_per_s: point.1,
        upload_bytes: (point.2 * GIB) as u64,
        hit_rate: point.3,
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct MockRunContext {
    pub model_id: ModelId,
    pub artifact_id: ArtifactId,
    pub hardware_id: String,
    pub workload: String,
}

#[derive(Debug, Clone, PartialEq)]
pub struct MockMoeRun {
    pub telemetry: MoeTelemetry,
    pub delta: RuntimeResourceDelta,
    pub tokens_per_second: f64,
    pub p99_latency_ms: u64,
    pub oom: bool,
    pub observation_index: u64,
}

impl MockMoeRun {
    pub fn window(&self, approved_vram_bytes: u64, timestamp: u64) -> ObservationWindow {
        ObservationWindow {
            tokens_per_second: self.tokens_per_second,
            p99_latency_ms: self.p99_latency_ms,
            oom_count: u64::from(self.oom),
            timestamp,
            approved_vram_bytes,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum MockMoeError {
    InvalidPolicy(&'static str),
    NoApprovedVram,
    PlanOutOfPolicy { percent: f32, min: f32, max: f32 },
}

impl fmt::Display for MockMoeError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidPolicy(reason) => write!(formatter, "invalid budget policy: {reason}"),
            Self::NoApprovedVram => write!(formatter, "the scheduler approved no VRAM"),
            Self::PlanOutOfPolicy { percent, min, max } => write!(
                formatter,
                "plan uses {percent:.1}% VRAM, outside the allowed {min:.1}% to {max:.1}%"
            ),
        }
    }
}

impl std::error::Error for MockMoeError {}

pub struct MockMoeBackend {
    config: MockBackendConfig,
    observations: AtomicU64,
}

impl MockMoeBackend {
    pub fn new(config: MockBackendConfig) -> Self {
        Self {
            config,
            observations: AtomicU64::new(0),
        }
    }

    pub fn config(&self) -> &MockBackendConfig {
        &self.config
    }

    pub fn execute(
        &self,
        plan: &ExpertCachePlan,
        policy: &ExpertCacheBudgetPolicy,
        approved_vram_bytes: u64,
        context: &MockRunContext,
    ) -> Result<MockMoeRun, MockMoeError> {
        policy.validate().map_err(MockMoeError::InvalidPolicy)?;
        if approved_vram_bytes == 0 {
            return Err(MockMoeError::NoApprovedVram);
        }
        let percent = plan.budget.vram_bytes as f32 / approved_vram_bytes as f32 * 100.0;
        if plan.mode != ExpertCacheMode::Disabled
            && (percent < policy.min_percent
                || percent > policy.max_percent
                || plan.budget.vram_bytes > approved_vram_bytes)
        {
            return Err(MockMoeError::PlanOutOfPolicy {
                percent,
                min: policy.min_percent,
                max: policy.max_percent,
            });
        }

        let index = self.observations.fetch_add(1, Ordering::SeqCst) + 1;
        let oom = self.config.oom_on_observation == Some(index);
        let mut performance = self.config.profile.evaluate(plan.budget.vram_bytes);
        if self.config.inject_noise && !oom {
            let factor = 1.0 + self.noise(index) * 0.05;
            performance.tok_per_s *= factor;
            performance.hit_rate = (performance.hit_rate * factor).clamp(0.0, 1.0);
            performance.upload_bytes =
                (performance.upload_bytes as f64 * factor).max(1.0) as u64;
        }
        if oom {
            performance.tok_per_s = 0.0;
            performance.hit_rate = 0.0;
            performance.upload_bytes = 0;
        }

        let total_samples = 1000u64;
        let hits = (performance.hit_rate * total_samples as f64).round() as u64;
        let cpu_ms = if plan.mode == ExpertCacheMode::Disabled {
            0
        } else {
            35
        };
        let confidence = self.config.telemetry_confidence.clamp(0.0, 1.0);
        let telemetry = MoeTelemetry {
            cache_hits: hits,
            cache_misses: total_samples - hits,
            upload_bytes: performance.upload_bytes,
            cpu_expert_ms: cpu_ms,
            elapsed_ms: 1000,
            telemetry_confidence: confidence,
            telemetry_source: newton_core::MetricSource::BackendReported,
            ..Default::default()
        };

        let planned_vram = plan.budget.vram_bytes;
        let actual_vram = if oom {
            approved_vram_bytes
        } else {
            (planned_vram as f64 * 1.03).min(approved_vram_bytes as f64) as u64
        };
        let delta = RuntimeResourceDelta {
            model_id: context.model_id.clone(),
            artifact_id: context.artifact_id.clone(),
            backend: "mock".into(),
            hardware_id: context.hardware_id.clone(),
            workload: context.workload.clone(),
            planned_vram_bytes: planned_vram,
            actual_peak_vram_bytes: Metric::measured(actual_vram, index),
            planned_ram_bytes: plan.budget.ram_bytes,
            actual_peak_ram_bytes: Metric::measured(plan.budget.ram_bytes, index),
            kv_host_bytes: None,
        };

        Ok(MockMoeRun {
            telemetry,
            delta,
            tokens_per_second: performance.tok_per_s,
            p99_latency_ms: if oom {
                2000
            } else {
                (40.0 + plan.budget.vram_bytes as f64 / GIB * 2.0) as u64
            },
            oom,
            observation_index: index,
        })
    }

    fn noise(&self, index: u64) -> f64 {
        let mut value = self
            .config
            .noise_seed
            .wrapping_add(index.wrapping_mul(0x9E37_79B9_7F4A_7C15));
        value ^= value >> 30;
        value = value.wrapping_mul(0xBF58_476D_1CE4_E5B9);
        value ^= value >> 27;
        value = value.wrapping_mul(0x94D0_49BB_1331_11EB);
        value ^= value >> 31;
        (value % 1000) as f64 / 1000.0 - 0.5
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use newton_core::MetricSource;
    use newton_moe::{ExpertCacheBudget, ColdExpertStrategy, ExpertEvictionPolicy, PrefetchPolicy};

    fn plan(vram_bytes: u64) -> ExpertCachePlan {
        ExpertCachePlan {
            mode: ExpertCacheMode::GlobalHot,
            budget: ExpertCacheBudget {
                vram_bytes,
                ..Default::default()
            },
            cold_strategy: ColdExpertStrategy::UploadAndExecute,
            eviction: ExpertEvictionPolicy::FrequencyBased,
            prefetch: PrefetchPolicy::Disabled,
            budget_cap: newton_moe::ExpertCacheBudgetCap::Uncapped,
            enforcement: newton_moe::ExpertCacheEnforcement::Advisory,
            reasons: Vec::new(),
        }
    }

    fn context() -> MockRunContext {
        MockRunContext {
            model_id: ModelId::new("model"),
            artifact_id: ArtifactId::from_sha256("abc"),
            hardware_id: "gpu".into(),
            workload: "chat".into(),
        }
    }

    #[test]
    fn diminishing_returns_matches_the_curve() {
        let profile = MockPerformanceProfile::DiminishingReturns;
        assert_eq!(profile.evaluate(4 * 1024 * 1024 * 1024).tok_per_s, 18.0);
        assert_eq!(profile.evaluate(6 * 1024 * 1024 * 1024).tok_per_s, 21.0);
        assert_eq!(profile.evaluate(8 * 1024 * 1024 * 1024).tok_per_s, 21.3);
    }

    #[test]
    fn mock_uses_backend_reported_sources() {
        let backend = MockMoeBackend::new(MockBackendConfig::default());
        let run = backend
            .execute(
                &plan(4 * 1024 * 1024 * 1024),
                &ExpertCacheBudgetPolicy::default(),
                20 * 1024 * 1024 * 1024,
                &context(),
            )
            .unwrap();
        assert_eq!(
            run.telemetry.telemetry_source,
            MetricSource::BackendReported
        );
        assert_eq!(
            run.delta.actual_peak_vram_bytes.source,
            MetricSource::Measured
        );
        assert!(!run.oom);
    }

    #[test]
    fn plan_outside_policy_is_rejected() {
        let backend = MockMoeBackend::new(MockBackendConfig::default());
        let error = backend
            .execute(
                &plan(12 * 1024 * 1024 * 1024),
                &ExpertCacheBudgetPolicy::default(),
                20 * 1024 * 1024 * 1024,
                &context(),
            )
            .unwrap_err();
        assert!(matches!(error, MockMoeError::PlanOutOfPolicy { .. }));
    }

    #[test]
    fn configured_observation_returns_oom() {
        let backend = MockMoeBackend::new(MockBackendConfig {
            oom_on_observation: Some(2),
            ..Default::default()
        });
        let policy = ExpertCacheBudgetPolicy::default();
        let approved = 20 * 1024 * 1024 * 1024;
        assert!(!backend
            .execute(&plan(4 * 1024 * 1024 * 1024), &policy, approved, &context())
            .unwrap()
            .oom);
        let second = backend
            .execute(&plan(6 * 1024 * 1024 * 1024), &policy, approved, &context())
            .unwrap();
        assert!(second.oom);
        assert_eq!(second.telemetry.hit_rate(), 0.0);
    }
}
