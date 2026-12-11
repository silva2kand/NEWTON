use newton_autotune::{AutoTuner, AutotuneConfig, AutotuneReason};
use newton_backends::{
    MockBackend, MockBackendConfig, MockPerformanceProfile, MockRunContext,
};
use newton_core::{ArtifactId, ModelId};
use newton_moe::{
    build_observation, ColdExpertStrategy, ExpertCacheBudget, ExpertCacheBudgetPolicy,
    ExpertCacheMode, ExpertCachePlan, ExpertEvictionPolicy, ObservationPolicy, PrefetchPolicy,
};

const APPROVED: u64 = 20 * 1024 * 1024 * 1024;

fn plan(percent: f32) -> ExpertCachePlan {
    ExpertCachePlan {
        mode: ExpertCacheMode::GlobalHot,
        budget: ExpertCacheBudget {
            vram_bytes: (APPROVED as f64 * percent as f64 / 100.0) as u64,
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
        hardware_id: "mock-gpu".into(),
        workload: "chat".into(),
    }
}

#[test]
fn mock_loop_converges_on_diminishing_returns() {
    let backend = MockBackend::with_config(MockBackendConfig {
        profile: MockPerformanceProfile::DiminishingReturns,
        ..Default::default()
    });
    let policy = ExpertCacheBudgetPolicy::default();
    let mut observations = Vec::new();
    for percent in [20.0, 30.0, 40.0] {
        for index in 0..5 {
            let run = backend
                .execute_moe(&plan(percent), &policy, APPROVED, &context())
                .unwrap();
            let window = run.window(APPROVED, index);
            observations.push(
                build_observation(
                    &plan(percent),
                    &run.telemetry,
                    &run.delta,
                    &window,
                    &ObservationPolicy::default(),
                )
                .unwrap(),
            );
        }
    }

    let mut tuner = AutoTuner::new(AutotuneConfig {
        min_samples: 5,
        cooldown_observations: 0,
        prior_percent: 20.0,
        ..Default::default()
    });
    let first = tuner.decide(&observations, APPROVED);
    assert_eq!(first.reason, AutotuneReason::SwitchedUp);
    assert_eq!(first.selected_budget.vram_bytes, 6 * 1024 * 1024 * 1024);
    assert!(first
        .evidence
        .iter()
        .any(|item| item.metric == "tok_per_s" && item.delta_pct > 5.0));
    assert!(first
        .evidence
        .iter()
        .all(|item| item.source != newton_core::MetricSource::Synthetic));

    let second = tuner.decide(&observations, APPROVED);
    assert_eq!(second.reason, AutotuneReason::KeptPrior);
    assert_eq!(second.selected_budget.vram_bytes, 6 * 1024 * 1024 * 1024);
}

#[test]
fn decision_trace_is_reproducible_with_a_fixed_seed() {
    fn trace(seed: u64) -> Vec<newton_autotune::BudgetDecision> {
        let backend = MockBackend::with_config(MockBackendConfig {
            profile: MockPerformanceProfile::DiminishingReturns,
            inject_noise: true,
            noise_seed: seed,
            ..Default::default()
        });
        let policy = ExpertCacheBudgetPolicy::default();
        let mut observations = Vec::new();
        for percent in [20.0, 30.0, 40.0] {
            for index in 0..5 {
                let run = backend
                    .execute_moe(&plan(percent), &policy, APPROVED, &context())
                    .unwrap();
                let window = run.window(APPROVED, index);
                observations.push(
                    build_observation(
                        &plan(percent),
                        &run.telemetry,
                        &run.delta,
                        &window,
                        &ObservationPolicy::default(),
                    )
                    .unwrap(),
                );
            }
        }
        let mut tuner = AutoTuner::new(AutotuneConfig {
            min_samples: 5,
            cooldown_observations: 0,
            prior_percent: 20.0,
            ..Default::default()
        });
        (0..3)
            .map(|_| tuner.decide(&observations, APPROVED))
            .collect()
    }

    assert_eq!(trace(7), trace(7));
}

#[test]
fn mock_loop_oom_selects_a_smaller_budget() {
    let backend = MockBackend::with_config(MockBackendConfig {
        profile: MockPerformanceProfile::DiminishingReturns,
        oom_on_observation: Some(7),
        ..Default::default()
    });
    let policy = ExpertCacheBudgetPolicy::default();
    let mut observations = Vec::new();
    for percent in [20.0, 30.0] {
        for index in 0..4 {
            let run = backend
                .execute_moe(&plan(percent), &policy, APPROVED, &context())
                .unwrap();
            let window = run.window(APPROVED, index);
            observations.push(
                build_observation(
                    &plan(percent),
                    &run.telemetry,
                    &run.delta,
                    &window,
                    &ObservationPolicy::default(),
                )
                .unwrap(),
            );
        }
    }
    let mut tuner = AutoTuner::new(AutotuneConfig {
        min_samples: 2,
        cooldown_observations: 0,
        prior_percent: 30.0,
        ..Default::default()
    });
    let decision = tuner.decide(&observations, APPROVED);
    assert_eq!(decision.reason, AutotuneReason::OomRecovery);
    assert_eq!(decision.selected_budget.vram_bytes, 4 * 1024 * 1024 * 1024);
}
