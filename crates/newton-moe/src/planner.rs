use newton_core::{ModelArtifact, RegisteredModel};

use crate::history::ExpertHistory;
use crate::types::{
    ColdExpertStrategy, ExpertCacheBudget, ExpertCacheBudgetCap, ExpertCacheBudgetPolicy,
    ExpertCacheEnforcement, ExpertCacheMode, ExpertCachePlan, ExpertEvictionPolicy, MoeMetadata,
    PrefetchPolicy,
};

pub fn plan_expert_cache(
    model: &RegisteredModel,
    artifact: &ModelArtifact,
    moe: &MoeMetadata,
    approved_vram_bytes: u64,
    history: &dyn ExpertHistory,
    budget_policy: &ExpertCacheBudgetPolicy,
    now_unix: u64,
) -> ExpertCachePlan {
    if let Err(reason) = budget_policy.validate() {
        return disabled(reason);
    }
    if moe.layer_count == 0 || moe.expert_count_per_layer < 2 {
        return disabled("the model does not expose useful MoE routing");
    }
    if moe.top_k == 0 {
        return disabled("the number of active experts is unknown or zero");
    }
    if moe.top_k >= moe.expert_count_per_layer {
        return disabled("every expert is active; an expert cache cannot help");
    }
    let Some(expert_bytes) = moe.expert_bytes.filter(|bytes| *bytes > 0) else {
        return disabled_with_cap(
            "expert size is unknown; the backend must manage the cache",
            ExpertCacheBudgetCap::UnknownExpertSize,
        );
    };

    let artifact_hash = &artifact.sha256;
    let total_hits = history.total_hits(artifact_hash);
    if total_hits == 0 {
        return disabled_with_cap(
            "no expert history for this artifact; leave the cache policy to the backend",
            ExpertCacheBudgetCap::NoHistory,
        );
    }
    let has_recent = (0..moe.layer_count)
        .any(|layer| !history.top_experts(artifact_hash, layer, 1, now_unix).is_empty());
    if !has_recent {
        return disabled_with_cap(
            "expert history has decayed; the hot set is stale",
            ExpertCacheBudgetCap::NoHistory,
        );
    }

    if approved_vram_bytes == 0 {
        let mut plan = disabled_with_cap(
            "the scheduler approved no VRAM; cold experts must run on CPU",
            ExpertCacheBudgetCap::SchedulerHeadroom,
        );
        plan.cold_strategy = ColdExpertStrategy::ExecuteOnCpu;
        plan.eviction = ExpertEvictionPolicy::BackendManaged;
        return plan;
    }

    let effective_percent = budget_policy.clamp_percent(budget_policy.default_percent);
    let total_expert_bytes = expert_bytes
        .saturating_mul(u64::from(moe.layer_count))
        .saturating_mul(u64::from(moe.expert_count_per_layer));
    let policy_budget = budget_policy.budget_for(approved_vram_bytes, effective_percent);
    let cache_budget = policy_budget.min(total_expert_bytes);
    let budget_cap = if policy_budget <= total_expert_bytes {
        ExpertCacheBudgetCap::PolicyPercent
    } else {
        ExpertCacheBudgetCap::TotalExpertBytes
    };
    let cap_reason = if budget_cap == ExpertCacheBudgetCap::PolicyPercent {
        "the policy percentage"
    } else {
        "the total expert bytes"
    };
    if cache_budget < expert_bytes {
        return disabled_with_cap(
            "the approved cache budget cannot hold one expert",
            ExpertCacheBudgetCap::SchedulerHeadroom,
        );
    }

    let per_layer_capacity = (cache_budget
        / expert_bytes.saturating_mul(u64::from(moe.layer_count)))
    .min(u64::from(
        moe.expert_count_per_layer.saturating_sub(moe.top_k),
    )) as u32;
    if per_layer_capacity == 0 {
        return disabled_with_cap(
            "the approved cache budget cannot hold one expert per layer",
            ExpertCacheBudgetCap::SchedulerHeadroom,
        );
    }

    let can_split = per_layer_capacity >= 2
        && moe.expert_count_per_layer > per_layer_capacity.saturating_add(moe.top_k);
    let (global_hot_per_layer, local_hot_per_layer) = if can_split {
        let global = (per_layer_capacity / 2).max(1);
        (global, per_layer_capacity - global)
    } else {
        (per_layer_capacity, 0)
    };
    let requested_bytes = u64::from(global_hot_per_layer + local_hot_per_layer)
        .saturating_mul(expert_bytes)
        .saturating_mul(u64::from(moe.layer_count));

    let mut reasons = vec![
        format!("{total_hits} routed expert uses recorded for this artifact"),
        format!(
            "expert cache uses {:.1}% of scheduler-approved VRAM (approved {:.2} MiB, requested {:.2} MiB)",
            effective_percent,
            approved_vram_bytes as f64 / (1024.0 * 1024.0),
            requested_bytes as f64 / (1024.0 * 1024.0)
        ),
        format!(
            "model {} uses artifact {}",
            model.id, artifact.id
        ),
        format!("the cache budget is capped by {cap_reason}"),
        "the backend chooses and evicts the actual experts".to_string(),
    ];
    if can_split {
        reasons.push(
            "a local hot tier is requested because the budget can hold more than the global set"
                .to_string(),
        );
    } else {
        reasons.push("the budget only supports a global hot set".to_string());
    }
    reasons.push(
        "prefetch is disabled until a backend declares a prediction hook; prediction must never change model outputs"
            .to_string(),
    );

    ExpertCachePlan {
        mode: if can_split {
            ExpertCacheMode::GlobalAndLocal
        } else {
            ExpertCacheMode::GlobalHot
        },
        budget: ExpertCacheBudget {
            vram_bytes: requested_bytes,
            ram_bytes: 0,
            global_hot_per_layer,
            local_hot_per_layer,
        },
        cold_strategy: ColdExpertStrategy::UploadAndExecute,
        eviction: if can_split {
            ExpertEvictionPolicy::LocalityAware
        } else {
            ExpertEvictionPolicy::FrequencyBased
        },
        prefetch: PrefetchPolicy::Disabled,
        budget_cap,
        // The API upgrades this only after the scheduler admits the bytes.
        enforcement: ExpertCacheEnforcement::Advisory,
        reasons,
    }
}

/// A disabled plan for callers that have no usable MoE metadata.
pub fn disabled_plan(reason: &str) -> ExpertCachePlan {
    disabled(reason)
}

fn disabled(reason: &str) -> ExpertCachePlan {
    disabled_with_cap(reason, ExpertCacheBudgetCap::Disabled)
}

fn disabled_with_cap(reason: &str, budget_cap: ExpertCacheBudgetCap) -> ExpertCachePlan {
    ExpertCachePlan {
        mode: ExpertCacheMode::Disabled,
        budget: ExpertCacheBudget::default(),
        cold_strategy: ColdExpertStrategy::BackendManaged,
        eviction: ExpertEvictionPolicy::BackendManaged,
        prefetch: PrefetchPolicy::Disabled,
        budget_cap,
        enforcement: ExpertCacheEnforcement::None,
        reasons: vec![reason.to_string()],
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::history::InMemoryExpertHistory;
    use newton_core::{
        ArtifactId, ModelArtifact, ModelFormat, ModelId, ModelProvenance, RegisteredModel,
    };

    fn model() -> RegisteredModel {
        RegisteredModel {
            id: ModelId::new("model_qwen_moe"),
            display_name: "Qwen MoE".into(),
            architecture: "qwen-moe".into(),
            parameter_count: Some(30_000_000_000),
            license: None,
            backend_compatibility: vec!["llama.cpp".into()],
        }
    }

    fn artifact() -> ModelArtifact {
        ModelArtifact {
            id: ArtifactId::from_sha256("abc123"),
            sha256: "abc123".into(),
            path: "C:/models/qwen.gguf".into(),
            size_bytes: 4 * 1024 * 1024 * 1024,
            format: ModelFormat::Gguf,
            verified_at: Some(1),
            provenance: ModelProvenance {
                source: "local-import".into(),
                download_url: None,
                imported_at: 1,
                original_filename: "qwen.gguf".into(),
            },
        }
    }

    fn moe() -> MoeMetadata {
        MoeMetadata {
            layer_count: 4,
            expert_count_per_layer: 64,
            expert_bytes: Some(1024 * 1024),
            top_k: 2,
            activation_sparsity: 0.9,
            latent_width: None,
            shared_expert: None,
        }
    }

    const APPROVED_VRAM: u64 = 7 * 1024 * 1024 * 1024;

    #[test]
    fn no_history_keeps_backend_default() {
        let history = InMemoryExpertHistory::default();
        let plan = plan_expert_cache(
            &model(),
            &artifact(),
            &moe(),
            APPROVED_VRAM,
            &history,
            &ExpertCacheBudgetPolicy::default(),
            1,
        );
        assert_eq!(plan.mode, ExpertCacheMode::Disabled);
        assert_eq!(plan.budget_cap, ExpertCacheBudgetCap::NoHistory);
        assert_eq!(plan.eviction, ExpertEvictionPolicy::BackendManaged);
    }

    #[test]
    fn history_produces_a_budgeted_plan() {
        let history = InMemoryExpertHistory::new(3600);
        for layer in 0..4 {
            history.record_route("abc123", layer, &[1, 7, 12], 100);
            history.record_route("abc123", layer, &[1, 7], 200);
        }
        let plan = plan_expert_cache(
            &model(),
            &artifact(),
            &moe(),
            APPROVED_VRAM,
            &history,
            &ExpertCacheBudgetPolicy::default(),
            300,
        );
        assert!(matches!(
            plan.mode,
            ExpertCacheMode::GlobalHot | ExpertCacheMode::GlobalAndLocal
        ));
        assert!(plan.budget.vram_bytes > 0);
        assert!(plan.budget.global_hot_per_layer > 0);
        assert!(plan.budget.vram_bytes <= APPROVED_VRAM * 15 / 100);
        assert_eq!(plan.budget_cap, ExpertCacheBudgetCap::TotalExpertBytes);
        assert_eq!(plan.prefetch, PrefetchPolicy::Disabled);
        assert!(plan
            .reasons
            .iter()
            .any(|reason| reason.contains("sha256:abc123")));
    }

    #[test]
    fn no_approved_vram_forces_cpu_cold_path() {
        let history = InMemoryExpertHistory::new(3600);
        history.record_route("abc123", 0, &[1], 10);
        let plan = plan_expert_cache(
            &model(),
            &artifact(),
            &moe(),
            0,
            &history,
            &ExpertCacheBudgetPolicy::default(),
            20,
        );
        assert_eq!(plan.mode, ExpertCacheMode::Disabled);
        assert_eq!(plan.budget_cap, ExpertCacheBudgetCap::SchedulerHeadroom);
        assert_eq!(plan.cold_strategy, ColdExpertStrategy::ExecuteOnCpu);
    }

    #[test]
    fn all_experts_active_disables_cache() {
        let history = InMemoryExpertHistory::new(3600);
        history.record_route("abc123", 0, &[1], 10);
        let moe = MoeMetadata {
            top_k: 64,
            ..moe()
        };
        let plan = plan_expert_cache(
            &model(),
            &artifact(),
            &moe,
            APPROVED_VRAM,
            &history,
            &ExpertCacheBudgetPolicy::default(),
            20,
        );
        assert_eq!(plan.mode, ExpertCacheMode::Disabled);
    }

    #[test]
    fn invalid_budget_policy_disables_cache() {
        let history = InMemoryExpertHistory::new(3600);
        history.record_route("abc123", 0, &[1], 10);
        let policy = ExpertCacheBudgetPolicy {
            min_percent: 50.0,
            max_percent: 40.0,
            ..Default::default()
        };
        let plan = plan_expert_cache(
            &model(),
            &artifact(),
            &moe(),
            APPROVED_VRAM,
            &history,
            &policy,
            20,
        );
        assert_eq!(plan.mode, ExpertCacheMode::Disabled);
    }

    #[test]
    fn the_percent_is_a_parameter_not_a_constant() {
        let history = InMemoryExpertHistory::new(3600);
        for layer in 0..4 {
            history.record_route("abc123", layer, &[1, 7], 10);
        }
        let policy = ExpertCacheBudgetPolicy {
            default_percent: 10.0,
            ..Default::default()
        };
        let plan = plan_expert_cache(
            &model(),
            &artifact(),
            &moe(),
            APPROVED_VRAM,
            &history,
            &policy,
            20,
        );
        assert!(plan.mode != ExpertCacheMode::Disabled);
        assert!(plan.budget.vram_bytes <= APPROVED_VRAM * 10 / 100);
        assert!(plan
            .reasons
            .iter()
            .any(|reason| reason.contains("capped by")));
    }

    #[test]
    fn a_small_headroom_is_capped_by_the_policy_percent() {
        let history = InMemoryExpertHistory::new(3600);
        for layer in 0..4 {
            history.record_route("abc123", layer, &[1, 7], 10);
        }
        let plan = plan_expert_cache(
            &model(),
            &artifact(),
            &moe(),
            1024 * 1024 * 1024,
            &history,
            &ExpertCacheBudgetPolicy::default(),
            20,
        );
        assert_eq!(plan.mode, ExpertCacheMode::GlobalAndLocal);
        assert_eq!(plan.budget_cap, ExpertCacheBudgetCap::PolicyPercent);
        assert!(plan.budget.vram_bytes <= 1024 * 1024 * 1024 * 15 / 100);
    }

    #[test]
    fn unknown_active_expert_count_disables_cache() {
        let history = InMemoryExpertHistory::new(3600);
        history.record_route("abc123", 0, &[1], 10);
        let moe = MoeMetadata {
            top_k: 0,
            ..moe()
        };
        let plan = plan_expert_cache(
            &model(),
            &artifact(),
            &moe,
            APPROVED_VRAM,
            &history,
            &ExpertCacheBudgetPolicy::default(),
            20,
        );
        assert_eq!(plan.mode, ExpertCacheMode::Disabled);
        assert!(plan
            .reasons
            .iter()
            .any(|reason| reason.contains("unknown")));
    }

    #[test]
    fn unknown_expert_size_is_not_zero_budget() {
        let history = InMemoryExpertHistory::new(3600);
        history.record_route("abc123", 0, &[1], 10);
        let moe = MoeMetadata {
            expert_bytes: None,
            ..moe()
        };
        let plan = plan_expert_cache(
            &model(),
            &artifact(),
            &moe,
            APPROVED_VRAM,
            &history,
            &ExpertCacheBudgetPolicy::default(),
            20,
        );
        assert_eq!(plan.mode, ExpertCacheMode::Disabled);
        assert_eq!(plan.budget_cap, ExpertCacheBudgetCap::UnknownExpertSize);
        assert_eq!(plan.budget.vram_bytes, 0);
    }

    #[test]
    fn a_request_above_the_maximum_is_clamped() {
        let history = InMemoryExpertHistory::new(3600);
        history.record_route("abc123", 0, &[1], 10);
        let policy = ExpertCacheBudgetPolicy {
            default_percent: 60.0,
            ..Default::default()
        };
        let plan = plan_expert_cache(
            &model(),
            &artifact(),
            &moe(),
            APPROVED_VRAM,
            &history,
            &policy,
            20,
        );
        assert!(plan.mode != ExpertCacheMode::Disabled);
        assert!(plan.budget.vram_bytes <= APPROVED_VRAM * 40 / 100);
    }
}
