use newton_core::{Metric, MetricSource};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MoeMetadata {
    pub layer_count: u32,
    pub expert_count_per_layer: u32,
    /// Conservative bytes for one expert in one layer (the largest layer).
    /// `None` means the tensor type or layout is unknown. Unknown size must
    /// never become zero.
    pub expert_bytes: Option<u64>,
    /// Active experts per token. Zero means the metadata is missing; the
    /// planner must not guess it.
    pub top_k: u32,
    /// Measured or documented activation sparsity. Informational in v1.
    #[serde(default)]
    pub activation_sparsity: f32,
    /// Latent-attention width for latent MoE architectures (Qwen4: 1792).
    /// The per-expert bytes this planner budgets are measured from the
    /// artifact's tensors, so they already reflect the compressed input
    /// width; the field records the architecture fact for the row and for
    /// any future estimate that must not assume full-width expert inputs.
    #[serde(default)]
    pub latent_width: Option<u32>,
    /// Shared-expert size (Qwen4: 512). Shared-expert weights ride in the
    /// artifact's file size like every other weight; they are never
    /// cache candidates, because every token runs them.
    #[serde(default)]
    pub shared_expert: Option<u32>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExpertCacheMode {
    #[default]
    Disabled,
    GlobalHot,
    GlobalAndLocal,
    PredictivePrefetch,
}

impl ExpertCacheMode {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Disabled => "disabled",
            Self::GlobalHot => "global_hot",
            Self::GlobalAndLocal => "global_and_local",
            Self::PredictivePrefetch => "predictive_prefetch",
        }
    }
}

/// The limit that stopped the planner from growing the budget. This is
/// telemetry, not a promise that the backend applied the budget.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExpertCacheBudgetCap {
    #[default]
    Uncapped,
    /// The policy percentage is smaller than the total expert bytes.
    PolicyPercent,
    /// Every expert fits; the budget stops at the full expert set.
    TotalExpertBytes,
    /// The scheduler headroom is too small for the requested cache.
    SchedulerHeadroom,
    /// No routed-expert history exists for this artifact.
    NoHistory,
    /// The model or policy has no usable expert-cache plan.
    Disabled,
    /// The backend did not declare expert-cache control.
    BackendUnsupported,
    /// An expert tensor has an unknown type or an incomplete layer layout.
    UnknownExpertSize,
}

impl ExpertCacheBudgetCap {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Uncapped => "uncapped",
            Self::PolicyPercent => "policy_percent",
            Self::TotalExpertBytes => "total_expert_bytes",
            Self::SchedulerHeadroom => "scheduler_headroom",
            Self::NoHistory => "no_history",
            Self::Disabled => "disabled",
            Self::BackendUnsupported => "backend_unsupported",
            Self::UnknownExpertSize => "unknown_expert_size",
        }
    }
}

/// How the plan relates to the memory ledger.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExpertCacheEnforcement {
    #[default]
    None,
    /// The backend declared expert-cache control but not enforceable
    /// accounting. The plan is a cap the backend must not exceed; the ledger
    /// reserves zero bytes.
    Advisory,
    /// The scheduler admitted the budget as part of the load reservation. The
    /// bytes cannot be used by another request.
    LedgerReserved,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExpertCacheBudget {
    pub vram_bytes: u64,
    pub ram_bytes: u64,
    /// Experts per layer. The backend decides which expert indices.
    pub global_hot_per_layer: u32,
    pub local_hot_per_layer: u32,
}

/// The percentage applies to scheduler-approved free VRAM, never to total
/// installed VRAM. Autotune may move the default inside the bounds; the
/// scheduler can still reduce the approved bytes.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ExpertCacheBudgetPolicy {
    pub default_percent: f32,
    pub min_percent: f32,
    pub max_percent: f32,
    pub autotune_adjustable: bool,
}

impl Default for ExpertCacheBudgetPolicy {
    fn default() -> Self {
        Self {
            default_percent: 15.0,
            min_percent: 5.0,
            max_percent: 40.0,
            autotune_adjustable: true,
        }
    }
}

impl ExpertCacheBudgetPolicy {
    pub fn validate(&self) -> Result<(), &'static str> {
        let values = [
            self.default_percent,
            self.min_percent,
            self.max_percent,
        ];
        if values.iter().any(|value| !value.is_finite()) {
            return Err("expert cache percentages must be finite");
        }
        if self.min_percent < 0.0 || self.max_percent > 100.0 {
            return Err("expert cache percentages must stay between 0 and 100");
        }
        if self.min_percent > self.max_percent {
            return Err("expert cache percentages must satisfy min <= max");
        }
        Ok(())
    }

    pub fn clamp_percent(&self, percent: f32) -> f32 {
        percent.clamp(self.min_percent, self.max_percent)
    }

    pub fn budget_for(&self, approved_vram_bytes: u64, percent: f32) -> u64 {
        let percent = self.clamp_percent(percent);
        ((approved_vram_bytes as f64) * (percent as f64) / 100.0).floor() as u64
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ColdExpertStrategy {
    UploadAndExecute,
    ExecuteOnCpu,
    #[default]
    BackendManaged,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExpertEvictionPolicy {
    Lru,
    FrequencyBased,
    LocalityAware,
    PredictedNextUse,
    #[default]
    BackendManaged,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PrefetchPolicy {
    #[default]
    Disabled,
    BackendManaged,
    ExposedPredictionHooks,
}

/// A request, not a guarantee. A backend validates it and may return a
/// capability error. Newton never assumes the cache was applied.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExpertCachePlan {
    pub mode: ExpertCacheMode,
    pub budget: ExpertCacheBudget,
    pub cold_strategy: ColdExpertStrategy,
    pub eviction: ExpertEvictionPolicy,
    pub prefetch: PrefetchPolicy,
    /// Why the budget stopped growing. See [`ExpertCacheBudgetCap`].
    #[serde(default)]
    pub budget_cap: ExpertCacheBudgetCap,
    /// Ledger relationship. See [`ExpertCacheEnforcement`].
    #[serde(default)]
    pub enforcement: ExpertCacheEnforcement,
    pub reasons: Vec<String>,
}

/// Typed counters returned by a backend after a run. These are
/// backend-reported observations, not independent measurements.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct MoeTelemetry {
    pub cache_hits: u64,
    pub cache_misses: u64,
    pub upload_bytes: u64,
    pub prefetch_requests: u64,
    pub prefetch_hits: u64,
    pub cpu_expert_executions: u64,
    pub gpu_expert_executions: u64,
    pub evictions: u64,
    pub cpu_expert_ms: u64,
    pub elapsed_ms: u64,
    /// 0.0 to 1.0. A value below the tuner threshold is recorded but cannot
    /// train a budget decision.
    pub telemetry_confidence: f32,
    /// Backend-reported telemetry is the normal value. The default is
    /// `Estimated`, which cannot train policy.
    #[serde(default)]
    pub telemetry_source: MetricSource,
}

impl MoeTelemetry {
    pub fn hit_rate(&self) -> f64 {
        let total = self.cache_hits.saturating_add(self.cache_misses);
        if total == 0 {
            0.0
        } else {
            self.cache_hits as f64 / total as f64
        }
    }

    pub fn total_uploads(&self) -> u64 {
        self.upload_bytes
    }

    pub fn cpu_pct(&self) -> f64 {
        if self.elapsed_ms == 0 {
            0.0
        } else {
            self.cpu_expert_ms as f64 / self.elapsed_ms as f64 * 100.0
        }
    }

    pub fn confidence(&self) -> f32 {
        self.telemetry_confidence.clamp(0.0, 1.0)
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExpertRank {
    pub layer: u32,
    pub expert: u32,
    pub score: f64,
}

/// One cache-budget trial. Every field states how it was obtained, so
/// synthetic trials cannot silently become production training data.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BudgetObservation {
    pub budget_percent: f32,
    pub vram_budget: Metric<u64>,
    pub ram_budget: Metric<u64>,
    pub tokens_per_second: Metric<f64>,
    pub hit_rate: Metric<f64>,
    pub upload_bytes: Metric<u64>,
    pub cpu_expert_pct: Metric<f64>,
    pub latency_ms: Metric<u64>,
    pub vram_peak_bytes: Metric<u64>,
    pub ram_peak_bytes: Metric<u64>,
    pub oom_events: Metric<u64>,
    pub telemetry_confidence: f32,
}

impl BudgetObservation {
    pub fn may_train_policy(&self) -> bool {
        self.tokens_per_second.source.may_train_policy()
            && self.hit_rate.source.may_train_policy()
            && self.upload_bytes.source.may_train_policy()
            && self.cpu_expert_pct.source.may_train_policy()
            && self.latency_ms.source.may_train_policy()
            && self.vram_peak_bytes.source.may_train_policy()
            && self.ram_peak_bytes.source.may_train_policy()
            && self.oom_events.source.may_train_policy()
    }
}

/// Raw window values supplied by the caller. The builder is the only path from
/// backend output to a `BudgetObservation`.
#[derive(Debug, Clone, PartialEq)]
pub struct ObservationWindow {
    pub tokens_per_second: f64,
    pub p99_latency_ms: u64,
    pub oom_count: u64,
    pub timestamp: u64,
    pub approved_vram_bytes: u64,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ObservationPolicy {
    pub allow_synthetic: bool,
}

impl Default for ObservationPolicy {
    fn default() -> Self {
        Self {
            allow_synthetic: false,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hit_rate_is_zero_without_samples() {
        assert_eq!(MoeTelemetry::default().hit_rate(), 0.0);
    }

    #[test]
    fn hit_rate_uses_hits_and_misses() {
        let telemetry = MoeTelemetry {
            cache_hits: 3,
            cache_misses: 1,
            ..Default::default()
        };
        assert_eq!(telemetry.hit_rate(), 0.75);
    }

    #[test]
    fn budget_policy_rejects_invalid_percentages() {
        let policy = ExpertCacheBudgetPolicy {
            default_percent: 15.0,
            min_percent: 50.0,
            max_percent: 40.0,
            autotune_adjustable: true,
        };
        assert!(policy.validate().is_err());
    }

    #[test]
    fn budget_applies_to_approved_bytes_only() {
        let policy = ExpertCacheBudgetPolicy::default();
        assert_eq!(policy.budget_for(7 * 1024 * 1024 * 1024, 15.0), 1_127_428_915);
        assert_eq!(policy.budget_for(7 * 1024 * 1024 * 1024, 99.0), 3_006_477_107);
    }

    #[test]
    fn telemetry_confidence_and_cpu_pct_are_bounded() {
        let telemetry = MoeTelemetry {
            cpu_expert_ms: 25,
            elapsed_ms: 100,
            telemetry_confidence: 1.7,
            telemetry_source: MetricSource::BackendReported,
            ..Default::default()
        };
        assert_eq!(telemetry.cpu_pct(), 25.0);
        assert_eq!(telemetry.confidence(), 1.0);
    }
}
