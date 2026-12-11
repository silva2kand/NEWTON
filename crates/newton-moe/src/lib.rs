//! MoE expert-cache policy planning and telemetry.
//!
//! Newton plans and budgets. The backend owns the cache, eviction and tensor
//! movement. This crate never allocates VRAM and does not depend on any
//! inference backend.

pub mod history;
pub mod observation;
pub mod planner;
pub mod types;

pub use history::{ExpertHistory, InMemoryExpertHistory};
pub use observation::{build_observation, ObservationError};
pub use planner::{disabled_plan, plan_expert_cache};
pub use types::{
    BudgetObservation, ColdExpertStrategy, ExpertCacheBudget, ExpertCacheBudgetCap,
    ExpertCacheBudgetPolicy, ExpertCacheEnforcement, ExpertCacheMode, ExpertCachePlan,
    ExpertEvictionPolicy, ExpertRank, MoeMetadata, MoeTelemetry, ObservationPolicy,
    ObservationWindow, PrefetchPolicy,
};
