//! Admission-controlled resource scheduling and memory placement.
//!
//! The scheduler proposes a [`newton_core::PlacementPlan`], reserves its claim,
//! and releases it when the model unloads. Backends still validate and apply
//! the plan; a reservation is not a hardware guarantee.

pub mod admission;
pub mod memory;

pub use admission::{
    claim_for, target_overhead, AdmissionScheduler, ClaimDecision, ClaimRejection,
};
pub use memory::{ram_budget, vram_budget, MemoryLedger};
