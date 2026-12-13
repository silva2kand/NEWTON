//! Inference backend adapters and registry.
//!
//! Phase 1 ships:
//! - [`mock::MockBackend`] for tests and API demos.
//! - [`sidecar::SidecarBackend`] for process-isolated engines that speak the
//!   NDJSON protocol in `protocol/PROTOCOL.md`.

pub mod llama_cpp;
pub mod mock;
pub mod mock_moe;
pub mod registry;
pub mod sidecar;
pub mod strata_poly;

pub use llama_cpp::{
    check_port_owner, scan_startup_orphans, LlamaCppBackend, LlamaCppConfig, LlamaGpu, PortOwner,
};
pub use mock::MockBackend;
pub use mock_moe::{
    MockBackendConfig, MockMoeBackend, MockMoeError, MockMoeRun, MockPerformance,
    MockPerformanceProfile, MockRunContext,
};
pub use registry::{BackendRegistry, BackendSummary};
pub use sidecar::{SidecarBackend, SidecarCommand};
