use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;
use std::time::{SystemTime, UNIX_EPOCH};

use newton_core::{
    draft_compatible, tokenizer_identity_drift, ClaimInput, CombinedClaim, DraftClaim,
    DraftIncompatibilityReason, ExpertRoutingPolicy, HardwareSnapshot, KvCacheType, PlacementPlan,
    Reservation, ReservationSummary, ResourceClaim, ResourceScheduler, ScheduleError,
    ScheduleRequest, SpeculativeIntent, TokenizerWarning, VramFit,
};

use crate::memory::{vram_headroom, MemoryLedger};

const MIB: u64 = 1024 * 1024;
const SAFETY_BYTES: u64 = 512 * MIB;
const MIN_CONTEXT: u32 = 512;

/// Why a combined claim was rejected. The caller records this reason and
/// takes no reservation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ClaimRejection {
    /// The backend does not declare speculative decoding.
    SpeculativeUnsupported,
    /// The verified draft hash does not match the requested plan.
    DraftArtifactMismatch,
    /// The target and draft tokenizers cannot share tokens.
    TokenizerIncompatible(DraftIncompatibilityReason),
    /// One identity is missing or partial.
    TokenizerIdentityMissing,
    /// The target fits but the draft does not.
    DraftOutOfMemory,
    /// The draft GGUF does not declare the KV metadata needed for a cost.
    DraftKvMetadataMissing,
    /// The load endpoint is blocked until admission-before-unload lands.
    SpeculativeNotReady,
    /// The target does not fit.
    OutOfMemory,
}

impl ClaimRejection {
    pub fn reason(&self) -> &'static str {
        match self {
            Self::SpeculativeUnsupported => "speculative_unsupported",
            Self::DraftArtifactMismatch => "draft_artifact_mismatch",
            Self::TokenizerIncompatible(_) => "tokenizer_incompatible",
            Self::TokenizerIdentityMissing => "tokenizer_identity_missing",
            Self::DraftOutOfMemory => "draft_out_of_memory",
            Self::DraftKvMetadataMissing => "draft_kv_metadata_missing",
            Self::SpeculativeNotReady => "speculative_not_ready",
            Self::OutOfMemory => "out_of_memory",
        }
    }

    /// The inner tokenizer reason, when there is one. It is never flattened
    /// into a generic string.
    pub fn detail(&self) -> Option<String> {
        match self {
            Self::TokenizerIncompatible(reason) => Some(reason.as_str().to_string()),
            _ => None,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ClaimDecision {
    pub claim: CombinedClaim,
    /// Typed codes for the load outcome. `tokenizer_identity_drift` is audit
    /// data, not a silent repair.
    pub warnings: Vec<TokenizerWarning>,
}

/// Build the full combined claim before any reservation is taken. The caller
/// must resolve and verify both artifacts first.
///
/// When speculative decoding is absent or disabled, `draft` is `None` and the
/// result is identical to the target-only claim.
pub fn claim_for(
    input: &ClaimInput,
    available: &ResourceClaim,
) -> Result<ClaimDecision, ClaimRejection> {
    let target = target_claim(
        input.target.weights_bytes,
        input.target.kv_cache_bytes,
        input.target.total_layers,
        input.target.gpu_layers,
        input.target.overhead_bytes,
    );
    let target = ResourceClaim {
        vram_bytes: target
            .vram_bytes
            .saturating_add(input.target.expert_cache_bytes),
        expert_cache_bytes: input.target.expert_cache_bytes,
        ..target
    };
    let mut warnings = Vec::new();
    if tokenizer_identity_drift(
        &input.target.model_tokenizer,
        &input.target.artifact_tokenizer,
    ) {
        warnings.push(TokenizerWarning::IdentityDrift);
    }
    let draft = match &input.speculative {
        Some(speculative) if speculative.plan.intent == SpeculativeIntent::Enabled => {
            if !speculative.backend_supports_speculative {
                return Err(ClaimRejection::SpeculativeUnsupported);
            }
            let requested = speculative.plan.draft_artifact_sha256.as_deref();
            let verified = speculative.draft_artifact_sha256.as_deref();
            if requested.is_none() || verified.is_none() || requested != verified {
                return Err(ClaimRejection::DraftArtifactMismatch);
            }
            match draft_compatible(
                &input.target.artifact_tokenizer,
                &speculative.draft_artifact_tokenizer,
            ) {
                Ok(()) => {}
                Err(DraftIncompatibilityReason::TokenizerIdentityMissing) => {
                    return Err(ClaimRejection::TokenizerIdentityMissing);
                }
                Err(reason) => return Err(ClaimRejection::TokenizerIncompatible(reason)),
            }
            let kv_cache_bytes = u64::from(speculative.plan.draft_ctx)
                .saturating_mul(speculative.draft_kv_per_token_bytes);
            let vram_bytes = speculative
                .draft_weights_bytes
                .saturating_add(kv_cache_bytes);
            Some(DraftClaim {
                vram_bytes,
                ram_bytes: speculative.draft_ram_bytes,
                kv_cache_bytes,
            })
        }
        _ => None,
    };
    let claim = CombinedClaim {
        target,
        draft,
        streaming: input.streaming,
    };
    if claim.vram_bytes() > available.vram_bytes || claim.ram_bytes() > available.ram_bytes {
        let target_fits = target.vram_bytes <= available.vram_bytes
            && target.ram_bytes <= available.ram_bytes;
        if draft.is_some() && target_fits {
            return Err(ClaimRejection::DraftOutOfMemory);
        }
        return Err(ClaimRejection::OutOfMemory);
    }
    Ok(ClaimDecision { claim, warnings })
}

pub struct AdmissionScheduler {
    ledger: Mutex<MemoryLedger>,
    next_id: AtomicU64,
    /// The VRAM ceiling a shared machine runs under, when one is set. A
    /// replacement plans against the reading it will have once the old model
    /// is stopped; with a ceiling that reading must not grow past the ceiling,
    /// or the credit becomes room the operator did not give Newton.
    vram_cap_bytes: Option<u64>,
    /// A load that named a required context must be held whole on the card
    /// (the 600 s split-prefill pathology, row 421). A machine that runs
    /// every local model inside a VRAM ceiling cannot honour that for models
    /// whose weights exceed the ceiling, so the split placement is opt-in:
    /// set by newtond from `NEWTON_ALLOW_SPLIT_PLACEMENT`.
    split_fallback: bool,
}

impl Default for AdmissionScheduler {
    fn default() -> Self {
        Self::new()
    }
}

impl AdmissionScheduler {
    pub fn new() -> Self {
        Self {
            ledger: Mutex::new(MemoryLedger::new()),
            next_id: AtomicU64::new(1),
            split_fallback: false,
            vram_cap_bytes: None,
        }
    }

    /// Set the ceiling the readings were capped with, so a replacement
    /// projection cannot add the replaced claim on top of it.
    pub fn with_vram_cap(mut self, cap: Option<u64>) -> Self {
        self.vram_cap_bytes = cap;
        self
    }

    /// Accept a split placement when no full one fits the required context.
    pub fn with_split_fallback(mut self, allow: bool) -> Self {
        self.split_fallback = allow;
        self
    }

    fn build_plan(
        &self,
        request: &ScheduleRequest,
        hardware: &HardwareSnapshot,
        context: u32,
        gpu_layers: u32,
        kv_cache_bytes: u64,
        claim: ResourceClaim,
        warnings: Vec<String>,
    ) -> PlacementPlan {
        let total_layers = request.requirements.total_layers.max(1);
        PlacementPlan {
            backend: request.backend.name.clone(),
            model_id: request.model_id,
            variant_id: request.variant_id.clone(),
            profile_id: request.profile_id.clone(),
            gpu_layers,
            total_layers,
            context_tokens: context,
            threads: hardware.cpu_physical_cores.max(1).min(32) as u32,
            mmap: request.backend.capabilities.mmap,
            managed_memory: false,
            speculative_decoding: false,
            kv_cache_bytes,
            kv_host_bytes: 0,
            kv_on_ssd_bytes: 0,
            claim,
            draft_claim: None,
            streaming_claim: None,
            expert_routing: request.expert_routing,
            kv_offload: request.kv_offload,
            kv_cache_type: KvCacheType::F16,
            warnings,
        }
    }

    /// The smallest context this request can accept. A chat-driven load
    /// names the prompt's own size: a plan below it cannot hold the prompt,
    /// so the fit never plans below it and the rejection says so.
    fn context_floor(&self, request: &ScheduleRequest) -> u32 {
        request
            .required_context_tokens
            .map(|context| context.max(MIN_CONTEXT))
            .unwrap_or(MIN_CONTEXT)
    }

    /// Classify a claim that does not fit even at the context floor. When
    /// not even the smallest usable context fits, the model cannot be held
    /// at all and the rejection is `insufficient_vram`. When a smaller
    /// context would fit but the caller's required context would not, it is
    /// `context_exceeds_memory` with the largest context the same placement
    /// could hold, so the client can cut the prompt to it.
    fn fit_rejection(
        &self,
        request: &ScheduleRequest,
        kv_per_token: u64,
        available: &ResourceClaim,
        hardware: &HardwareSnapshot,
        context: u32,
        claim_vram_bytes: u64,
    ) -> ScheduleError {
        let requirements = &request.requirements;
        let kv_bytes = kv_per_token.saturating_mul(u64::from(context));
        let fixed = claim_vram_bytes.saturating_sub(kv_bytes);
        let largest = available
            .vram_bytes
            .saturating_sub(fixed)
            .checked_div(kv_per_token.max(1))
            .unwrap_or(0);
        let detail = VramFit {
            required_bytes: claim_vram_bytes,
            available_bytes: available.vram_bytes,
            free_vram_bytes: hardware.vram_free,
            weights_bytes: requirements.weights_bytes,
            kv_bytes,
            headroom_bytes: vram_headroom(hardware),
            context_tokens: context,
            largest_fitting_tokens: largest.min(u64::from(u32::MAX)) as u32,
        };
        if largest < u64::from(MIN_CONTEXT) {
            ScheduleError::VramFitExceeded(detail)
        } else {
            ScheduleError::ContextExceedsMemory(detail)
        }
    }

    /// The fit loop for one KV format: walk the context down until the claim
    /// fits, or report the real gap at the floor. `kv_per_token` is the
    /// format's per-token cost, so the quantized retry is the same loop at
    /// half the bytes. Returns the plan and whether the context had to be
    /// reduced below what the model asked for. The walk never plans below
    /// the request's required context; a chat-driven load that cannot hold
    /// its own prompt is a typed rejection, not a silent reduction.
    fn fit_context(
        &self,
        request: &ScheduleRequest,
        hardware: &HardwareSnapshot,
        kv_per_token: u64,
        available: &ResourceClaim,
        warnings: Vec<String>,
    ) -> Result<(PlacementPlan, bool), ScheduleError> {
        let capabilities = &request.backend.capabilities;
        let requirements = &request.requirements;
        let total_layers = requirements.total_layers.max(1);
        let floor = self.context_floor(request);
        let base_context = requirements.context_tokens.max(MIN_CONTEXT).max(floor);
        let overhead = target_overhead(requirements.weights_bytes);
        let mut context = base_context;
        let mut reduced = false;
        let mut warnings = warnings;

        loop {
            let kv_cache_bytes = kv_per_token.saturating_mul(u64::from(context));
            let mut gpu_layers = if capabilities.gpu_layer_offload {
                max_gpu_layers(
                    requirements.weights_bytes,
                    kv_cache_bytes,
                    overhead,
                    available.vram_bytes,
                    total_layers,
                )
            } else {
                0
            };

            if gpu_layers < total_layers && !capabilities.cpu_offload {
                gpu_layers = 0;
            }

            if gpu_layers == 0 && !capabilities.cpu_offload {
                // A GPU-only backend can only fit the whole model. Try a
                // smaller context; at the floor, report the real gap.
                if context > floor {
                    context = (context / 2).max(floor);
                    reduced = true;
                    continue;
                }
                let required = requirements
                    .weights_bytes
                    .saturating_add(kv_cache_bytes)
                    .saturating_add(overhead)
                    .saturating_add(SAFETY_BYTES);
                return Err(self.fit_rejection(
                    request,
                    kv_per_token,
                    available,
                    hardware,
                    context,
                    required,
                ));
            }

            let claim = target_claim(
                requirements.weights_bytes,
                kv_cache_bytes,
                total_layers,
                gpu_layers,
                overhead,
            );

            if claim.vram_bytes <= available.vram_bytes && claim.ram_bytes <= available.ram_bytes {
                if reduced {
                    warnings.push(format!(
                        "context reduced from {base_context} to {context} to fit memory"
                    ));
                }
                if gpu_layers > 0 && gpu_layers < total_layers {
                    warnings.push(format!(
                        "partial offload: {gpu_layers} of {total_layers} layers on GPU"
                    ));
                }
                if gpu_layers == 0 && capabilities.gpu_layer_offload {
                    warnings.push("no GPU layers fit; using CPU".into());
                }
                if gpu_layers == 0 && capabilities.mmap {
                    warnings.push(
                        "CPU weights may be file-backed by mmap; the RAM claim is conservative"
                            .into(),
                    );
                }
                warnings.push(
                    "resource claim is an estimate; the backend must validate and may reject it"
                        .into(),
                );
                let plan = self.build_plan(
                    request,
                    hardware,
                    context,
                    gpu_layers,
                    kv_cache_bytes,
                    claim,
                    warnings,
                );
                return Ok((plan, reduced));
            }

            if context > floor {
                context = (context / 2).max(floor);
                reduced = true;
                continue;
            }

            if gpu_layers > 0 && capabilities.cpu_offload {
                let cpu_claim = target_claim(
                    requirements.weights_bytes,
                    kv_cache_bytes,
                    total_layers,
                    0,
                    overhead,
                );
                if cpu_claim.ram_bytes <= available.ram_bytes {
                    warnings.push(
                        "GPU placement does not fit; falling back to CPU at the minimum context"
                            .into(),
                    );
                    warnings.push(
                        "resource claim is an estimate; the backend must validate and may reject it"
                            .into(),
                    );
                    let plan = self.build_plan(
                        request,
                        hardware,
                        context,
                        0,
                        kv_cache_bytes,
                        cpu_claim,
                        warnings,
                    );
                    return Ok((plan, reduced));
                }
            }

            if claim.ram_bytes > available.ram_bytes {
                return Err(ScheduleError::InsufficientRam {
                    required: claim.ram_bytes,
                    available: available.ram_bytes,
                });
            }
            return Err(self.fit_rejection(
                request,
                kv_per_token,
                available,
                hardware,
                context,
                claim.vram_bytes,
            ));
        }
    }
}

impl ResourceScheduler for AdmissionScheduler {
    fn plan(
        &self,
        request: &ScheduleRequest,
        hardware: &HardwareSnapshot,
    ) -> Result<PlacementPlan, ScheduleError> {
        let capabilities = &request.backend.capabilities;
        let requirements = &request.requirements;

        if !capabilities.gpu_layer_offload && !capabilities.cpu_offload {
            return Err(ScheduleError::UnsupportedCapability(
                "backend declares neither GPU nor CPU offload".into(),
            ));
        }
        if request.expert_routing == Some(ExpertRoutingPolicy::PleDirect)
            && !capabilities.ple_routing
        {
            return Err(ScheduleError::UnsupportedCapability(
                "expert_routing ple_direct requires the ple_routing capability".into(),
            ));
        }
        if request.kv_offload.is_some() && !capabilities.kv_offload {
            return Err(ScheduleError::UnsupportedCapability(
                "kv_offload requires the kv_offload capability; Newton does not downgrade it"
                    .into(),
            ));
        }

        let base_context = requirements.context_tokens.max(MIN_CONTEXT);
        let kv_per_token = requirements.kv_cache_bytes / u64::from(base_context);

        let available = {
            let ledger = self
                .ledger
                .lock()
                .map_err(|_| ScheduleError::Internal("memory ledger lock is poisoned".into()))?;
            ledger.available(hardware)
        };

        let mut warnings = Vec::new();
        if request.kv_offload.is_some() {
            warnings.push(
                "kv_offload auto: the backend moves cold KV tiers itself and reports the split;                  the reservation stays conservative until then"
                    .into(),
            );
        }

        // The fit gate for a load that named a required context. The full
        // requirement - every layer's weights and the whole KV cache - must
        // fit the fresh free VRAM minus headroom at the context the plan
        // will use, before any placement is attempted. A plan that "fits"
        // only by splitting layers across PCIe is the 600 s prefill
        // pathology (row 421, 2026-12-12): the claim is arithmetically
        // honest and the prefill still runs at CPU rates. The ladder picks
        // the largest context the memory actually holds: f16 at the profile
        // target, then q8_0 there, then f16 at the required floor, then
        // q8_0 at the floor, then a typed refusal. A load without a required
        // context keeps the fit loop's own reduction floor.
        let (fit_request, kv_per_token_used, quantized_by_gate) =
            match request.required_context_tokens {
                None => (request.clone(), kv_per_token, false),
                Some(required) => {
                    let gated = capabilities.gpu_layer_offload;
                    let floor = required.max(MIN_CONTEXT).min(base_context);
                    let total_layers = requirements.total_layers.max(1);
                    let overhead = target_overhead(requirements.weights_bytes);
                    let full_at = |context: u32, per_token: u64| {
                        target_claim(
                            requirements.weights_bytes,
                            per_token.saturating_mul(u64::from(context)),
                            total_layers,
                            total_layers,
                            overhead,
                        )
                        .vram_bytes
                    };
                    let quantized_per_token = kv_per_token / 2;
                    let quant_allowed = request.kv_quant_allowed
                        && capabilities.kv_quant_q8_0
                        && quantized_per_token > 0;
                    if gated {
                        let mut split_fallback = false;
                        let choice = if full_at(base_context, kv_per_token)
                            <= available.vram_bytes
                        {
                            (base_context, kv_per_token, false)
                        } else if quant_allowed
                            && full_at(base_context, quantized_per_token)
                                <= available.vram_bytes
                        {
                            (base_context, quantized_per_token, true)
                        } else if full_at(floor, kv_per_token) <= available.vram_bytes {
                            (floor, kv_per_token, false)
                        } else if quant_allowed
                            && full_at(floor, quantized_per_token) <= available.vram_bytes
                        {
                            (floor, quantized_per_token, true)
                        } else if self.split_fallback {
                            // No full placement fits the required context. A
                            // refusal here makes every model that has to keep
                            // layers off the card unusable from a chat request
                            // -- the models a shared machine keeps inside a
                            // VRAM ceiling are exactly those. Plan the split
                            // placement the ungated path would have planned,
                            // at the context floor, and say what it costs: a
                            // split prefill runs partly at processor rates.
                            split_fallback = true;
                            (floor, kv_per_token, false)
                        } else {
                            return Err(self.fit_rejection(
                                request,
                                kv_per_token,
                                &available,
                                hardware,
                                floor,
                                full_at(floor, kv_per_token),
                            ));
                        };
                        if split_fallback {
                            warnings.push(format!(
                                "no full placement fits {} tokens: planning a split placement, so prefill runs partly on the processor",
                                choice.0
                            ));
                        }
                        let mut clamped = request.clone();
                        clamped.requirements.context_tokens = choice.0;
                        (clamped, choice.1, choice.2)
                    } else {
                        // A backend that cannot place anything on GPU has no
                        // VRAM claim to gate; the RAM budget governs it.
                        (request.clone(), kv_per_token, false)
                    }
                }
            };

        let (mut plan, reduced) =
            self.fit_context(&fit_request, hardware, kv_per_token_used, &available, warnings)?;
        if plan.gpu_layers < request.requirements.total_layers.max(1) {
            plan.warnings.push(format!(
                "partial offload: {} of {} layers on the GPU; the rest runs on the processor",
                plan.gpu_layers,
                request.requirements.total_layers.max(1)
            ));
        }
        if quantized_by_gate {
            plan.kv_cache_type = KvCacheType::Q8_0;
            plan.warnings.push(
                "KV q8_0: the required context only fits quantized; answers may differ slightly"
                    .into(),
            );
        }

        // The context only fit by being cut. When the load accepts the trade
        // and the backend declares the capability, the same fit at q8_0's
        // half-bytes may hold the full context; the larger context wins and
        // the plan says the cache is quantized. A fit at f16 is never
        // quantized, and a quantized plan is always recorded as one.
        if reduced && !quantized_by_gate && request.kv_quant_allowed && capabilities.kv_quant_q8_0 {
            let quantized_per_token = kv_per_token / 2;
            if quantized_per_token > 0 {
                if let Ok((quantized, _)) =
                    self.fit_context(request, hardware, quantized_per_token, &available, Vec::new())
                {
                    if quantized.context_tokens > plan.context_tokens {
                        let mut warnings = plan.warnings.clone();
                        warnings.push(
                            "KV q8_0: the full context only fits quantized; answers may differ slightly"
                                .into(),
                        );
                        plan = quantized;
                        plan.kv_cache_type = KvCacheType::Q8_0;
                        plan.warnings = warnings;
                    }
                }
            }
        }
        Ok(plan)
    }

    /// Plan as if `replace` were already released. Planning is a proposal, so
    /// the old reservation goes back before this returns. The API holds its
    /// load lock; no other load can plan in the short gap.
    fn plan_replacing(
        &self,
        request: &ScheduleRequest,
        hardware: &HardwareSnapshot,
        replace: Option<&str>,
    ) -> Result<PlacementPlan, ScheduleError> {
        let Some(replace) = replace else {
            return self.plan(request, hardware);
        };
        let old = {
            let mut ledger = self
                .ledger
                .lock()
                .map_err(|_| ScheduleError::Internal("memory ledger lock is poisoned".into()))?;
            ledger.remove(replace)
        };
        // The card still holds the old model's bytes, so `hardware.vram_free`
        // is the reading with that model resident. Taking the reservation out
        // of the ledger stops it being charged twice, but the budget is the
        // *measured* free memory floored at the headroom -- on a card holding
        // a 3.4 GiB model that floors to zero and no replacement can ever be
        // planned. Hand the plan the reading it will see once the old model is
        // stopped, and let admission re-measure before it commits.
        let projected = old.as_ref().map(|reservation| {
            let vram = reservation
                .plan
                .total_vram_bytes()
                .min(hardware.vram_total.saturating_sub(hardware.vram_free));
            // The released claim is real room only up to the ceiling. Adding
            // it on top of a capped reading invents VRAM the operator kept for
            // other engines, and spends the headroom the fit check reserves.
            let projected_free = hardware
                .vram_free
                .saturating_add(vram)
                .min(self.vram_cap_bytes.unwrap_or(u64::MAX));
            HardwareSnapshot {
                vram_free: projected_free,
                ram_available: hardware
                    .ram_available
                    .saturating_add(reservation.plan.total_ram_bytes()),
                ..hardware.clone()
            }
        });
        let result = self.plan(request, projected.as_ref().unwrap_or(hardware));
        if let Some(old) = old {
            if let Ok(mut ledger) = self.ledger.lock() {
                ledger.insert(old);
            }
        }
        result
    }

    fn admit(
        &self,
        plan: PlacementPlan,
        hardware: &HardwareSnapshot,
    ) -> Result<Reservation, ScheduleError> {
        let mut ledger = self
            .ledger
            .lock()
            .map_err(|_| ScheduleError::Internal("memory ledger lock is poisoned".into()))?;
        ledger.validate(&plan)?;

        let available = ledger.available(hardware);
        let required_vram = plan.total_vram_bytes();
        let required_ram = plan.total_ram_bytes();
        if required_vram > available.vram_bytes || required_ram > available.ram_bytes {
            return Err(ScheduleError::InsufficientResources {
                required: ResourceClaim {
                    vram_bytes: required_vram,
                    ram_bytes: required_ram,
                    expert_cache_bytes: plan.claim.expert_cache_bytes,
                },
                available,
            });
        }

        let id = format!("res-{}", self.next_id.fetch_add(1, Ordering::SeqCst));
        let reservation = Reservation {
            id,
            plan,
            created_at: now_secs(),
        };
        ledger.insert(reservation.clone());
        Ok(reservation)
    }

    /// Admit while treating the old reservation as released. The old entry
    /// stays until the caller releases it after a successful unload, so a
    /// failed swap cannot lose it.
    fn admit_replacing(
        &self,
        plan: PlacementPlan,
        replace: Option<&str>,
        hardware: &HardwareSnapshot,
    ) -> Result<Reservation, ScheduleError> {
        let mut ledger = self
            .ledger
            .lock()
            .map_err(|_| ScheduleError::Internal("memory ledger lock is poisoned".into()))?;
        ledger.validate(&plan)?;

        let available = match replace {
            Some(id) => ledger.available_excluding(hardware, id),
            None => ledger.available(hardware),
        };
        let required_vram = plan.total_vram_bytes();
        let required_ram = plan.total_ram_bytes();
        if required_vram > available.vram_bytes || required_ram > available.ram_bytes {
            return Err(ScheduleError::InsufficientResources {
                required: ResourceClaim {
                    vram_bytes: required_vram,
                    ram_bytes: required_ram,
                    expert_cache_bytes: plan.claim.expert_cache_bytes,
                },
                available,
            });
        }

        let id = format!("res-{}", self.next_id.fetch_add(1, Ordering::SeqCst));
        let reservation = Reservation {
            id,
            plan,
            created_at: now_secs(),
        };
        ledger.insert(reservation.clone());
        Ok(reservation)
    }

    fn release(&self, reservation_id: &str) {
        if let Ok(mut ledger) = self.ledger.lock() {
            ledger.remove(reservation_id);
        }
    }

    fn reservations(&self) -> Vec<ReservationSummary> {
        self.ledger
            .lock()
            .map(|ledger| ledger.list())
            .unwrap_or_default()
    }

    fn available(&self, hardware: &HardwareSnapshot) -> ResourceClaim {
        self.ledger
            .lock()
            .map(|ledger| ledger.available(hardware))
            .unwrap_or_default()
    }

    fn available_excluding(
        &self,
        hardware: &HardwareSnapshot,
        exclude: &str,
    ) -> ResourceClaim {
        self.ledger
            .lock()
            .map(|ledger| ledger.available_excluding(hardware, exclude))
            .unwrap_or_default()
    }

    fn reserve_expert_cache(
        &self,
        reservation_id: &str,
        bytes: u64,
        hardware: &HardwareSnapshot,
    ) -> Result<ResourceClaim, ScheduleError> {
        let mut ledger = self
            .ledger
            .lock()
            .map_err(|_| ScheduleError::Internal("memory ledger lock is poisoned".into()))?;
        ledger.reserve_expert_cache(reservation_id, bytes, hardware)
    }
}

fn max_gpu_layers(
    weights_bytes: u64,
    kv_cache_bytes: u64,
    overhead: u64,
    available_vram: u64,
    total_layers: u32,
) -> u32 {
    let full = weights_bytes
        .saturating_add(kv_cache_bytes)
        .saturating_add(overhead)
        .saturating_add(SAFETY_BYTES);
    if full <= available_vram {
        return total_layers;
    }

    let usable = available_vram.saturating_sub(SAFETY_BYTES.saturating_add(overhead));
    let per_layer = weights_bytes
        .saturating_add(kv_cache_bytes)
        / u64::from(total_layers.max(1));
    if per_layer == 0 {
        return 0;
    }
    (usable / per_layer).min(u64::from(total_layers)) as u32
}

/// The per-load overhead that `target_claim` adds. Callers that rebuild the
/// target claim from a placement plan must use this exact value.
pub fn target_overhead(weights_bytes: u64) -> u64 {
    (weights_bytes / 20).max(256 * MIB)
}

fn target_claim(
    weights_bytes: u64,
    kv_cache_bytes: u64,
    total_layers: u32,
    gpu_layers: u32,
    overhead: u64,
) -> ResourceClaim {
    let total_layers = u64::from(total_layers.max(1));
    let gpu_layers = u64::from(gpu_layers.min(total_layers as u32));
    let gpu_weights = weights_bytes.saturating_mul(gpu_layers) / total_layers;
    let gpu_kv = kv_cache_bytes.saturating_mul(gpu_layers) / total_layers;
    let ram_weights = weights_bytes.saturating_sub(gpu_weights);
    let ram_kv = kv_cache_bytes.saturating_sub(gpu_kv);

    let vram_bytes = if gpu_layers > 0 {
        gpu_weights
            .saturating_add(gpu_kv)
            .saturating_add(overhead)
            .saturating_add(SAFETY_BYTES)
    } else {
        0
    };
    let ram_bytes = ram_weights
        .saturating_add(ram_kv)
        .saturating_add(if gpu_layers == 0 {
            overhead.saturating_add(SAFETY_BYTES)
        } else {
            0
        });

    ResourceClaim {
        vram_bytes,
        ram_bytes,
        expert_cache_bytes: 0,
    }
}

fn now_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_secs())
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use newton_core::{
        Accelerator, BackendCapabilities, BackendCandidate, ExpertRoutingPolicy, KvOffload,
        ModelFormat, ModelRequirements,
    };

    fn capabilities() -> BackendCapabilities {
        BackendCapabilities {
            formats: vec![ModelFormat::Gguf],
            accelerators: vec![Accelerator::Cuda, Accelerator::Cpu],
            gpu_layer_offload: true,
            cpu_offload: true,
            kv_cache_control: true,
            mmap: true,
            ..Default::default()
        }
    }

    fn hardware(vram: u64, ram: u64) -> HardwareSnapshot {
        HardwareSnapshot {
            ram_total: 64 * 1024 * MIB,
            ram_available: ram,
            vram_total: vram,
            vram_free: vram,
            cpu_physical_cores: 8,
            cpu_logical_cores: 16,
            ..Default::default()
        }
    }

    fn request(weights: u64, kv: u64, context: u32) -> ScheduleRequest {
        ScheduleRequest {
            model_id: 1,
            variant_id: None,
            profile_id: Some("balanced".into()),
            expert_routing: None,
            kv_offload: None,
            kv_quant_allowed: false,
            required_context_tokens: None,
            requirements: ModelRequirements {
                weights_bytes: weights,
                kv_cache_bytes: kv,
                context_tokens: context,
                total_layers: 32,
                needs_vision: false,
                needs_audio: false,
            },
            backend: BackendCandidate {
                name: "mock".into(),
                capabilities: capabilities(),
            },
        }
    }

    #[test]
    fn plan_replacing_sees_the_room_the_old_model_frees() {
        // The card holds the loaded model, so the measured free VRAM is what
        // is left after it: 3.4 GiB of a 16 GiB card, which is barely above
        // the 1.6 GiB headroom. A plain plan has no room for a 2 GiB model and
        // drops it to CPU; the same plan drawn against the reading the card
        // will have once the old model is stopped fits on the GPU. This is the
        // chat-path switch: it planned against the occupied reading and
        // refused, while POST /load planned after the unload and succeeded.
        let scheduler = AdmissionScheduler::new();
        let roomy = hardware(16 * 1024 * MIB, 32 * 1024 * MIB);
        let resident = scheduler
            .plan(&request(3 * 1024 * MIB, 512 * MIB, 8192), &roomy)
            .unwrap();
        let resident = scheduler.admit(resident, &roomy).unwrap();
        assert!(resident.plan.claim.vram_bytes > 0);

        let mut occupied = roomy.clone();
        occupied.vram_free = 3_400 * MIB;

        let incoming = request(2 * 1024 * MIB, 512 * MIB, 8192);
        let without_credit = scheduler.plan(&incoming, &occupied).unwrap();
        assert_eq!(without_credit.gpu_layers, 0);

        let before = scheduler.available(&occupied).vram_bytes;
        let with_credit = scheduler
            .plan_replacing(&incoming, &occupied, Some(&resident.id))
            .unwrap();
        assert_eq!(with_credit.gpu_layers, 32);

        // Planning is a proposal: the old reservation is back in the ledger.
        assert_eq!(scheduler.available(&occupied).vram_bytes, before);
    }

    /// The configuration the daemon on this box actually runs: a chat-driven
    /// load (a required context) of a model larger than the card's reading,
    /// with split placement allowed. It must plan a partial placement, keep
    /// the context floor in the plan, and put some layers on the GPU so the
    /// prefill is not the all-processor case.
    #[test]
    fn chat_load_with_split_placement_allowed_plans_partial_offload() {
        let hardware = hardware(8 * 1024 * MIB, 32 * 1024 * MIB);
        let mut request = request(12 * 1024 * MIB, 1024 * MIB, 8192);
        request.required_context_tokens = Some(512);

        let scheduler = AdmissionScheduler::new().with_split_fallback(true);
        let plan = scheduler.plan(&request, &hardware).unwrap();

        assert!(plan.gpu_layers > 0, "some layers must stay on the card");
        assert!(plan.gpu_layers < request.requirements.total_layers);
        assert_eq!(plan.context_tokens, 512);
        assert!(
            plan.warnings.iter().any(|warning| warning.contains("partial offload")),
            "the plan must say what it kept off the card: {:?}",
            plan.warnings
        );
        assert!(
            plan.warnings.iter().any(|warning| warning.contains("split placement")),
            "the plan must say why it is split: {:?}",
            plan.warnings
        );
    }

    /// The shipped default is the gate, and it stays: the same chat load with
    /// no switch is refused (`a_required_context_rejects_even_when_a_layer_split_would_fit`
    /// covers the refusal itself, this is the switch-off arm of the pair).
    #[test]
    fn chat_load_without_split_placement_refuses_the_same_model() {
        let hardware = hardware(8 * 1024 * MIB, 32 * 1024 * MIB);
        let mut request = request(12 * 1024 * MIB, 1024 * MIB, 8192);
        request.required_context_tokens = Some(512);

        let scheduler = AdmissionScheduler::new();
        let error = scheduler.plan(&request, &hardware).unwrap_err();
        assert!(
            matches!(error, ScheduleError::VramFitExceeded(_)),
            "expected the full-placement gate, got {error:?}"
        );
    }

    /// The claim a plan reports must fit the reading it was drawn from, after
    /// the headroom the fit check reserves. Live numbers: a 3.5 GiB VRAM cap on
    /// a 16 GiB card, the 12.06 GiB MoE model, a chat-driven 512-token floor.
    #[test]
    fn a_plan_never_claims_more_than_the_reading_allows_after_headroom() {
        let mut hw = hardware(16 * 1024 * MIB, 32 * 1024 * MIB);
        hw.vram_free = 3_580 * MIB;
        let mut request = request(12_954_108_000, 1024 * MIB, 8192);
        request.required_context_tokens = Some(512);
        let scheduler = AdmissionScheduler::new().with_split_fallback(true);
        let plan = scheduler.plan(&request, &hw).unwrap();
        let budget = crate::memory::vram_budget(&hw);
        assert!(
            plan.claim.vram_bytes <= budget,
            "claim {} MiB exceeds the {} MiB budget (layers {} of {}): {}",
            plan.claim.vram_bytes / MIB,
            budget / MIB,
            plan.gpu_layers,
            plan.total_layers,
            plan.warnings.join(" | ")
        );
    }

    /// A replacement plans against the reading it will have once the old
    /// model is stopped. With a ceiling set, that projection must not add the
    /// replaced claim on top of the ceiling: it would invent VRAM the operator
    /// kept for other engines and spend the headroom the fit check reserves.
    #[test]
    fn a_replacement_projection_cannot_grow_past_the_ceiling() {
        let roomy = hardware(16 * 1024 * MIB, 32 * 1024 * MIB);
        let mut capped = roomy.clone();
        capped.vram_free = 3_580 * MIB;

        let incoming = request(12_954_108_000, 1024 * MIB, 8192);
        // The claim is booked against the ledger, which lives in the scheduler
        // that admitted it, so one scheduler does both steps.
        let both = AdmissionScheduler::new()
            .with_split_fallback(true)
            .with_vram_cap(Some(3_580 * MIB));
        let resident_plan = both
            .plan(&request(2 * 1024 * MIB, 256 * MIB, 8192), &roomy)
            .unwrap();
        let resident = both.admit(resident_plan, &roomy).unwrap();
        let plan = both
            .plan_replacing(&incoming, &capped, Some(&resident.id))
            .unwrap();
        let budget = crate::memory::vram_budget(&capped);
        assert!(
            plan.claim.vram_bytes <= budget,
            "claim {} MiB exceeds the {} MiB budget under a {} MiB ceiling (layers {})",
            plan.claim.vram_bytes / MIB,
            budget / MIB,
            3_580,
            plan.gpu_layers
        );

        // Without a ceiling the released claim is real room and is credited.
        let uncapped = AdmissionScheduler::new().with_split_fallback(true);
        let resident_plan = uncapped
            .plan(&request(2 * 1024 * MIB, 256 * MIB, 8192), &roomy)
            .unwrap();
        let resident = uncapped.admit(resident_plan, &roomy).unwrap();
        let plan = uncapped
            .plan_replacing(&incoming, &capped, Some(&resident.id))
            .unwrap();
        assert!(plan.gpu_layers > 2, "the released claim must buy layers");
    }

    #[test]
    fn plans_full_gpu_offload() {
        let scheduler = AdmissionScheduler::new();
        let plan = scheduler
            .plan(
                &request(4 * 1024 * MIB, 1024 * MIB, 8192),
                &hardware(16 * 1024 * MIB, 32 * 1024 * MIB),
            )
            .unwrap();
        assert_eq!(plan.gpu_layers, 32);
        assert_eq!(plan.context_tokens, 8192);
        assert_eq!(plan.threads, 8);
        assert!(plan.claim.vram_bytes > 0);
    }

    #[test]
    fn ple_direct_without_capability_is_rejected_at_admission() {
        let scheduler = AdmissionScheduler::new();
        let mut request = request(4 * 1024 * MIB, 1024 * MIB, 8192);
        request.expert_routing = Some(ExpertRoutingPolicy::PleDirect);
        let error = scheduler
            .plan(
                &request,
                &hardware(16 * 1024 * MIB, 32 * 1024 * MIB),
            )
            .unwrap_err();
        match error {
            ScheduleError::UnsupportedCapability(message) => {
                assert!(message.contains("ple_routing"), "{message}");
            }
            other => panic!("expected UnsupportedCapability, got {other:?}"),
        }
    }

    #[test]
    fn ple_direct_with_capability_is_admitted_and_plan_carries_it() {
        let scheduler = AdmissionScheduler::new();
        let mut request = request(4 * 1024 * MIB, 1024 * MIB, 8192);
        request.expert_routing = Some(ExpertRoutingPolicy::PleDirect);
        request.backend.capabilities.ple_routing = true;
        let plan = scheduler
            .plan(
                &request,
                &hardware(16 * 1024 * MIB, 32 * 1024 * MIB),
            )
            .unwrap();
        assert_eq!(plan.expert_routing, Some(ExpertRoutingPolicy::PleDirect));
    }

    #[test]
    fn kv_offload_auto_without_capability_is_rejected_not_downgraded() {
        let scheduler = AdmissionScheduler::new();
        let mut request = request(4 * 1024 * MIB, 1024 * MIB, 8192);
        request.kv_offload = Some(KvOffload::Auto);
        let error = scheduler
            .plan(
                &request,
                &hardware(16 * 1024 * MIB, 32 * 1024 * MIB),
            )
            .unwrap_err();
        match error {
            ScheduleError::UnsupportedCapability(message) => {
                assert!(message.contains("kv_offload"), "{message}");
            }
            other => panic!("expected UnsupportedCapability, got {other:?}"),
        }
    }

    #[test]
    fn kv_offload_auto_with_capability_is_admitted_and_plan_carries_it() {
        let scheduler = AdmissionScheduler::new();
        let mut request = request(4 * 1024 * MIB, 1024 * MIB, 8192);
        request.kv_offload = Some(KvOffload::Auto);
        request.backend.capabilities.kv_offload = true;
        let plan = scheduler
            .plan(
                &request,
                &hardware(16 * 1024 * MIB, 32 * 1024 * MIB),
            )
            .unwrap();
        assert_eq!(plan.kv_offload, Some(KvOffload::Auto));
        assert_eq!(plan.kv_on_ssd_bytes, 0);
    }

    #[test]
    fn a_context_that_only_fits_quantized_is_planned_with_q8_0_and_says_so() {
        let scheduler = AdmissionScheduler::new();
        // f16 KV at the full 65,536-token context is 12 GiB and even the
        // VRAM-plus-RAM split cannot hold it, so f16 cuts the context in
        // half; q8_0's 6 GiB holds it.
        let mut request = request(4 * MIB, 12 * 1024 * MIB, 65_536);
        request.kv_quant_allowed = true;
        request.backend.capabilities.kv_quant_q8_0 = true;
        let plan = scheduler
            .plan(&request, &hardware(6 * 1024 * MIB, 6 * 1024 * MIB))
            .unwrap();
        assert_eq!(plan.context_tokens, 65_536);
        assert_eq!(plan.kv_cache_type, KvCacheType::Q8_0);
        assert!(plan
            .warnings
            .iter()
            .any(|warning| warning.contains("q8_0") && warning.contains("answers may differ")));
    }

    #[test]
    fn a_required_context_memory_cannot_hold_rejects_with_context_exceeds_memory() {
        let scheduler = AdmissionScheduler::new();
        let mut request = request(4 * MIB, 12 * 1024 * MIB, 65_536);
        request.required_context_tokens = Some(65_536);
        let error = scheduler
            .plan(&request, &hardware(6 * 1024 * MIB, 6 * 1024 * MIB))
            .unwrap_err();
        match error {
            ScheduleError::ContextExceedsMemory(fit) => {
                assert_eq!(fit.context_tokens, 65_536);
                assert!(fit.largest_fitting_tokens < 65_536);
                assert!(fit.largest_fitting_tokens >= 512);
                assert_eq!(fit.free_vram_bytes, 6 * 1024 * MIB);
                assert_eq!(fit.kv_bytes, 12 * 1024 * MIB);
                assert!(fit.headroom_bytes > 0);
                assert!(fit.required_bytes > fit.kv_bytes);
            }
            other => panic!("expected ContextExceedsMemory, got {other:?}"),
        }
    }

    #[test]
    fn a_model_that_cannot_be_held_at_all_rejects_with_insufficient_vram() {
        let scheduler = AdmissionScheduler::new();
        let mut request = request(4 * MIB, 12 * 1024 * MIB, 65_536);
        request.required_context_tokens = Some(65_536);
        let error = scheduler
            .plan(&request, &hardware(1024 * MIB, 32 * 1024 * MIB))
            .unwrap_err();
        match error {
            ScheduleError::VramFitExceeded(fit) => {
                assert_eq!(fit.largest_fitting_tokens, 0);
                assert_eq!(fit.available_bytes, 0);
                assert_eq!(fit.free_vram_bytes, 1024 * MIB);
            }
            other => panic!("expected VramFitExceeded, got {other:?}"),
        }
    }

    #[test]
    fn a_required_context_that_only_fits_quantized_is_planned_with_q8_0() {
        let scheduler = AdmissionScheduler::new();
        let mut request = request(4 * MIB, 12 * 1024 * MIB, 65_536);
        request.required_context_tokens = Some(65_536);
        request.kv_quant_allowed = true;
        request.backend.capabilities.kv_quant_q8_0 = true;
        // f16's full requirement misses the 11.7 MiB budget; q8_0's half
        // bytes hold the required context whole.
        let plan = scheduler
            .plan(&request, &hardware(13 * 1024 * MIB, 32 * 1024 * MIB))
            .unwrap();
        assert_eq!(plan.context_tokens, 65_536);
        assert_eq!(plan.kv_cache_type, KvCacheType::Q8_0);
        assert!(plan.warnings.iter().any(|warning| warning.contains("q8_0")));
    }

    #[test]
    fn a_required_context_rejects_even_when_a_layer_split_would_fit() {
        let scheduler = AdmissionScheduler::new();
        // The 8-of-32 split claims less VRAM than the budget, but the full
        // requirement does not fit: this is the shape that served row 421's
        // 600 s prefill, and it must refuse, not load.
        let mut request = request(4 * 1024 * MIB, 12 * 1024 * MIB, 65_536);
        request.required_context_tokens = Some(65_536);
        let error = scheduler
            .plan(&request, &hardware(6 * 1024 * MIB, 6 * 1024 * MIB))
            .unwrap_err();
        assert!(matches!(
            error,
            ScheduleError::ContextExceedsMemory(_) | ScheduleError::VramFitExceeded(_)
        ));
    }

    #[test]
    fn largest_fitting_context_retries_successfully() {
        let scheduler = AdmissionScheduler::new();
        let mut request = request(4 * MIB, 12 * 1024 * MIB, 65_536);
        request.required_context_tokens = Some(65_536);
        let error = scheduler
            .plan(&request, &hardware(6 * 1024 * MIB, 6 * 1024 * MIB))
            .unwrap_err();
        let ScheduleError::ContextExceedsMemory(fit) = error else {
            panic!("expected ContextExceedsMemory");
        };
        let retry_at = fit.largest_fitting_tokens;
        assert!(retry_at >= 512, "the number must be usable: {retry_at}");
        let mut retry = request;
        retry.required_context_tokens = Some(retry_at);
        let plan = scheduler
            .plan(&retry, &hardware(6 * 1024 * MIB, 6 * 1024 * MIB))
            .expect("the named largest context must admit on the same reading");
        assert_eq!(plan.context_tokens, retry_at);
    }

    #[test]
    fn kv_quant_without_the_capability_reduces_instead() {
        let scheduler = AdmissionScheduler::new();
        let mut request = request(4 * MIB, 12 * 1024 * MIB, 65_536);
        request.kv_quant_allowed = true;
        // The capability is not declared: the plan reduces at f16 and never
        // assumes the quantized cache.
        let plan = scheduler
            .plan(&request, &hardware(6 * 1024 * MIB, 6 * 1024 * MIB))
            .unwrap();
        assert!(plan.context_tokens < 65_536);
        assert_eq!(plan.kv_cache_type, KvCacheType::F16);
        assert!(!plan.warnings.iter().any(|warning| warning.contains("q8_0")));
    }

    #[test]
    fn a_f16_fit_is_never_quantized() {
        let scheduler = AdmissionScheduler::new();
        let mut request = request(4 * MIB, 12 * 1024 * MIB, 65_536);
        request.kv_quant_allowed = true;
        request.backend.capabilities.kv_quant_q8_0 = true;
        // The card holds the f16 plan whole, so there is nothing to trade.
        let plan = scheduler
            .plan(&request, &hardware(16 * 1024 * MIB, 32 * 1024 * MIB))
            .unwrap();
        assert_eq!(plan.context_tokens, 65_536);
        assert_eq!(plan.kv_cache_type, KvCacheType::F16);
        assert!(!plan.warnings.iter().any(|warning| warning.contains("q8_0")));
    }

    #[test]
    fn reduces_context_when_memory_is_tight() {
        let scheduler = AdmissionScheduler::new();
        let plan = scheduler
            .plan(
                &request(4 * 1024 * MIB, 8 * 1024 * MIB, 8192),
                &hardware(2 * 1024 * MIB, 8 * 1024 * MIB),
            )
            .unwrap();
        assert!(plan.context_tokens < 8192);
        assert!(plan
            .warnings
            .iter()
            .any(|warning| warning.contains("context reduced")));
    }

    #[test]
    fn admission_rejects_overcommit_and_release_frees_it() {
        let scheduler = AdmissionScheduler::new();
        let hardware = hardware(12 * 1024 * MIB, 32 * 1024 * MIB);
        let plan = scheduler
            .plan(&request(6 * 1024 * MIB, 1024 * MIB, 8192), &hardware)
            .unwrap();
        let reservation = scheduler.admit(plan.clone(), &hardware).unwrap();
        assert_eq!(scheduler.reservations().len(), 1);

        let error = scheduler.admit(plan, &hardware).unwrap_err();
        assert!(matches!(
            error,
            ScheduleError::InsufficientResources { .. } | ScheduleError::InsufficientVram { .. }
        ));

        scheduler.release(&reservation.id);
        assert!(scheduler.reservations().is_empty());
    }

    #[test]
    fn expert_cache_bytes_join_the_existing_reservation() {
        let scheduler = AdmissionScheduler::new();
        let hardware = hardware(12 * 1024 * MIB, 32 * 1024 * MIB);
        let budget = scheduler.available(&hardware).vram_bytes;
        let plan = scheduler
            .plan(&request(4 * 1024 * MIB, 1024 * MIB, 8192), &hardware)
            .unwrap();
        let reservation = scheduler.admit(plan, &hardware).unwrap();
        let before = reservation.plan.claim.vram_bytes;
        let available_before = scheduler.available(&hardware).vram_bytes;

        let claim = scheduler
            .reserve_expert_cache(&reservation.id, 256 * MIB, &hardware)
            .unwrap();
        assert_eq!(claim.expert_cache_bytes, 256 * MIB);
        assert_eq!(claim.vram_bytes, before + 256 * MIB);
        assert_eq!(
            scheduler.available(&hardware).vram_bytes,
            available_before - 256 * MIB
        );

        assert!(scheduler
            .reserve_expert_cache(&reservation.id, MIB, &hardware)
            .is_err());

        scheduler.release(&reservation.id);
        assert!(scheduler.reservations().is_empty());
        assert_eq!(scheduler.available(&hardware).vram_bytes, budget);
    }

    #[test]
    fn cpu_only_plan_uses_ram() {
        let mut caps = capabilities();
        caps.gpu_layer_offload = false;
        let scheduler = AdmissionScheduler::new();
        let request = ScheduleRequest {
            model_id: 2,
            variant_id: None,
            profile_id: None,
            expert_routing: None,
            kv_offload: None,
            kv_quant_allowed: false,
            required_context_tokens: None,
            requirements: ModelRequirements {
                weights_bytes: 1024 * MIB,
                kv_cache_bytes: 256 * MIB,
                context_tokens: 4096,
                total_layers: 32,
                needs_vision: false,
                needs_audio: false,
            },
            backend: BackendCandidate {
                name: "cpu".into(),
                capabilities: caps,
            },
        };
        let plan = scheduler
            .plan(&request, &hardware(0, 32 * 1024 * MIB))
            .unwrap();
        assert_eq!(plan.gpu_layers, 0);
        assert_eq!(plan.claim.vram_bytes, 0);
        assert!(plan.claim.ram_bytes > 0);
    }

    use newton_core::{
        AcceptancePolicy, SpeculativeClaimInput, SpeculativePlan, StreamSlot, StreamingClaim,
        TargetClaimInput, TokenizerIdentity, TokenizerWarning,
    };

    fn tokenizer_identity(label: &str, special: Option<&str>) -> TokenizerIdentity {
        TokenizerIdentity {
            model_type: "llama".into(),
            vocab_size: 3,
            tokenizer_hash: format!("v1:{label}"),
            special_tokens_hash: special.map(|value| format!("v1:{value}")),
        }
    }

    fn claim_input(artifact: &TokenizerIdentity) -> ClaimInput {
        ClaimInput {
            target: TargetClaimInput {
                target_artifact_sha256: Some("target".into()),
                weights_bytes: 4 * MIB,
                kv_cache_bytes: MIB,
                total_layers: 32,
                gpu_layers: 32,
                overhead_bytes: 256 * MIB,
                expert_cache_bytes: 0,
                artifact_tokenizer: Some(artifact.clone()),
                model_tokenizer: Some(artifact.clone()),
            },
            speculative: None,
            streaming: None,
        }
    }

    fn speculative(
        _target: &TokenizerIdentity,
        draft: &TokenizerIdentity,
    ) -> SpeculativeClaimInput {
        SpeculativeClaimInput {
            plan: SpeculativePlan {
                intent: SpeculativeIntent::Enabled,
                draft_artifact_id: Some("sha256:draft".into()),
                draft_artifact_sha256: Some("draft".into()),
                draft_variant_id: None,
                draft_tokenizer_identity: Some(draft.clone()),
                draft_ngl: 32,
                draft_ctx: 4096,
                max_draft_tokens: 4,
                acceptance_policy: AcceptancePolicy::Greedy,
                fallback_allowed: false,
                spec_source: None,
                lossless_claimed: false,
                lossless_verified: None,
                deterministic_at_temp_zero: false,
            },
            draft_artifact_sha256: Some("draft".into()),
            draft_artifact_tokenizer: Some(draft.clone()),
            draft_weights_bytes: 2 * MIB,
            draft_ram_bytes: 0,
            draft_kv_per_token_bytes: 64,
            backend_supports_speculative: true,
            backend_draft_separate_process: true,
        }
    }

    #[test]
    fn no_speculative_plan_keeps_the_old_claim() {
        let scheduler = AdmissionScheduler::new();
        let hardware = hardware(2048 * MIB, 32 * 1024 * MIB);
        let available = scheduler.available(&hardware);
        let identity = tokenizer_identity("tokens", Some("special"));
        let decision = claim_for(&claim_input(&identity), &available).unwrap();
        assert!(decision.claim.draft.is_none());
        assert!(decision.claim.streaming.is_none());
        assert!(decision.warnings.is_empty());
        let old = target_claim(4 * MIB, MIB, 32, 32, 256 * MIB);
        assert_eq!(decision.claim.target, old);
        assert!(scheduler.reservations().is_empty());
    }

    #[test]
    fn draft_artifact_mismatch_is_rejected_before_any_reservation() {
        let scheduler = AdmissionScheduler::new();
        let hardware = hardware(2048 * MIB, 32 * 1024 * MIB);
        let available = scheduler.available(&hardware);
        let identity = tokenizer_identity("tokens", Some("special"));
        let mut input = claim_input(&identity);
        let mut spec = speculative(&identity, &identity);
        spec.draft_artifact_sha256 = Some("other".into());
        input.speculative = Some(spec);
        assert_eq!(
            claim_for(&input, &available).unwrap_err(),
            ClaimRejection::DraftArtifactMismatch
        );
        assert!(scheduler.reservations().is_empty());
    }

    #[test]
    fn missing_target_tokenizer_is_rejected_before_any_reservation() {
        let scheduler = AdmissionScheduler::new();
        let hardware = hardware(2048 * MIB, 32 * 1024 * MIB);
        let available = scheduler.available(&hardware);
        let identity = tokenizer_identity("tokens", Some("special"));
        let mut input = claim_input(&identity);
        input.target.artifact_tokenizer = None;
        input.speculative = Some(speculative(&identity, &identity));
        assert_eq!(
            claim_for(&input, &available).unwrap_err(),
            ClaimRejection::TokenizerIdentityMissing
        );
        assert!(scheduler.reservations().is_empty());
    }

    #[test]
    fn tokenizer_mismatch_preserves_the_inner_reason() {
        let scheduler = AdmissionScheduler::new();
        let hardware = hardware(2048 * MIB, 32 * 1024 * MIB);
        let available = scheduler.available(&hardware);
        let identity = tokenizer_identity("tokens", Some("special"));
        let other = tokenizer_identity("other", Some("special"));
        let mut input = claim_input(&identity);
        input.speculative = Some(speculative(&identity, &other));
        let rejection = claim_for(&input, &available).unwrap_err();
        assert_eq!(
            rejection,
            ClaimRejection::TokenizerIncompatible(
                DraftIncompatibilityReason::TokenizerHashMismatch
            )
        );
        assert_eq!(rejection.reason(), "tokenizer_incompatible");
        assert_eq!(rejection.detail().as_deref(), Some("tokenizer_hash_mismatch"));
        assert!(scheduler.reservations().is_empty());
    }

    #[test]
    fn legacy_tokenizer_hash_is_rejected_without_a_reservation() {
        let scheduler = AdmissionScheduler::new();
        let hardware = hardware(2048 * MIB, 32 * 1024 * MIB);
        let available = scheduler.available(&hardware);
        let mut artifact = tokenizer_identity("tokens", Some("special"));
        artifact.tokenizer_hash = "plainhex".into();
        let draft = tokenizer_identity("tokens", Some("special"));
        let mut input = claim_input(&artifact);
        input.speculative = Some(speculative(&artifact, &draft));
        assert_eq!(
            claim_for(&input, &available).unwrap_err(),
            ClaimRejection::TokenizerIncompatible(
                DraftIncompatibilityReason::TokenizerHashVersionUnsupported
            )
        );
        assert!(scheduler.reservations().is_empty());
    }

    #[test]
    fn missing_model_mirror_uses_the_artifact_identity() {
        let scheduler = AdmissionScheduler::new();
        let hardware = hardware(2048 * MIB, 32 * 1024 * MIB);
        let available = scheduler.available(&hardware);
        let artifact = tokenizer_identity("tokens", Some("special"));
        let mut input = claim_input(&artifact);
        input.target.model_tokenizer = None;
        input.speculative = Some(speculative(&artifact, &artifact));
        let decision = claim_for(&input, &available).unwrap();
        assert!(decision.warnings.contains(&TokenizerWarning::IdentityDrift));
    }

    #[test]
    fn draft_out_of_memory_is_rejected_without_a_reservation() {
        let scheduler = AdmissionScheduler::new();
        // The target claim is 773 MiB and this pool gives a 960 MiB budget
        // after the one-GiB headroom floor, so the target fits and the
        // 512 MiB draft does not.
        let hardware = hardware(1984 * MIB, 32 * 1024 * MIB);
        let available = scheduler.available(&hardware);
        let identity = tokenizer_identity("tokens", Some("special"));
        let mut input = claim_input(&identity);
        let mut spec = speculative(&identity, &identity);
        spec.draft_weights_bytes = 512 * MIB;
        input.speculative = Some(spec);
        assert_eq!(
            claim_for(&input, &available).unwrap_err(),
            ClaimRejection::DraftOutOfMemory
        );
        assert!(scheduler.reservations().is_empty());
    }

    #[test]
    fn artifact_tokenizer_wins_over_the_model_mirror() {
        let scheduler = AdmissionScheduler::new();
        let hardware = hardware(2048 * MIB, 32 * 1024 * MIB);
        let available = scheduler.available(&hardware);
        let artifact = tokenizer_identity("tokens", Some("special"));
        let mirror = tokenizer_identity("mirror", Some("special"));
        let mut input = claim_input(&artifact);
        input.target.model_tokenizer = Some(mirror);
        input.speculative = Some(speculative(&artifact, &artifact));
        let decision = claim_for(&input, &available).unwrap();
        assert!(decision.warnings.contains(&TokenizerWarning::IdentityDrift));

        let changed = tokenizer_identity("changed", Some("special"));
        let mut input = claim_input(&artifact);
        input.target.artifact_tokenizer = Some(changed);
        input.speculative = Some(speculative(&artifact, &artifact));
        assert!(matches!(
            claim_for(&input, &available),
            Err(ClaimRejection::TokenizerIncompatible(_))
        ));
    }

    #[test]
    fn draft_and_streaming_claims_stay_outside_expert_cache_bytes() {
        let scheduler = AdmissionScheduler::new();
        let hardware = hardware(2048 * MIB, 32 * 1024 * MIB);
        let available = scheduler.available(&hardware);
        let identity = tokenizer_identity("tokens", Some("special"));
        let mut input = claim_input(&identity);
        input.speculative = Some(speculative(&identity, &identity));
        input.streaming = Some(StreamingClaim {
            ssd_stream: true,
            slot: StreamSlot::Single,
        });
        let decision = claim_for(&input, &available).unwrap();
        assert_eq!(decision.claim.target.expert_cache_bytes, 0);
        let draft = decision.claim.draft.unwrap();
        assert_eq!(draft.vram_bytes, 2 * MIB + 256 * 1024);
        assert_eq!(draft.kv_cache_bytes, 256 * 1024);
        assert_eq!(
            decision.claim.vram_bytes(),
            target_claim(4 * MIB, MIB, 32, 32, 256 * MIB).vram_bytes + draft.vram_bytes
        );
    }

    #[test]
    fn admission_accounts_for_the_draft_claim() {
        let scheduler = AdmissionScheduler::new();
        let hardware = hardware(2048 * MIB, 32 * 1024 * MIB);
        let mut plan = scheduler
            .plan(&request(4 * MIB, MIB, 8192), &hardware)
            .unwrap();
        plan.draft_claim = Some(DraftClaim {
            vram_bytes: 128 * MIB,
            ram_bytes: 0,
            kv_cache_bytes: 0,
        });
        let before = scheduler.available(&hardware).vram_bytes;
        let required = plan.total_vram_bytes();
        let reservation = scheduler.admit(plan, &hardware).unwrap();
        assert_eq!(
            scheduler.available(&hardware).vram_bytes,
            before - required
        );
        scheduler.release(&reservation.id);
        assert_eq!(scheduler.available(&hardware).vram_bytes, before);
    }
}
