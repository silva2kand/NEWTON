use std::collections::HashMap;

use newton_core::{
    available_with_released, CombinedClaim, HardwareSnapshot, KvOffload, PlacementPlan,
    Reservation, ReservationSummary, ResourceClaim, ScheduleError,
};

const MIB: u64 = 1024 * 1024;

/// Headroom the scheduler keeps free on top of a plan. On WDDM this is the
/// only thing between "fits on paper" and "silently spills into shared
/// system memory", so it is real, never zero: ten percent of the card or
/// one GiB, whichever is larger. `NEWTON_VRAM_HEADROOM_BYTES` overrides it.
pub fn vram_headroom(hardware: &HardwareSnapshot) -> u64 {
    let override_bytes = std::env::var("NEWTON_VRAM_HEADROOM_BYTES")
        .ok()
        .and_then(|raw| raw.trim().parse::<u64>().ok());
    vram_headroom_with_override(hardware, override_bytes)
}

pub fn vram_headroom_with_override(
    hardware: &HardwareSnapshot,
    override_bytes: Option<u64>,
) -> u64 {
    if let Some(bytes) = override_bytes {
        return bytes;
    }
    const GIB: u64 = 1024 * MIB;
    (hardware.vram_total / 10).max(GIB)
}

pub fn vram_budget(hardware: &HardwareSnapshot) -> u64 {
    hardware
        .vram_free
        .saturating_sub(vram_headroom(hardware))
}

/// How much of available RAM the scheduler will promise. The rest is left for
/// the OS, the desktop shell and the backend process.
pub fn ram_budget(hardware: &HardwareSnapshot) -> u64 {
    let base = if hardware.ram_available > 0 {
        hardware.ram_available
    } else {
        hardware.ram_total
    };
    base.saturating_mul(85) / 100
}

/// Tracks what Newton has promised. It is deliberately a ledger, not a
/// physical allocator: the backend owns real placement.
#[derive(Default)]
pub struct MemoryLedger {
    reservations: HashMap<String, Reservation>,
}

impl MemoryLedger {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn claimed_vram(&self) -> u64 {
        self.reservations
            .values()
            .map(|reservation| reservation.plan.total_vram_bytes())
            .sum()
    }

    pub fn claimed_ram(&self) -> u64 {
        self.reservations
            .values()
            .map(|reservation| reservation.plan.total_ram_bytes())
            .sum()
    }

    pub fn available(&self, hardware: &HardwareSnapshot) -> ResourceClaim {
        ResourceClaim {
            vram_bytes: vram_budget(hardware).saturating_sub(self.claimed_vram()),
            ram_bytes: ram_budget(hardware).saturating_sub(self.claimed_ram()),
            expert_cache_bytes: 0,
        }
    }

    /// Available bytes when one reservation is treated as already released.
    /// A swap uses this so the old model does not block its own replacement.
    pub fn available_excluding(
        &self,
        hardware: &HardwareSnapshot,
        exclude: &str,
    ) -> ResourceClaim {
        let available = self.available(hardware);
        let old = self.reservations.get(exclude).map(|reservation| CombinedClaim {
            target: reservation.plan.claim,
            draft: reservation.plan.draft_claim,
            streaming: reservation.plan.streaming_claim,
        });
        match old {
            Some(old) => available_with_released(&available, &old),
            None => available,
        }
    }

    /// Add enforceable expert-cache bytes to one reservation. The check and
    /// the update happen under the ledger lock, so two loads cannot spend the
    /// same headroom.
    pub fn reserve_expert_cache(
        &mut self,
        reservation_id: &str,
        bytes: u64,
        hardware: &HardwareSnapshot,
    ) -> Result<ResourceClaim, ScheduleError> {
        if bytes == 0 {
            return self
                .reservations
                .get(reservation_id)
                .map(|reservation| reservation.plan.claim)
                .ok_or_else(|| {
                    ScheduleError::Internal(format!("reservation '{reservation_id}' is gone"))
                });
        }
        let available = self.available(hardware).vram_bytes;
        let reservation = self
            .reservations
            .get_mut(reservation_id)
            .ok_or_else(|| {
                ScheduleError::Internal(format!("reservation '{reservation_id}' is gone"))
            })?;
        if reservation.plan.claim.expert_cache_bytes > 0 {
            return Err(ScheduleError::InvalidPlacement(
                "the reservation already holds an expert cache".into(),
            ));
        }
        if bytes > available {
            return Err(ScheduleError::InsufficientVram {
                required: bytes,
                available,
            });
        }
        reservation.plan.claim.vram_bytes = reservation
            .plan
            .claim
            .vram_bytes
            .saturating_add(bytes);
        reservation.plan.claim.expert_cache_bytes = bytes;
        Ok(reservation.plan.claim)
    }

    /// Reject plans that break the memory policy.
    pub fn validate(&self, plan: &PlacementPlan) -> Result<(), ScheduleError> {
        if plan.kv_on_ssd_bytes > 0 {
            return Err(ScheduleError::InvalidPlacement(
                "an active KV cache cannot live on SSD; use VRAM or RAM".into(),
            ));
        }
        if plan.gpu_layers > plan.total_layers {
            return Err(ScheduleError::InvalidPlacement(format!(
                "plan offloads {} layers but the model has {}",
                plan.gpu_layers, plan.total_layers
            )));
        }
        if plan.claim.vram_bytes == 0 && plan.claim.ram_bytes == 0 {
            return Err(ScheduleError::InvalidPlacement(
                "plan reserves no memory".into(),
            ));
        }
        if plan.claim.expert_cache_bytes > plan.claim.vram_bytes {
            return Err(ScheduleError::InvalidPlacement(
                "expert-cache bytes exceed the total VRAM claim".into(),
            ));
        }
        if plan.kv_host_bytes > plan.kv_cache_bytes {
            return Err(ScheduleError::InvalidPlacement(
                "host KV bytes exceed the plan's KV cache".into(),
            ));
        }
        if plan.kv_host_bytes > 0 && plan.kv_offload != Some(KvOffload::Auto) {
            return Err(ScheduleError::InvalidPlacement(
                "host KV bytes require kv_offload auto".into(),
            ));
        }
        if plan.claim.vram_bytes > plan.claim.vram_bytes.saturating_add(plan.claim.ram_bytes) {
            return Err(ScheduleError::Internal(
                "resource claim overflowed".into(),
            ));
        }
        Ok(())
    }

    pub fn insert(&mut self, reservation: Reservation) {
        self.reservations
            .insert(reservation.id.clone(), reservation);
    }

    pub fn remove(&mut self, reservation_id: &str) -> Option<Reservation> {
        self.reservations.remove(reservation_id)
    }

    pub fn get(&self, reservation_id: &str) -> Option<&Reservation> {
        self.reservations.get(reservation_id)
    }

    pub fn list(&self) -> Vec<ReservationSummary> {
        self.reservations
            .values()
            .map(ReservationSummary::from)
            .collect()
    }

    pub fn free_bytes(hardware: &HardwareSnapshot) -> ResourceClaim {
        ResourceClaim {
            vram_bytes: vram_budget(hardware),
            ram_bytes: ram_budget(hardware),
            expert_cache_bytes: 0,
        }
    }

    pub fn headroom(&self, hardware: &HardwareSnapshot) -> ResourceClaim {
        self.available(hardware)
    }

    pub fn is_empty(&self) -> bool {
        self.reservations.is_empty()
    }

    pub fn len(&self) -> usize {
        self.reservations.len()
    }

    pub fn sanity_bytes(value: u64) -> u64 {
        value / MIB * MIB
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use newton_core::{KvCacheType, ResourceClaim};

    #[test]
    fn budgets_keep_headroom() {
        let hardware = HardwareSnapshot {
            ram_total: 64 * 1024 * MIB,
            ram_available: 32 * 1024 * MIB,
            vram_free: 10 * 1024 * MIB,
            ..Default::default()
        };
        // Headroom is ten percent of the card or one GiB, whichever is
        // larger: 1.6 GiB on a 16 GiB card, never zero.
        let card = HardwareSnapshot {
            vram_total: 16 * 1024 * MIB,
            vram_free: 10 * 1024 * MIB,
            ..Default::default()
        };
        assert_eq!(vram_headroom(&card), 16 * 1024 * MIB / 10);
        assert_eq!(vram_budget(&card), 10 * 1024 * MIB - 16 * 1024 * MIB / 10);

        // A tiny card still keeps at least one GiB.
        let tiny = HardwareSnapshot {
            vram_total: 2 * 1024 * MIB,
            vram_free: 2 * 1024 * MIB,
            ..Default::default()
        };
        assert_eq!(vram_headroom(&tiny), 1024 * MIB);

        // The override wins over the rule, and zero is honored: the caller
        // owns the spill risk then.
        assert_eq!(
            vram_headroom_with_override(&card, Some(512 * MIB)),
            512 * MIB
        );
        assert_eq!(vram_headroom_with_override(&card, Some(0)), 0);

        assert_eq!(ram_budget(&hardware), 32 * 1024 * MIB * 85 / 100);
    }

    #[test]
    fn available_excluding_returns_the_whole_replaced_claim() {
        let hardware = HardwareSnapshot {
            ram_total: 64 * 1024 * MIB,
            ram_available: 32 * 1024 * MIB,
            vram_free: 10 * 1024 * MIB,
            ..Default::default()
        };
        let mut ledger = MemoryLedger::new();
        let before = ledger.available(&hardware);
        let plan = PlacementPlan {
            backend: "test".into(),
            model_id: 1,
            variant_id: None,
            profile_id: None,
            gpu_layers: 1,
            total_layers: 1,
            context_tokens: 512,
            threads: 4,
            mmap: true,
            managed_memory: false,
            speculative_decoding: true,
            kv_cache_bytes: 0,
            kv_on_ssd_bytes: 0,
            claim: ResourceClaim {
                vram_bytes: 100 * MIB,
                ram_bytes: 200 * MIB,
                expert_cache_bytes: 50 * MIB,
            },
            draft_claim: Some(newton_core::DraftClaim {
                vram_bytes: 300 * MIB,
                ram_bytes: 40 * MIB,
                kv_cache_bytes: 100 * MIB,
            }),
            streaming_claim: Some(newton_core::StreamingClaim {
                ssd_stream: true,
                slot: newton_core::StreamSlot::Single,
            }),
            expert_routing: None,
            kv_offload: None,
            kv_cache_type: KvCacheType::F16,
            kv_host_bytes: 0,
            warnings: Vec::new(),
        };
        ledger.insert(Reservation {
            id: "res-old".into(),
            plan,
            created_at: 0,
        });
        let after = ledger.available_excluding(&hardware, "res-old");
        assert_eq!(after.vram_bytes, before.vram_bytes);
        assert_eq!(after.ram_bytes, before.ram_bytes);
        assert_eq!(after.expert_cache_bytes, 50 * MIB);
    }

    #[test]
    fn rejects_kv_on_ssd() {
        let plan = PlacementPlan {
            backend: "test".into(),
            model_id: 1,
            variant_id: None,
            profile_id: None,
            gpu_layers: 0,
            total_layers: 1,
            context_tokens: 512,
            threads: 4,
            mmap: true,
            managed_memory: false,
            speculative_decoding: false,
            kv_cache_bytes: 1024,
            kv_on_ssd_bytes: 1024,
            claim: ResourceClaim {
                vram_bytes: 0,
                ram_bytes: 2048,
                expert_cache_bytes: 0,
            },
            draft_claim: None,
            streaming_claim: None,
            expert_routing: None,
            kv_offload: None,
            kv_cache_type: KvCacheType::F16,
            kv_host_bytes: 0,
            warnings: vec![],
        };
        let ledger = MemoryLedger::new();
        assert!(matches!(
            ledger.validate(&plan),
            Err(ScheduleError::InvalidPlacement(_))
        ));
    }

    #[test]
    fn host_kv_bytes_require_kv_offload_auto_and_fit_the_cache() {
        let ledger = MemoryLedger::new();
        let plan = PlacementPlan {
            backend: "test".into(),
            model_id: 1,
            variant_id: None,
            profile_id: None,
            gpu_layers: 0,
            total_layers: 1,
            context_tokens: 512,
            threads: 4,
            mmap: true,
            managed_memory: false,
            speculative_decoding: false,
            kv_cache_bytes: 100 * MIB,
            kv_host_bytes: 40 * MIB,
            kv_on_ssd_bytes: 0,
            claim: ResourceClaim {
                vram_bytes: 0,
                ram_bytes: 200 * MIB,
                expert_cache_bytes: 0,
            },
            draft_claim: None,
            streaming_claim: None,
            expert_routing: None,
            kv_offload: Some(KvOffload::Auto),
            kv_cache_type: KvCacheType::F16,
            warnings: vec![],
        };
        assert_eq!(plan.kv_vram_bytes(), 60 * MIB);
        ledger.validate(&plan).unwrap();

        // The split can never exceed the cache it splits.
        let mut oversized = plan.clone();
        oversized.kv_host_bytes = 200 * MIB;
        assert!(matches!(
            ledger.validate(&oversized),
            Err(ScheduleError::InvalidPlacement(_))
        ));

        // Host KV without the offload request is a placement error, not a
        // quiet reinterpretation.
        let mut unrequested = plan.clone();
        unrequested.kv_offload = None;
        assert!(matches!(
            ledger.validate(&unrequested),
            Err(ScheduleError::InvalidPlacement(_))
        ));
    }
}
