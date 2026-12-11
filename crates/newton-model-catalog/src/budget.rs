//! Size cap for the catalog store. Over-budget inserts are refused with a
//! typed error. Nothing is evicted automatically.

use std::fmt;

use crate::types::CatalogEntry;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BudgetErrorKind {
    OverBudget,
    LogicalModelMismatch,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BudgetError {
    pub kind: BudgetErrorKind,
    pub needed_bytes: u64,
    pub free_bytes: u64,
    pub cap_bytes: u64,
    /// What the user could remove to make room. A hint only.
    pub suggested_eviction: Option<String>,
}

impl BudgetError {
    pub fn over_budget(needed: u64, free: u64, cap: u64, entry: &CatalogEntry) -> Self {
        let overflow = needed.saturating_sub(free);
        Self {
            kind: BudgetErrorKind::OverBudget,
            needed_bytes: needed,
            free_bytes: free,
            cap_bytes: cap,
            suggested_eviction: Some(format!(
                "evict '{}' to free space, or raise the cap by {} bytes",
                entry.logical_model, overflow
            )),
        }
    }

    pub fn slot_not_found(logical_model: &str) -> Self {
        Self {
            kind: BudgetErrorKind::LogicalModelMismatch,
            needed_bytes: 0,
            free_bytes: 0,
            cap_bytes: 0,
            suggested_eviction: Some(format!("no catalog entry for '{logical_model}'")),
        }
    }

    pub fn logical_model_mismatch(old: &CatalogEntry, new: &CatalogEntry) -> Self {
        Self {
            kind: BudgetErrorKind::LogicalModelMismatch,
            needed_bytes: new.added_bytes(),
            free_bytes: 0,
            cap_bytes: 0,
            suggested_eviction: Some(format!(
                "'{}' cannot replace '{}': different logical model",
                new.logical_model, old.logical_model
            )),
        }
    }
}

impl fmt::Display for BudgetError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.kind {
            BudgetErrorKind::OverBudget => write!(
                f,
                "catalog is full: need {} bytes, {} free of {}",
                self.needed_bytes, self.free_bytes, self.cap_bytes
            ),
            BudgetErrorKind::LogicalModelMismatch => {
                write!(f, "replace refused: {} <= {}", self.needed_bytes, self.free_bytes)
            }
        }
    }
}

impl std::error::Error for BudgetError {}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StoreBudget {
    pub cap_bytes: u64,
    pub used_bytes: u64,
}

impl StoreBudget {
    pub fn new(cap_bytes: u64) -> Self {
        Self {
            cap_bytes,
            used_bytes: 0,
        }
    }

    pub fn with_usage(cap_bytes: u64, used_bytes: u64) -> Self {
        Self {
            cap_bytes,
            used_bytes,
        }
    }

    pub fn free_bytes(&self) -> u64 {
        self.cap_bytes.saturating_sub(self.used_bytes)
    }

    /// Check only. The caller decides if an eviction happens.
    pub fn can_add(&self, entry: &CatalogEntry) -> Result<(), BudgetError> {
        let needed = entry.added_bytes();
        if needed <= self.free_bytes() {
            Ok(())
        } else {
            Err(BudgetError::over_budget(
                needed,
                self.free_bytes(),
                self.cap_bytes,
                entry,
            ))
        }
    }

    /// One slot, new revision. The old revision is recorded, not kept.
    pub fn replace_in_slot(
        &self,
        old: &CatalogEntry,
        new: &CatalogEntry,
    ) -> Result<CatalogEntry, BudgetError> {
        if old.logical_model != new.logical_model {
            return Err(BudgetError::logical_model_mismatch(old, new));
        }
        let mut replaced = new.clone();
        replaced.superseded_revision = Some(old.revision.clone());
        Ok(replaced)
    }

    pub(crate) fn add_used(&mut self, bytes: u64) {
        self.used_bytes = self.used_bytes.saturating_add(bytes);
    }

    pub(crate) fn remove_used(&mut self, bytes: u64) {
        self.used_bytes = self.used_bytes.saturating_sub(bytes);
    }
}
