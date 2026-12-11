//! In-memory catalog. One row per logical model. No models table, no import,
//! no load: this store only knows metadata.

use std::path::{Path, PathBuf};

use crate::budget::{BudgetError, StoreBudget};
use crate::types::{CatalogEntry, DiscoveryRun};

pub const BLOBS_DIR: &str = "catalog/blobs";

#[derive(Debug, Clone)]
pub struct CatalogStore {
    entries: Vec<CatalogEntry>,
    budget: StoreBudget,
    last_run: Option<DiscoveryRun>,
}

impl CatalogStore {
    pub fn new(cap_bytes: u64) -> Self {
        Self {
            entries: Vec::new(),
            budget: StoreBudget::new(cap_bytes),
            last_run: None,
        }
    }

    pub fn with_budget(budget: StoreBudget) -> Self {
        Self {
            entries: Vec::new(),
            budget,
            last_run: None,
        }
    }

    pub fn budget(&self) -> StoreBudget {
        self.budget
    }

    pub fn list(&self) -> &[CatalogEntry] {
        &self.entries
    }

    /// Store the last discovery run. Only the last run is needed, for the
    /// resume cursor and the summary in the UI.
    pub fn record_run(&mut self, run: DiscoveryRun) {
        self.last_run = Some(run);
    }

    pub fn last_run(&self) -> Option<&DiscoveryRun> {
        self.last_run.as_ref()
    }

    pub fn get(&self, catalog_id: &str) -> Option<&CatalogEntry> {
        self.entries
            .iter()
            .find(|entry| entry.catalog_id == catalog_id)
    }

    /// Add one entry. Over-budget adds are refused and change nothing.
    pub fn add(&mut self, entry: CatalogEntry) -> Result<(), BudgetError> {
        self.budget.can_add(&entry)?;
        self.budget.add_used(entry.added_bytes());
        self.entries.push(entry);
        Ok(())
    }

    /// Replace the entry with the same `catalog_id`, or add it.
    pub fn upsert(&mut self, entry: CatalogEntry) -> Result<CatalogEntry, BudgetError> {
        let existing = self
            .entries
            .iter()
            .position(|current| current.catalog_id == entry.catalog_id);
        match existing {
            Some(index) => {
                let old = self.entries[index].clone();
                let replaced = self.budget.replace_in_slot(&old, &entry)?;
                self.budget.remove_used(old.added_bytes());
                self.budget.add_used(replaced.added_bytes());
                self.entries[index] = replaced.clone();
                Ok(replaced)
            }
            None => {
                self.add(entry.clone())?;
                Ok(entry)
            }
        }
    }

    /// One slot per logical model: the new revision replaces the old one.
    pub fn replace_logical_model(
        &mut self,
        logical_model: &str,
        entry: CatalogEntry,
    ) -> Result<CatalogEntry, BudgetError> {
        let index = self
            .entries
            .iter()
            .position(|current| current.logical_model.eq_ignore_ascii_case(logical_model))
            .ok_or_else(|| BudgetError::slot_not_found(logical_model))?;
        let old = self.entries[index].clone();
        let replaced = self.budget.replace_in_slot(&old, &entry)?;
        self.budget.remove_used(old.added_bytes());
        self.budget.add_used(replaced.added_bytes());
        self.entries[index] = replaced.clone();
        Ok(replaced)
    }

    /// Record that an explicit import created a models row. It does not
    /// create the row itself.
    pub fn set_status(&mut self, catalog_id: &str, status: crate::types::StoreStatus) -> bool {
        match self
            .entries
            .iter_mut()
            .find(|entry| entry.catalog_id == catalog_id)
        {
            Some(entry) => {
                entry.store_status = status;
                true
            }
            None => false,
        }
    }

    pub fn remove(&mut self, catalog_id: &str) -> Option<CatalogEntry> {
        let index = self
            .entries
            .iter()
            .position(|entry| entry.catalog_id == catalog_id)?;
        let removed = self.entries.remove(index);
        self.budget.remove_used(removed.added_bytes());
        Some(removed)
    }

    /// Content-addressed path for a later download. Phase 1 writes nothing.
    pub fn blob_path(&self, sha256: &str) -> PathBuf {
        blob_path(sha256)
    }
}

pub fn blob_path(sha256: &str) -> PathBuf {
    Path::new(BLOBS_DIR).join(sha256)
}
