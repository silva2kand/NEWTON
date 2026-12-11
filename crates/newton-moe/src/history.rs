use std::collections::HashMap;
use std::sync::Mutex;

use crate::types::ExpertRank;

/// Per-artifact, per-layer, per-expert routing history.
///
/// The artifact hash is part of every key. Switching to another quantization or
/// an abliterated variant starts with its own history.
pub trait ExpertHistory: Send + Sync {
    fn record_route(&self, artifact_sha256: &str, layer: u32, experts: &[u32], now_unix: u64);

    fn top_experts(
        &self,
        artifact_sha256: &str,
        layer: u32,
        limit: usize,
        now_unix: u64,
    ) -> Vec<ExpertRank>;

    fn total_hits(&self, artifact_sha256: &str) -> u64;
}

#[derive(Debug, Clone, Default)]
struct Stat {
    hits: u64,
    last_used: u64,
}

/// Mock history for tests and early autotune work. It is process-local and
/// deliberately simple; the persistent store comes with the registry work.
pub struct InMemoryExpertHistory {
    half_life_secs: u64,
    /// Entries older than this are dropped when a new route arrives. This
    /// bounds memory; reads also decay scores.
    ttl_secs: u64,
    /// Hard cap for one artifact. When full, the oldest entry is evicted.
    max_entries_per_artifact: usize,
    stats: Mutex<HashMap<(String, u32, u32), Stat>>,
}

impl Default for InMemoryExpertHistory {
    fn default() -> Self {
        Self::new(3600)
    }
}

impl InMemoryExpertHistory {
    pub fn new(half_life_secs: u64) -> Self {
        Self::with_limits(half_life_secs, 24 * 3600, 100_000)
    }

    pub fn with_limits(
        half_life_secs: u64,
        ttl_secs: u64,
        max_entries_per_artifact: usize,
    ) -> Self {
        Self {
            half_life_secs: half_life_secs.max(1),
            ttl_secs: ttl_secs.max(1),
            max_entries_per_artifact: max_entries_per_artifact.max(1),
            stats: Mutex::new(HashMap::new()),
        }
    }

    pub fn len(&self) -> usize {
        self.stats.lock().map(|stats| stats.len()).unwrap_or(0)
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Drop expired entries for one artifact on every write.
    fn prune_expired(
        &self,
        stats: &mut HashMap<(String, u32, u32), Stat>,
        artifact: &str,
        now: u64,
    ) {
        stats.retain(|(key_artifact, _, _), stat| {
            key_artifact != artifact || now.saturating_sub(stat.last_used) <= self.ttl_secs
        });
    }

    /// Make room for one new key. The oldest entry for the artifact goes first.
    fn make_room(&self, stats: &mut HashMap<(String, u32, u32), Stat>, artifact: &str) {
        loop {
            let count = stats
                .keys()
                .filter(|(key_artifact, _, _)| key_artifact == artifact)
                .count();
            if count < self.max_entries_per_artifact {
                break;
            }
            let oldest = stats
                .iter()
                .filter(|((key_artifact, _, _), _)| key_artifact == artifact)
                .min_by_key(|(_, stat)| stat.last_used)
                .map(|(key, _)| key.clone());
            let Some(oldest) = oldest else {
                break;
            };
            stats.remove(&oldest);
        }
    }

    fn score(&self, stat: &Stat, now_unix: u64) -> f64 {
        let age = now_unix.saturating_sub(stat.last_used) as f64;
        let factor = 0.5f64.powf(age / self.half_life_secs as f64);
        stat.hits as f64 * factor
    }
}

impl ExpertHistory for InMemoryExpertHistory {
    fn record_route(&self, artifact_sha256: &str, layer: u32, experts: &[u32], now_unix: u64) {
        let Ok(mut stats) = self.stats.lock() else {
            return;
        };
        self.prune_expired(&mut stats, artifact_sha256, now_unix);
        for expert in experts {
            let key = (artifact_sha256.to_string(), layer, *expert);
            if !stats.contains_key(&key) {
                self.make_room(&mut stats, artifact_sha256);
            }
            let stat = stats.entry(key).or_default();
            stat.hits = stat.hits.saturating_add(1);
            stat.last_used = stat.last_used.max(now_unix);
        }
    }

    fn top_experts(
        &self,
        artifact_sha256: &str,
        layer: u32,
        limit: usize,
        now_unix: u64,
    ) -> Vec<ExpertRank> {
        if limit == 0 {
            return Vec::new();
        }
        let Ok(stats) = self.stats.lock() else {
            return Vec::new();
        };
        let mut ranks: Vec<ExpertRank> = stats
            .iter()
            .filter(|((artifact, stat_layer, _), _)| {
                artifact == artifact_sha256 && *stat_layer == layer
            })
            .map(|((_, _, expert), stat)| ExpertRank {
                layer,
                expert: *expert,
                score: self.score(stat, now_unix),
            })
            .filter(|rank| rank.score > 0.0)
            .collect();
        ranks.sort_by(|left, right| {
            right
                .score
                .partial_cmp(&left.score)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        ranks.truncate(limit);
        ranks
    }

    fn total_hits(&self, artifact_sha256: &str) -> u64 {
        let Ok(stats) = self.stats.lock() else {
            return 0;
        };
        stats
            .iter()
            .filter(|((artifact, _, _), _)| artifact == artifact_sha256)
            .map(|(_, stat)| stat.hits)
            .fold(0u64, u64::saturating_add)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn history_decays_with_time() {
        let history = InMemoryExpertHistory::new(100);
        history.record_route("hash", 0, &[1, 2], 1_000);
        let fresh = history.top_experts("hash", 0, 1, 1_000);
        let old = history.top_experts("hash", 0, 1, 2_000);
        assert_eq!(fresh.len(), 1);
        assert_eq!(old.len(), 1);
        assert!(fresh[0].score > old[0].score);
    }

    #[test]
    fn history_is_partitioned_by_artifact() {
        let history = InMemoryExpertHistory::new(3600);
        history.record_route("a", 0, &[1], 10);
        assert_eq!(history.total_hits("a"), 1);
        assert_eq!(history.total_hits("b"), 0);
        assert!(history.top_experts("b", 0, 1, 10).is_empty());
    }

    #[test]
    fn ttl_is_applied_on_write() {
        let history = InMemoryExpertHistory::with_limits(3600, 100, 10);
        history.record_route("a", 0, &[1], 1_000);
        assert_eq!(history.len(), 1);
        history.record_route("a", 0, &[2], 1_101);
        assert_eq!(history.len(), 1, "the old route must expire on write");
        assert_eq!(history.total_hits("a"), 1);
    }

    #[test]
    fn entry_cap_evicts_the_oldest_route() {
        let history = InMemoryExpertHistory::with_limits(3600, 10_000, 2);
        history.record_route("a", 0, &[1], 100);
        history.record_route("a", 0, &[2], 200);
        history.record_route("a", 0, &[3], 300);
        assert_eq!(history.len(), 2);
        assert_eq!(history.total_hits("a"), 2);
    }
}
