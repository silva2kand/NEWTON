//! Statistics-driven expert-cache budget tuning.
//!
//! The tuner consumes `BudgetObservation` only. It does not name or depend on
//! backend telemetry or resource-delta types. A separate builder in
//! `newton-moe` is the only conversion from backend output.

use std::collections::BTreeMap;

use newton_core::{MetricSource};
use newton_moe::{BudgetObservation, ExpertCacheBudget};

#[derive(Debug, Clone, PartialEq)]
pub struct AutotuneConfig {
    pub min_samples: u64,
    pub min_improvement_pct: f32,
    pub cooldown_observations: u64,
    pub max_consecutive_switches: u32,
    pub min_telemetry_confidence: f32,
    pub noise_threshold_pct: f32,
    pub min_percent: f32,
    pub max_percent: f32,
    pub step_percent: f32,
    pub prior_percent: f32,
    pub allow_synthetic: bool,
}

impl Default for AutotuneConfig {
    fn default() -> Self {
        Self {
            min_samples: 10,
            min_improvement_pct: 5.0,
            cooldown_observations: 20,
            max_consecutive_switches: 3,
            min_telemetry_confidence: 0.5,
            noise_threshold_pct: 3.0,
            min_percent: 5.0,
            max_percent: 40.0,
            step_percent: 5.0,
            prior_percent: 15.0,
            allow_synthetic: false,
        }
    }
}

impl AutotuneConfig {
    pub fn validate(&self) -> Result<(), &'static str> {
        let finite = [
            self.min_improvement_pct,
            self.min_telemetry_confidence,
            self.noise_threshold_pct,
            self.min_percent,
            self.max_percent,
            self.step_percent,
            self.prior_percent,
        ];
        if finite.iter().any(|value| !value.is_finite()) {
            return Err("autotune settings must be finite");
        }
        if self.min_percent < 0.0 || self.max_percent > 100.0 || self.min_percent >= self.max_percent
        {
            return Err("autotune range must satisfy 0 <= min < max <= 100");
        }
        if self.step_percent <= 0.0 {
            return Err("autotune step must be positive");
        }
        if self.min_samples == 0 {
            return Err("autotune needs at least one sample per budget");
        }
        if self.min_improvement_pct < 0.0 {
            return Err("minimum improvement must not be negative");
        }
        if !(0.0..=1.0).contains(&self.min_telemetry_confidence) {
            return Err("minimum telemetry confidence must be between 0 and 1");
        }
        if self.noise_threshold_pct < 0.0 {
            return Err("noise threshold must not be negative");
        }
        Ok(())
    }

    pub fn bounded_prior(&self) -> f32 {
        self.prior_percent
            .clamp(self.min_percent, self.max_percent)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AutotuneReason {
    KeptPrior,
    SwitchedUp,
    SwitchedDown,
    InsufficientSamples,
    NoisyData,
    OomRecovery,
    BudgetCeilingHit,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Evidence {
    pub metric: &'static str,
    pub delta_pct: f32,
    pub source: MetricSource,
    pub sample_count: u64,
    pub confidence: f32,
}

#[derive(Debug, Clone, PartialEq)]
pub struct BudgetDecision {
    pub previous_budget: ExpertCacheBudget,
    pub selected_budget: ExpertCacheBudget,
    pub reason: AutotuneReason,
    pub evidence: Vec<Evidence>,
    pub observations_consumed: u64,
}

pub struct AutoTuner {
    config: AutotuneConfig,
    current_percent: f32,
    cooldown_remaining: u64,
    consecutive_switches: u32,
}

impl AutoTuner {
    pub fn new(config: AutotuneConfig) -> Self {
        Self {
            current_percent: config.bounded_prior(),
            config,
            cooldown_remaining: 0,
            consecutive_switches: 0,
        }
    }

    pub fn config(&self) -> &AutotuneConfig {
        &self.config
    }

    pub fn current_percent(&self) -> f32 {
        self.current_percent
    }

    pub fn decide(
        &mut self,
        observations: &[BudgetObservation],
        approved_vram_bytes: u64,
    ) -> BudgetDecision {
        self.decide_with_request(observations, approved_vram_bytes, None)
    }

    pub fn decide_with_request(
        &mut self,
        observations: &[BudgetObservation],
        approved_vram_bytes: u64,
        requested_percent: Option<f32>,
    ) -> BudgetDecision {
        let consumed = observations.len() as u64;
        if let Err(reason) = self.config.validate() {
            return self.keep(
                AutotuneReason::KeptPrior,
                evidence(reason, 0.0, 0, 0.0),
                consumed,
                approved_vram_bytes,
            );
        }
        if approved_vram_bytes == 0 {
            return self.keep(
                AutotuneReason::KeptPrior,
                evidence("approved_vram_bytes", 0.0, 0, 0.0),
                consumed,
                approved_vram_bytes,
            );
        }
        if let Some(requested) = requested_percent {
            if requested > self.config.max_percent {
                let previous = self.current_percent;
                let selected = self.config.max_percent;
                self.current_percent = selected;
                self.cooldown_remaining = self.config.cooldown_observations;
                return BudgetDecision {
                    previous_budget: budget(previous, approved_vram_bytes),
                    selected_budget: budget(selected, approved_vram_bytes),
                    reason: AutotuneReason::BudgetCeilingHit,
                    evidence: vec![evidence(
                        "requested_budget_pct",
                        selected - requested,
                        0,
                        0.0,
                    )],
                    observations_consumed: consumed,
                };
            }
        }

        let mut skipped_synthetic = 0usize;
        let mut skipped_low_confidence = 0usize;
        let mut groups: BTreeMap<i32, Vec<&BudgetObservation>> = BTreeMap::new();
        for observation in observations {
            if observation.telemetry_confidence < self.config.min_telemetry_confidence {
                skipped_low_confidence += 1;
                continue;
            }
            if !usable(observation, &self.config) {
                skipped_synthetic += 1;
                continue;
            }
            if !observation.budget_percent.is_finite()
                || observation.budget_percent < self.config.min_percent
                || observation.budget_percent > self.config.max_percent
            {
                continue;
            }
            let key = budget_key(observation.budget_percent, &self.config);
            groups.entry(key).or_default().push(observation);
        }

        let mut scored: Vec<Group> = groups
            .into_values()
            .filter(|rows| rows.len() as u64 >= self.config.min_samples)
            .map(|rows| group_average(&rows, &self.config))
            .collect();
        if scored.is_empty() {
            let detail = if skipped_synthetic > 0 {
                "synthetic or estimated decision metrics were rejected"
            } else if skipped_low_confidence > 0 {
                "telemetry confidence was below the threshold"
            } else {
                "no budget has enough usable samples"
            };
            return self.keep(
                AutotuneReason::InsufficientSamples,
                evidence(detail, 0.0, skipped_synthetic as u64, 0.0),
                consumed,
                approved_vram_bytes,
            );
        }
        score_groups(&mut scored);

        let current_key = budget_key(self.current_percent, &self.config);
        let Some(baseline) = scored
            .iter()
            .find(|group| group.key == current_key)
            .cloned()
        else {
            return self.keep(
                AutotuneReason::KeptPrior,
                evidence(
                    "current_budget_has_no_trial",
                    0.0,
                    consumed,
                    average_confidence(observations),
                ),
                consumed,
                approved_vram_bytes,
            );
        };

        // OOM recovery overrides cooldown and normal scoring. It is the only
        // path that may act under duress.
        if baseline.oom_events > 0.0 {
            let fallback = scored
                .iter()
                .filter(|group| group.percent < baseline.percent && group.oom_events == 0.0)
                .max_by(|left, right| {
                    left.percent
                        .partial_cmp(&right.percent)
                        .unwrap_or(std::cmp::Ordering::Equal)
                })
                .or_else(|| scored.iter().min_by(|left, right| {
                    left.percent
                        .partial_cmp(&right.percent)
                        .unwrap_or(std::cmp::Ordering::Equal)
                }));
            if let Some(fallback) = fallback {
                if fallback.percent < baseline.percent {
                    let previous = self.current_percent;
                    self.current_percent = fallback.percent;
                    self.cooldown_remaining = self.config.cooldown_observations;
                    self.consecutive_switches = self.consecutive_switches.saturating_add(1);
                    return BudgetDecision {
                        previous_budget: budget(previous, approved_vram_bytes),
                        selected_budget: budget(fallback.percent, approved_vram_bytes),
                        reason: AutotuneReason::OomRecovery,
                        evidence: vec![
                            evidence_with_source(
                                "oom_events",
                                -100.0,
                                baseline.oom_source,
                                baseline.samples,
                                baseline.confidence,
                            ),
                            evidence_with_source(
                                "tok_per_s",
                                pct_change(baseline.tokens_per_second, fallback.tokens_per_second),
                                fallback.tokens_source,
                                fallback.samples,
                                fallback.confidence,
                            ),
                        ],
                        observations_consumed: consumed,
                    };
                }
            }
        }

        if self.cooldown_remaining > 0 {
            self.cooldown_remaining = self.cooldown_remaining.saturating_sub(consumed);
            return self.keep(
                AutotuneReason::KeptPrior,
                evidence(
                    "cooldown_observations",
                    0.0,
                    consumed,
                    baseline.confidence,
                ),
                consumed,
                approved_vram_bytes,
            );
        }
        if self.consecutive_switches >= self.config.max_consecutive_switches {
            self.consecutive_switches = 0;
            self.cooldown_remaining = self.config.cooldown_observations;
            return self.keep(
                AutotuneReason::KeptPrior,
                evidence(
                    "consecutive_switch_limit",
                    0.0,
                    consumed,
                    baseline.confidence,
                ),
                consumed,
                approved_vram_bytes,
            );
        }

        let best = scored
            .iter()
            .filter(|group| group.oom_events == 0.0)
            .max_by(|left, right| {
                left
                    .score
                    .partial_cmp(&right.score)
                    .unwrap_or(std::cmp::Ordering::Equal)
                    .then_with(|| {
                        right
                            .percent
                            .partial_cmp(&left.percent)
                            .unwrap_or(std::cmp::Ordering::Equal)
                    })
            })
            .or_else(|| scored.first())
            .cloned()
            .unwrap();

        if (best.percent - baseline.percent).abs() < f32::EPSILON {
            self.consecutive_switches = 0;
            return self.keep(
                AutotuneReason::KeptPrior,
                evidence_with_source(
                    "tok_per_s",
                    pct_change(baseline.tokens_per_second, best.tokens_per_second),
                    baseline.tokens_source,
                    baseline.samples,
                    baseline.confidence,
                ),
                consumed,
                approved_vram_bytes,
            );
        }

        let improvement = pct_change(baseline.tokens_per_second, best.tokens_per_second);
        let coefficient = if best.tokens_per_second > 0.0 {
            best.tokens_stdev / best.tokens_per_second * 100.0
        } else {
            0.0
        };
        if improvement < self.config.min_improvement_pct {
            self.consecutive_switches = 0;
            let reason = if coefficient > f64::from(self.config.noise_threshold_pct) {
                AutotuneReason::NoisyData
            } else {
                AutotuneReason::KeptPrior
            };
            return self.keep(
                reason,
                evidence_with_source(
                    "tok_per_s",
                    improvement,
                    best.tokens_source,
                    best.samples,
                    best.confidence,
                ),
                consumed,
                approved_vram_bytes,
            );
        }

        let previous = self.current_percent;
        self.current_percent = best.percent;
        self.cooldown_remaining = self.config.cooldown_observations;
        self.consecutive_switches = self.consecutive_switches.saturating_add(1);
        let direction = if best.percent > previous {
            AutotuneReason::SwitchedUp
        } else {
            AutotuneReason::SwitchedDown
        };
        BudgetDecision {
            previous_budget: budget(previous, approved_vram_bytes),
            selected_budget: budget(best.percent, approved_vram_bytes),
            reason: direction,
            evidence: vec![
                evidence_with_source(
                    "tok_per_s",
                    if direction == AutotuneReason::SwitchedUp {
                        improvement
                    } else {
                        pct_change(best.tokens_per_second, baseline.tokens_per_second)
                    },
                    best.tokens_source,
                    best.samples,
                    best.confidence,
                ),
                evidence_with_source(
                    "upload_bytes",
                    pct_change(best.upload_bytes, baseline.upload_bytes),
                    best.upload_source,
                    best.samples,
                    best.confidence,
                ),
                evidence_with_source(
                    "hit_rate",
                    pct_change(best.hit_rate, baseline.hit_rate),
                    best.hit_source,
                    best.samples,
                    best.confidence,
                ),
            ],
            observations_consumed: consumed,
        }
    }

    fn keep(
        &self,
        reason: AutotuneReason,
        evidence: Evidence,
        consumed: u64,
        approved_vram_bytes: u64,
    ) -> BudgetDecision {
        let current = budget(self.current_percent, approved_vram_bytes);
        BudgetDecision {
            previous_budget: current,
            selected_budget: current,
            reason,
            evidence: vec![evidence],
            observations_consumed: consumed,
        }
    }
}

fn budget(percent: f32, approved_vram_bytes: u64) -> ExpertCacheBudget {
    ExpertCacheBudget {
        vram_bytes: ((approved_vram_bytes as f64) * (percent as f64) / 100.0).floor() as u64,
        ..Default::default()
    }
}

fn usable(observation: &BudgetObservation, config: &AutotuneConfig) -> bool {
    let allow_synthetic = config.allow_synthetic;
    let decision_ok = decision_source_ok(observation.tokens_per_second.source, allow_synthetic)
        && decision_source_ok(observation.hit_rate.source, allow_synthetic)
        && decision_source_ok(observation.upload_bytes.source, allow_synthetic);
    decision_ok
        && decision_source_ok(observation.cpu_expert_pct.source, allow_synthetic)
        && decision_source_ok(observation.latency_ms.source, allow_synthetic)
        && decision_source_ok(observation.vram_peak_bytes.source, allow_synthetic)
        && decision_source_ok(observation.ram_peak_bytes.source, allow_synthetic)
        && decision_source_ok(observation.oom_events.source, allow_synthetic)
}

fn decision_source_ok(source: MetricSource, allow_synthetic: bool) -> bool {
    source != MetricSource::Estimated && (allow_synthetic || source != MetricSource::Synthetic)
}

#[derive(Debug, Clone)]
struct Group {
    key: i32,
    percent: f32,
    samples: u64,
    tokens_per_second: f64,
    tokens_stdev: f64,
    tokens_source: MetricSource,
    hit_rate: f64,
    hit_source: MetricSource,
    upload_bytes: f64,
    upload_source: MetricSource,
    cpu_expert_pct: f64,
    latency_ms: f64,
    vram_peak_bytes: f64,
    ram_peak_bytes: f64,
    oom_events: f64,
    oom_source: MetricSource,
    confidence: f32,
    score: f64,
}

fn group_average(rows: &[&BudgetObservation], config: &AutotuneConfig) -> Group {
    let count = rows.len() as f64;
    let key = budget_key(rows[0].budget_percent, config);
    let tokens: Vec<f64> = rows
        .iter()
        .map(|row| row.tokens_per_second.value)
        .collect();
    let mean = tokens.iter().sum::<f64>() / count;
    let variance = tokens
        .iter()
        .map(|value| (value - mean).powi(2))
        .sum::<f64>()
        / count;
    Group {
        key,
        percent: config.min_percent + key as f32 * config.step_percent,
        samples: rows.len() as u64,
        tokens_per_second: mean,
        tokens_stdev: variance.sqrt(),
        tokens_source: rows[0].tokens_per_second.source,
        hit_rate: rows.iter().map(|row| row.hit_rate.value).sum::<f64>() / count,
        hit_source: rows[0].hit_rate.source,
        upload_bytes: rows.iter().map(|row| row.upload_bytes.value as f64).sum::<f64>() / count,
        upload_source: rows[0].upload_bytes.source,
        cpu_expert_pct: rows
            .iter()
            .map(|row| row.cpu_expert_pct.value)
            .sum::<f64>()
            / count,
        latency_ms: rows.iter().map(|row| row.latency_ms.value as f64).sum::<f64>() / count,
        vram_peak_bytes: rows
            .iter()
            .map(|row| row.vram_peak_bytes.value as f64)
            .sum::<f64>()
            / count,
        ram_peak_bytes: rows
            .iter()
            .map(|row| row.ram_peak_bytes.value as f64)
            .sum::<f64>()
            / count,
        oom_events: rows.iter().map(|row| row.oom_events.value as f64).sum::<f64>() / count,
        oom_source: rows[0].oom_events.source,
        confidence: rows
            .iter()
            .map(|row| row.telemetry_confidence)
            .sum::<f32>()
            / rows.len() as f32,
        score: 0.0,
    }
}

fn score_groups(groups: &mut [Group]) {
    let max_tokens = groups
        .iter()
        .map(|group| group.tokens_per_second)
        .fold(0.0f64, f64::max);
    let max_hit = groups
        .iter()
        .map(|group| group.hit_rate)
        .fold(0.0f64, f64::max);
    let max_upload = groups
        .iter()
        .map(|group| group.upload_bytes)
        .fold(0.0f64, f64::max);
    let max_cpu = groups
        .iter()
        .map(|group| group.cpu_expert_pct)
        .fold(0.0f64, f64::max);
    let max_latency = groups
        .iter()
        .map(|group| group.latency_ms)
        .fold(0.0f64, f64::max);
    let max_vram = groups
        .iter()
        .map(|group| group.vram_peak_bytes)
        .fold(0.0f64, f64::max);
    let max_ram = groups
        .iter()
        .map(|group| group.ram_peak_bytes)
        .fold(0.0f64, f64::max);
    for group in groups.iter_mut() {
        let ratio = |value: f64, maximum: f64| {
            if maximum > 0.0 {
                value / maximum
            } else {
                0.0
            }
        };
        group.score = ratio(group.tokens_per_second, max_tokens)
            + 0.08 * ratio(group.hit_rate, max_hit)
            - 0.05 * ratio(group.upload_bytes, max_upload)
            - 0.04 * ratio(group.cpu_expert_pct, max_cpu)
            - 0.10 * ratio(group.vram_peak_bytes, max_vram)
            - 0.04 * ratio(group.ram_peak_bytes, max_ram)
            - 0.04 * ratio(group.latency_ms, max_latency)
            - 0.50 * group.oom_events.min(1.0);
    }
}

fn budget_key(percent: f32, config: &AutotuneConfig) -> i32 {
    let steps = ((percent - config.min_percent) / config.step_percent).round();
    steps.max(0.0) as i32
}

fn pct_change(from: f64, to: f64) -> f32 {
    if from.abs() < f64::EPSILON {
        0.0
    } else {
        ((to - from) / from * 100.0) as f32
    }
}

fn evidence(metric: &'static str, delta_pct: f32, sample_count: u64, confidence: f32) -> Evidence {
    evidence_with_source(
        metric,
        delta_pct,
        MetricSource::BackendReported,
        sample_count,
        confidence,
    )
}

fn evidence_with_source(
    metric: &'static str,
    delta_pct: f32,
    source: MetricSource,
    sample_count: u64,
    confidence: f32,
) -> Evidence {
    Evidence {
        metric,
        delta_pct,
        source,
        sample_count,
        confidence,
    }
}

fn average_confidence(observations: &[BudgetObservation]) -> f32 {
    if observations.is_empty() {
        0.0
    } else {
        observations
            .iter()
            .map(|observation| observation.telemetry_confidence)
            .sum::<f32>()
            / observations.len() as f32
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use newton_core::Metric;
    use newton_moe::BudgetObservation;

    const APPROVED: u64 = 20 * 1024 * 1024 * 1024;

    fn sample(
        percent: f32,
        tokens: f64,
        hit: f64,
        upload: u64,
        cpu: f64,
        latency: u64,
        vram: u64,
    ) -> BudgetObservation {
        let vram_budget = (APPROVED as f64 * percent as f64 / 100.0) as u64;
        BudgetObservation {
            budget_percent: percent,
            vram_budget: Metric::backend_reported(vram_budget, 1),
            ram_budget: Metric::backend_reported(0, 1),
            tokens_per_second: Metric::backend_reported(tokens, 1),
            hit_rate: Metric::backend_reported(hit, 1),
            upload_bytes: Metric::backend_reported(upload, 1),
            cpu_expert_pct: Metric::backend_reported(cpu, 1),
            latency_ms: Metric::backend_reported(latency, 1),
            vram_peak_bytes: Metric::backend_reported(vram, 1),
            ram_peak_bytes: Metric::backend_reported(0, 1),
            oom_events: Metric::backend_reported(0, 1),
            telemetry_confidence: 1.0,
        }
    }

    fn repeat(sample: BudgetObservation, count: usize) -> Vec<BudgetObservation> {
        std::iter::repeat(sample).take(count).collect()
    }

    fn config(prior: f32) -> AutotuneConfig {
        AutotuneConfig {
            min_samples: 3,
            cooldown_observations: 0,
            prior_percent: prior,
            ..Default::default()
        }
    }

    fn scenario_rows() -> Vec<BudgetObservation> {
        let mut rows = Vec::new();
        rows.extend(repeat(
            sample(
                20.0,
                18.0,
                0.80,
                2 * 1024 * 1024 * 1024,
                20.0,
                45,
                4 * 1024 * 1024 * 1024,
            ),
            5,
        ));
        rows.extend(repeat(
            sample(
                30.0,
                21.0,
                0.90,
                1024 * 1024 * 1024,
                22.0,
                42,
                6 * 1024 * 1024 * 1024,
            ),
            5,
        ));
        rows.extend(repeat(
            sample(
                40.0,
                21.3,
                0.93,
                800 * 1024 * 1024,
                25.0,
                40,
                8 * 1024 * 1024 * 1024,
            ),
            5,
        ));
        rows
    }

    #[test]
    fn convergence_switches_up_then_keeps() {
        let mut tuner = AutoTuner::new(config(20.0));
        let first = tuner.decide(&scenario_rows(), APPROVED);
        assert_eq!(first.reason, AutotuneReason::SwitchedUp);
        assert_eq!(first.selected_budget.vram_bytes, 6 * 1024 * 1024 * 1024);
        let tok = first
            .evidence
            .iter()
            .find(|evidence| evidence.metric == "tok_per_s")
            .unwrap();
        assert!((tok.delta_pct - 16.7).abs() < 0.2);
        assert!(!first.evidence.is_empty());

        let second = tuner.decide(&scenario_rows(), APPROVED);
        assert_eq!(second.reason, AutotuneReason::KeptPrior);
        assert_eq!(second.selected_budget.vram_bytes, 6 * 1024 * 1024 * 1024);
    }

    #[test]
    fn flat_curve_stays_put() {
        let mut rows = Vec::new();
        for percent in [5.0, 10.0, 15.0, 20.0, 40.0] {
            rows.extend(repeat(
                sample(
                    percent,
                    20.0,
                    0.85,
                    1024 * 1024 * 1024,
                    20.0,
                    40,
                    4 * 1024 * 1024 * 1024,
                ),
                3,
            ));
        }
        let mut tuner = AutoTuner::new(config(15.0));
        let decision = tuner.decide(&rows, APPROVED);
        assert_ne!(decision.reason, AutotuneReason::SwitchedUp);
        assert_eq!(decision.selected_budget.vram_bytes, 3 * 1024 * 1024 * 1024);
    }

    #[test]
    fn degrading_curve_switches_down_with_negative_evidence() {
        let mut rows = Vec::new();
        rows.extend(repeat(
            sample(
                20.0,
                25.0,
                0.90,
                512 * 1024 * 1024,
                20.0,
                40,
                4 * 1024 * 1024 * 1024,
            ),
            3,
        ));
        rows.extend(repeat(
            sample(
                30.0,
                20.0,
                0.85,
                1024 * 1024 * 1024,
                25.0,
                42,
                6 * 1024 * 1024 * 1024,
            ),
            3,
        ));
        let mut tuner = AutoTuner::new(config(30.0));
        let decision = tuner.decide(&rows, APPROVED);
        assert_eq!(decision.reason, AutotuneReason::SwitchedDown);
        assert_eq!(decision.selected_budget.vram_bytes, 4 * 1024 * 1024 * 1024);
        let tok = decision
            .evidence
            .iter()
            .find(|evidence| evidence.metric == "tok_per_s")
            .unwrap();
        assert!(tok.delta_pct < 0.0);
    }

    #[test]
    fn noisy_data_does_not_oscillate() {
        let mut tuner = AutoTuner::new(AutotuneConfig {
            min_samples: 5,
            cooldown_observations: 20,
            prior_percent: 20.0,
            ..Default::default()
        });
        let mut changes = 0;
        for step in 0..10 {
            let mut rows: Vec<BudgetObservation> =
                scenario_rows().into_iter().take(10).collect();
            let noise = if step % 2 == 0 { 0.4 } else { -0.4 };
            for row in &mut rows {
                row.tokens_per_second = Metric::backend_reported(
                    row.tokens_per_second.value + noise,
                    1,
                );
            }
            let decision = tuner.decide(&rows, APPROVED);
            if matches!(
                decision.reason,
                AutotuneReason::SwitchedUp | AutotuneReason::SwitchedDown
            ) {
                changes += 1;
            }
        }
        assert!(changes <= 2);
        assert_eq!(tuner.current_percent(), 30.0);
    }

    #[test]
    fn oom_forces_recovery_to_a_smaller_budget() {
        let mut rows = Vec::new();
        rows.extend(repeat(
            sample(
                20.0,
                18.0,
                0.80,
                1024 * 1024 * 1024,
                20.0,
                45,
                4 * 1024 * 1024 * 1024,
            ),
            3,
        ));
        let mut oom = sample(
            30.0,
            0.0,
            0.0,
            0,
            0.0,
            2000,
            6 * 1024 * 1024 * 1024,
        );
        oom.oom_events = Metric::backend_reported(1, 1);
        rows.extend(repeat(oom, 3));
        let mut tuner = AutoTuner::new(config(30.0));
        let decision = tuner.decide(&rows, APPROVED);
        assert_eq!(decision.reason, AutotuneReason::OomRecovery);
        assert!(decision.selected_budget.vram_bytes < decision.previous_budget.vram_bytes);
        assert_eq!(decision.selected_budget.vram_bytes, 4 * 1024 * 1024 * 1024);
    }

    #[test]
    fn synthetic_data_is_rejected_by_default() {
        let mut row = sample(
            20.0,
            18.0,
            0.80,
            1024 * 1024 * 1024,
            20.0,
            45,
            4 * 1024 * 1024 * 1024,
        );
        row.tokens_per_second = Metric::synthetic(18.0, 1);
        let rows = repeat(row, 5);
        let mut tuner = AutoTuner::new(config(20.0));
        let decision = tuner.decide(&rows, APPROVED);
        assert_eq!(decision.reason, AutotuneReason::InsufficientSamples);
        assert!(!decision.evidence.is_empty());
        assert_ne!(decision.evidence[0].source, MetricSource::Synthetic);
    }

    #[test]
    fn estimated_decision_metric_is_rejected() {
        let mut row = sample(
            20.0,
            18.0,
            0.80,
            1024 * 1024 * 1024,
            20.0,
            45,
            4 * 1024 * 1024 * 1024,
        );
        row.tokens_per_second = Metric::estimated(18.0, 1);
        let rows = repeat(row, 5);
        let mut tuner = AutoTuner::new(config(20.0));
        let decision = tuner.decide(&rows, APPROVED);
        assert_eq!(decision.reason, AutotuneReason::InsufficientSamples);
    }

    #[test]
    fn low_confidence_does_not_train() {
        let mut row = sample(
            20.0,
            18.0,
            0.80,
            1024 * 1024 * 1024,
            20.0,
            45,
            4 * 1024 * 1024 * 1024,
        );
        row.telemetry_confidence = 0.2;
        let rows = repeat(row, 5);
        let mut tuner = AutoTuner::new(config(20.0));
        let decision = tuner.decide(&rows, APPROVED);
        assert_eq!(decision.reason, AutotuneReason::InsufficientSamples);
    }

    #[test]
    fn requested_budget_above_ceiling_is_reported() {
        let mut tuner = AutoTuner::new(config(15.0));
        let decision = tuner.decide_with_request(&scenario_rows(), APPROVED, Some(60.0));
        assert_eq!(decision.reason, AutotuneReason::BudgetCeilingHit);
        assert_eq!(decision.selected_budget.vram_bytes, 8 * 1024 * 1024 * 1024);
        assert_ne!(decision.reason, AutotuneReason::SwitchedUp);
    }

    #[test]
    fn every_scenario_decision_has_non_synthetic_evidence() {
        let mut tuner = AutoTuner::new(config(20.0));
        let decision = tuner.decide(&scenario_rows(), APPROVED);
        assert!(!decision.evidence.is_empty());
        assert!(decision
            .evidence
            .iter()
            .all(|evidence| evidence.source != MetricSource::Synthetic));
    }

    #[test]
    fn autotune_does_not_name_backend_output_types() {
        let source = include_str!("lib.rs");
        let telemetry = ["Moe", "Telemetry"].concat();
        let delta = ["Runtime", "ResourceDelta"].concat();
        assert!(!source.contains(&telemetry));
        assert!(!source.contains(&delta));
    }
}
