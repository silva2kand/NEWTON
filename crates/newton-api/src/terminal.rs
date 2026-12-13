//! One terminal row for every chat run. The resolver is the single writer.
//!
//! Before commit, the initiator decides, not the arrival order: off outranks a
//! user cancel, which outranks a client disconnect. After commit, no caller can
//! change the row. The first caller that commits writes the row.

use std::sync::Mutex;

use newton_core::FinishReason;
use newton_models::{OutcomeStage, OutcomeStatus, PlanErrorKind};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum CancelOrigin {
    User,
    EngineOff,
    ClientDisconnect,
    /// A host shutdown without engine off. The host does not call it yet.
    #[allow(dead_code)]
    Shutdown,
    Unknown,
}

impl CancelOrigin {
    pub(crate) fn as_str(self) -> &'static str {
        match self {
            Self::User => "user",
            Self::EngineOff => "engine_off",
            Self::ClientDisconnect => "client_disconnect",
            Self::Shutdown => "shutdown",
            Self::Unknown => "unknown",
        }
    }

    fn priority(self) -> u8 {
        match self {
            Self::EngineOff => 4,
            Self::User => 3,
            Self::Shutdown => 2,
            Self::ClientDisconnect => 1,
            Self::Unknown => 0,
        }
    }
}

/// Why a cancelled row stopped. It is separate from `CancelOrigin` because an
/// engine-off failure is not a cancel.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum CancelReason {
    User,
    ClientDisconnect,
    Shutdown,
    Unknown,
}

impl CancelReason {
    pub(crate) fn as_str(self) -> &'static str {
        match self {
            Self::User => "user",
            Self::ClientDisconnect => "client_disconnect",
            Self::Shutdown => "shutdown",
            Self::Unknown => "unknown",
        }
    }
}

fn cancel_reason(origin: CancelOrigin) -> CancelReason {
    match origin {
        CancelOrigin::User => CancelReason::User,
        CancelOrigin::ClientDisconnect => CancelReason::ClientDisconnect,
        CancelOrigin::Shutdown => CancelReason::Shutdown,
        CancelOrigin::Unknown => CancelReason::Unknown,
        // Engine off commits a failed row, not a cancelled row.
        CancelOrigin::EngineOff => CancelReason::Unknown,
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum TerminalSignal {
    /// A normal `Finished` event. It wins over every later cancel.
    Finished(FinishReason),
    /// The stream ended without a normal `Finished` event.
    Ended,
    /// The SSE consumer went away.
    Disconnect,
    /// Off timed out and force-stopped the run.
    EngineOffTimeout,
    /// The backend reported an error.
    BackendError { kind: Option<PlanErrorKind> },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct TerminalRow {
    pub status: OutcomeStatus,
    pub outcome: &'static str,
    pub error_kind: Option<PlanErrorKind>,
    pub stage: OutcomeStage,
    pub finish_reason: &'static str,
    pub cancel_reason: Option<&'static str>,
}

impl TerminalRow {
    pub(crate) fn incomplete() -> Self {
        failed(PlanErrorKind::IncompleteStream, None)
    }
}

#[derive(Debug, Clone)]
pub(crate) struct TerminalCommit {
    pub row: TerminalRow,
    /// True only for the caller that committed and must write the row.
    pub first: bool,
}

struct State {
    pending: Option<CancelOrigin>,
    committed: Option<TerminalRow>,
}

pub(crate) struct TerminalResolver {
    state: Mutex<State>,
}

impl Default for TerminalResolver {
    fn default() -> Self {
        Self::new()
    }
}

impl TerminalResolver {
    pub(crate) fn new() -> Self {
        Self {
            state: Mutex::new(State {
                pending: None,
                committed: None,
            }),
        }
    }

    /// Record a cancel cause. A higher cause replaces a lower one. A committed
    /// row never changes.
    pub(crate) fn note_cancel(&self, origin: CancelOrigin) {
        let mut state = self.state.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        if state.committed.is_some() {
            return;
        }
        let current = state.pending.map(CancelOrigin::priority);
        if current.is_none() || origin.priority() > current.unwrap_or(0) {
            state.pending = Some(origin);
        }
        if origin == CancelOrigin::Unknown {
            tracing::warn!("terminal resolver got an unknown cancel origin");
        }
    }

    pub(crate) fn committed(&self) -> Option<TerminalRow> {
        self.state
            .lock()
            .ok()
            .and_then(|state| state.committed.clone())
    }

    pub(crate) fn resolve(&self, signal: TerminalSignal) -> TerminalCommit {
        let mut state = self.state.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        if let Some(row) = &state.committed {
            return TerminalCommit {
                row: row.clone(),
                first: false,
            };
        }
        if let TerminalSignal::BackendError { kind: None } = signal {
            tracing::warn!("backend error has no typed failure; recording cancel_error");
        }
        let row = row_for(signal, state.pending);
        state.committed = Some(row.clone());
        TerminalCommit { row, first: true }
    }
}

fn row_for(signal: TerminalSignal, pending: Option<CancelOrigin>) -> TerminalRow {
    match signal {
        TerminalSignal::Finished(reason) => TerminalRow {
            status: OutcomeStatus::Ok,
            outcome: "ok",
            error_kind: None,
            stage: OutcomeStage::Generate,
            finish_reason: finish_reason_label(reason),
            cancel_reason: None,
        },
        TerminalSignal::EngineOffTimeout => {
            failed(PlanErrorKind::InterruptedByEngineOff, Some(CancelOrigin::EngineOff))
        }
        TerminalSignal::BackendError { kind } => {
            match (kind, pending) {
                // A dead backend reports Cancelled because its token died
                // with it. The origin decides the row: engine/off is the
                // off failure; a user cancel that outlives its engine is
                // the clean user cancel the user asked for -- not a failed
                // row that blames the cancel for the kill.
                (Some(PlanErrorKind::Cancelled), Some(CancelOrigin::EngineOff)) => {
                    failed(PlanErrorKind::InterruptedByEngineOff, pending)
                }
                (Some(PlanErrorKind::Cancelled), Some(CancelOrigin::User)) => {
                    cancelled(CancelOrigin::User)
                }
                (Some(PlanErrorKind::Cancelled), _) => {
                    failed(PlanErrorKind::CancelError, pending)
                }
                (Some(kind), _) => failed(kind, pending),
                (None, _) => failed(PlanErrorKind::CancelError, pending),
            }
        }
        TerminalSignal::Disconnect => match pending {
            Some(CancelOrigin::EngineOff) => failed(PlanErrorKind::InterruptedByEngineOff, pending),
            Some(CancelOrigin::Shutdown) => cancelled(CancelOrigin::Shutdown),
            Some(CancelOrigin::User) => cancelled(CancelOrigin::User),
            Some(CancelOrigin::ClientDisconnect) | None => {
                cancelled(CancelOrigin::ClientDisconnect)
            }
            Some(CancelOrigin::Unknown) => failed(PlanErrorKind::CancelError, pending),
        },
        TerminalSignal::Ended => match pending {
            Some(CancelOrigin::EngineOff) => failed(PlanErrorKind::InterruptedByEngineOff, pending),
            Some(CancelOrigin::Shutdown) => cancelled(CancelOrigin::Shutdown),
            Some(CancelOrigin::User) => cancelled(CancelOrigin::User),
            Some(CancelOrigin::ClientDisconnect) => cancelled(CancelOrigin::ClientDisconnect),
            Some(CancelOrigin::Unknown) => failed(PlanErrorKind::CancelError, pending),
            None => failed(PlanErrorKind::IncompleteStream, None),
        },
    }
}

fn cancelled(origin: CancelOrigin) -> TerminalRow {
    TerminalRow {
        status: OutcomeStatus::Cancelled,
        outcome: "cancelled",
        error_kind: None,
        stage: OutcomeStage::Generate,
        finish_reason: "cancel",
        cancel_reason: Some(cancel_reason(origin).as_str()),
    }
}

fn failed(kind: PlanErrorKind, pending: Option<CancelOrigin>) -> TerminalRow {
    let cancel_reason = match kind {
        // An off row is a failure, not a cancel. It has no cancel reason.
        PlanErrorKind::InterruptedByEngineOff => None,
        PlanErrorKind::CancelError => Some(pending.map(CancelOrigin::as_str).unwrap_or("unknown")),
        _ => None,
    };
    TerminalRow {
        status: OutcomeStatus::Failed,
        outcome: "failed",
        error_kind: Some(kind),
        stage: OutcomeStage::Generate,
        finish_reason: "error",
        cancel_reason,
    }
}

fn finish_reason_label(reason: FinishReason) -> &'static str {
    match reason {
        FinishReason::Stop => "stop",
        FinishReason::Length => "length",
        FinishReason::Cancelled => "cancel",
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn user_first_then_off_still_commits_off() {
        let resolver = TerminalResolver::new();
        resolver.note_cancel(CancelOrigin::User);
        resolver.note_cancel(CancelOrigin::EngineOff);
        let commit = resolver.resolve(TerminalSignal::Ended);
        assert!(commit.first);
        assert_eq!(commit.row.status, OutcomeStatus::Failed);
        assert_eq!(commit.row.outcome, "failed");
        assert_eq!(
            commit.row.error_kind,
            Some(PlanErrorKind::InterruptedByEngineOff)
        );
        assert_eq!(commit.row.cancel_reason, None);
    }

    #[test]
    fn off_first_then_user_still_commits_off() {
        let resolver = TerminalResolver::new();
        resolver.note_cancel(CancelOrigin::EngineOff);
        resolver.note_cancel(CancelOrigin::User);
        let commit = resolver.resolve(TerminalSignal::Ended);
        assert_eq!(
            commit.row.error_kind,
            Some(PlanErrorKind::InterruptedByEngineOff)
        );
    }

    #[test]
    fn a_committed_user_cancel_is_not_rewritten_by_off() {
        let resolver = TerminalResolver::new();
        resolver.note_cancel(CancelOrigin::User);
        let first = resolver.resolve(TerminalSignal::Ended);
        assert!(first.first);
        assert_eq!(first.row.status, OutcomeStatus::Cancelled);
        assert_eq!(first.row.error_kind, None);
        assert_eq!(first.row.cancel_reason, Some("user"));

        resolver.note_cancel(CancelOrigin::EngineOff);
        let late = resolver.resolve(TerminalSignal::Ended);
        assert!(!late.first);
        assert_eq!(late.row, first.row);
    }

    #[test]
    fn finished_commits_before_late_user_and_off_cancels() {
        let resolver = TerminalResolver::new();
        let first = resolver.resolve(TerminalSignal::Finished(FinishReason::Length));
        assert!(first.first);
        assert_eq!(first.row.status, OutcomeStatus::Ok);
        assert_eq!(first.row.outcome, "ok");
        assert_eq!(first.row.stage, OutcomeStage::Generate);
        assert_eq!(first.row.error_kind, None);

        resolver.note_cancel(CancelOrigin::User);
        resolver.note_cancel(CancelOrigin::EngineOff);
        let late = resolver.resolve(TerminalSignal::Ended);
        assert!(!late.first);
        assert_eq!(late.row, first.row);
        assert_eq!(late.row.finish_reason, "length");
    }

    #[test]
    fn backend_cancel_uses_the_origin_off_writes_off_user_writes_cancelled() {
        let off = TerminalResolver::new();
        off.note_cancel(CancelOrigin::EngineOff);
        let row = off
            .resolve(TerminalSignal::BackendError {
                kind: Some(PlanErrorKind::Cancelled),
            })
            .row;
        assert_eq!(row.status, OutcomeStatus::Failed);
        assert_eq!(
            row.error_kind,
            Some(PlanErrorKind::InterruptedByEngineOff)
        );

        // A user cancel whose engine died under it is the clean user
        // cancel: the kill was the cancel's consequence, not a failure
        // the user must answer for.
        let user = TerminalResolver::new();
        user.note_cancel(CancelOrigin::User);
        let row = user
            .resolve(TerminalSignal::BackendError {
                kind: Some(PlanErrorKind::Cancelled),
            })
            .row;
        assert_eq!(row.status, OutcomeStatus::Cancelled);
        assert_eq!(row.outcome, "cancelled");
        assert_eq!(row.error_kind, None);
        assert_eq!(row.cancel_reason, Some("user"));
        assert_eq!(row.stage, OutcomeStage::Generate);

        // An origin the row cannot name cleanly stays a cancel_error.
        let unknown = TerminalResolver::new();
        unknown.note_cancel(CancelOrigin::Unknown);
        let row = unknown
            .resolve(TerminalSignal::BackendError {
                kind: Some(PlanErrorKind::Cancelled),
            })
            .row;
        assert_eq!(row.status, OutcomeStatus::Failed);
        assert_eq!(row.error_kind, Some(PlanErrorKind::CancelError));
        assert_eq!(row.cancel_reason, Some("unknown"));
    }

    #[test]
    fn unknown_origin_is_cancel_error_not_off() {
        let resolver = TerminalResolver::new();
        resolver.note_cancel(CancelOrigin::Unknown);
        let row = resolver.resolve(TerminalSignal::Ended).row;
        assert_eq!(row.status, OutcomeStatus::Failed);
        assert_eq!(row.error_kind, Some(PlanErrorKind::CancelError));
        assert_ne!(row.error_kind, Some(PlanErrorKind::InterruptedByEngineOff));
        assert_eq!(row.cancel_reason, Some("unknown"));
    }

    #[test]
    fn no_finished_and_no_cancel_is_incomplete() {
        let row = TerminalResolver::new()
            .resolve(TerminalSignal::Ended)
            .row;
        assert_eq!(row.status, OutcomeStatus::Failed);
        assert_eq!(row.outcome, "failed");
        assert_eq!(row.error_kind, Some(PlanErrorKind::IncompleteStream));
        assert_eq!(row.stage, OutcomeStage::Generate);
        assert_eq!(row.finish_reason, "error");
    }

    #[test]
    fn timeout_and_guard_produce_the_same_off_row() {
        let timeout = TerminalResolver::new();
        let timeout_row = timeout.resolve(TerminalSignal::EngineOffTimeout);

        let guard = TerminalResolver::new();
        guard.note_cancel(CancelOrigin::EngineOff);
        let guard_row = guard.resolve(TerminalSignal::Disconnect);

        assert_eq!(timeout_row.row, guard_row.row);
        assert_eq!(timeout_row.row.status, OutcomeStatus::Failed);
        assert_eq!(timeout_row.row.finish_reason, "error");
    }

    #[test]
    fn shutdown_without_off_is_cancelled_with_shutdown_reason() {
        let resolver = TerminalResolver::new();
        resolver.note_cancel(CancelOrigin::Shutdown);
        let row = resolver.resolve(TerminalSignal::Ended).row;
        assert_eq!(row.status, OutcomeStatus::Cancelled);
        assert_eq!(row.outcome, "cancelled");
        assert_eq!(row.error_kind, None);
        assert_eq!(row.stage, OutcomeStage::Generate);
        assert_eq!(row.cancel_reason, Some("shutdown"));
        assert_eq!(row.finish_reason, "cancel");
    }

    #[test]
    fn shutdown_then_off_before_commit_commits_off() {
        let resolver = TerminalResolver::new();
        resolver.note_cancel(CancelOrigin::Shutdown);
        resolver.note_cancel(CancelOrigin::EngineOff);
        let row = resolver.resolve(TerminalSignal::Ended).row;
        assert_eq!(row.status, OutcomeStatus::Failed);
        assert_eq!(row.outcome, "failed");
        assert_eq!(row.error_kind, Some(PlanErrorKind::InterruptedByEngineOff));
        assert_eq!(row.finish_reason, "error");
        assert_eq!(row.cancel_reason, None);
    }

    #[test]
    fn committed_shutdown_is_not_rewritten_by_off() {
        let resolver = TerminalResolver::new();
        resolver.note_cancel(CancelOrigin::Shutdown);
        let first = resolver.resolve(TerminalSignal::Ended);
        assert_eq!(first.row.status, OutcomeStatus::Cancelled);
        assert_eq!(first.row.cancel_reason, Some("shutdown"));

        resolver.note_cancel(CancelOrigin::EngineOff);
        let late = resolver.resolve(TerminalSignal::Ended);
        assert!(!late.first);
        assert_eq!(late.row, first.row);
    }

    #[test]
    fn committed_off_is_not_rewritten_by_shutdown() {
        let resolver = TerminalResolver::new();
        resolver.note_cancel(CancelOrigin::EngineOff);
        let first = resolver.resolve(TerminalSignal::Ended);
        assert_eq!(first.row.status, OutcomeStatus::Failed);
        assert_eq!(first.row.error_kind, Some(PlanErrorKind::InterruptedByEngineOff));

        resolver.note_cancel(CancelOrigin::Shutdown);
        let late = resolver.resolve(TerminalSignal::Ended);
        assert!(!late.first);
        assert_eq!(late.row, first.row);
    }

    #[test]
    fn user_and_client_disconnect_keep_distinct_reasons() {
        let user = TerminalResolver::new();
        user.note_cancel(CancelOrigin::User);
        assert_eq!(
            user.resolve(TerminalSignal::Ended).row.cancel_reason,
            Some("user")
        );

        let client = TerminalResolver::new();
        client.note_cancel(CancelOrigin::ClientDisconnect);
        assert_eq!(
            client.resolve(TerminalSignal::Disconnect).row.cancel_reason,
            Some("client_disconnect")
        );
    }

    #[test]
    fn client_disconnect_without_off_is_cancelled() {
        let resolver = TerminalResolver::new();
        resolver.note_cancel(CancelOrigin::ClientDisconnect);
        let row = resolver.resolve(TerminalSignal::Disconnect).row;
        assert_eq!(row.status, OutcomeStatus::Cancelled);
        assert_eq!(row.outcome, "cancelled");
        assert_eq!(row.error_kind, None);
        assert_eq!(row.cancel_reason, Some("client_disconnect"));
        assert_eq!(row.stage, OutcomeStage::Generate);
    }
}
