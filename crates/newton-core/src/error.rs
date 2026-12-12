use serde::{Deserialize, Serialize};
use std::fmt;

/// A backend failure class. Autotune must not merge different classes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BackendFailure {
    Oom,
    PerceptionOutOfMemory,
    ArtifactMismatch,
    AliasMismatch,
    WeightHashMismatch,
    Cancelled,
    RestoreFailed,
    BackendExited,
    Timeout,
}

impl BackendFailure {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Oom => "out_of_memory",
            Self::PerceptionOutOfMemory => "perception_out_of_memory",
            Self::ArtifactMismatch => "artifact_mismatch",
            Self::AliasMismatch => "alias_mismatch",
            Self::WeightHashMismatch => "weight_hash_mismatch",
            Self::Cancelled => "cancelled",
            Self::RestoreFailed => "restore_failed",
            Self::BackendExited => "backend_exited",
            Self::Timeout => "timeout",
        }
    }

    /// Classify a backend message. The text checks are a last resort for a
    /// process that exited before it could return a typed error.
    pub fn classify_text(message: &str) -> Option<Self> {
        let lower = message.to_ascii_lowercase();
        const OOM_SIGNALS: [&str; 5] = [
            "bad allocation",
            "out of memory",
            "failed to allocate",
            "cuda out of memory",
            "std::bad_alloc",
        ];
        if OOM_SIGNALS.iter().any(|signal| lower.contains(signal)) {
            Some(Self::Oom)
        } else {
            None
        }
    }
}

/// Structured counts a backend reports with a context overflow, so the API
/// can pin `tokens_to_cut` without parsing the message.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OverflowCounts {
    pub prompt_tokens: u32,
    pub context_tokens: u32,
}

/// A structured backend error that can cross the sidecar boundary.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BackendError {
    /// Stable machine-readable code, for example `bad_request` or `timeout`.
    pub code: String,
    /// Human-readable message. Safe to show in logs and the desktop UI.
    pub message: String,
    /// True when a retry may succeed without a configuration change.
    #[serde(default)]
    pub retryable: bool,
    /// Present only when the backend rejected the request because the prompt
    /// does not fit the context it loaded.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub overflow: Option<OverflowCounts>,
}

impl BackendError {
    pub fn new(code: impl Into<String>, message: impl Into<String>) -> Self {
        Self {
            code: code.into(),
            message: message.into(),
            retryable: false,
            overflow: None,
        }
    }

    /// A prompt the loaded context cannot hold, with the counts the backend
    /// itself reports.
    pub fn context_overflow(
        message: impl Into<String>,
        prompt_tokens: u32,
        context_tokens: u32,
    ) -> Self {
        Self {
            code: "context_overflow".into(),
            message: message.into(),
            retryable: false,
            overflow: Some(OverflowCounts {
                prompt_tokens,
                context_tokens,
            }),
        }
    }

    pub fn retryable(mut self) -> Self {
        self.retryable = true;
        self
    }

    pub fn protocol(message: impl Into<String>) -> Self {
        Self::new("protocol_error", message)
    }

    pub fn timeout(message: impl Into<String>) -> Self {
        Self::new("timeout", message).retryable()
    }

    pub fn cancelled() -> Self {
        Self::new("cancelled", "the request was cancelled")
    }

    /// Typed out-of-memory error. A backend that knows the shortfall should
    /// report it here instead of a generic generation failure.
    pub fn out_of_memory(required_bytes: u64, available_bytes: u64) -> Self {
        const MIB: u64 = 1024 * 1024;
        Self::new(
            "out_of_memory",
            format!(
                "not enough memory: need {} MiB, have {} MiB",
                required_bytes / MIB,
                available_bytes / MIB
            ),
        )
        .retryable()
    }

    pub fn is_out_of_memory(&self) -> bool {
        self.code == "out_of_memory"
    }

    pub fn failure(&self) -> Option<BackendFailure> {
        match self.code.as_str() {
            "out_of_memory" => Some(BackendFailure::Oom),
            "perception_out_of_memory" => Some(BackendFailure::PerceptionOutOfMemory),
            "artifact_mismatch" => Some(BackendFailure::ArtifactMismatch),
            "alias_mismatch" => Some(BackendFailure::AliasMismatch),
            "weight_hash_mismatch" => Some(BackendFailure::WeightHashMismatch),
            "cancelled" => Some(BackendFailure::Cancelled),
            "restore_failed" => Some(BackendFailure::RestoreFailed),
            "backend_exited" => Some(BackendFailure::BackendExited),
            // llama-server exits with `load_failed`, but the stderr tail can
            // still prove that the exit was an allocation failure.
            "load_failed" => {
                BackendFailure::classify_text(&self.message).or(Some(BackendFailure::BackendExited))
            }
            "timeout" => Some(BackendFailure::Timeout),
            _ => BackendFailure::classify_text(&self.message),
        }
    }
}

impl fmt::Display for BackendError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "[{}] {}", self.code, self.message)
    }
}

impl std::error::Error for BackendError {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn classifies_process_allocation_failure_as_oom() {
        let failure = BackendError::new(
            "load_failed",
            "llama_init_from_model: failed to initialize the context: bad allocation",
        );
        assert_eq!(failure.failure(), Some(BackendFailure::Oom));
    }

    #[test]
    fn classifies_an_allocation_failure_inside_a_full_stderr_tail() {
        let tail = "\u{1b}[34m0.00.092\u{1b}[0m W llama_context: n_ctx_seq (1000000000) > n_ctx_train (4096)\n\
                    \u{1b}[31mE ggml_backend_cpu_buffer_type_alloc_buffer: failed to allocate buffer of size 1536000000000\u{1b}[0m\n\
                    \u{1b}[31mE llama_init_from_model: failed to initialize the context\u{1b}[0m\n\
                    \u{1b}[31mE cmn  common_init_: failed to create context\u{1b}[0m";
        assert_eq!(BackendFailure::classify_text(tail), Some(BackendFailure::Oom));
        assert_eq!(
            BackendError::new("load_failed", tail).failure(),
            Some(BackendFailure::Oom),
            "the classifier must inspect the tail, not one exact word"
        );
    }

    #[test]
    fn handshake_codes_keep_their_typed_kind() {
        assert_eq!(
            BackendError::new("alias_mismatch", "another process holds the port").failure(),
            Some(BackendFailure::AliasMismatch)
        );
        assert_eq!(
            BackendError::new("weight_hash_mismatch", "another artifact").failure(),
            Some(BackendFailure::WeightHashMismatch)
        );
    }

    #[test]
    fn perception_out_of_memory_keeps_its_kind() {
        assert_eq!(
            BackendError::new("perception_out_of_memory", "the perception claim does not fit")
                .failure(),
            Some(BackendFailure::PerceptionOutOfMemory)
        );
    }

    #[test]
    fn typed_codes_win_over_text() {
        assert_eq!(
            BackendError::new("timeout", "the load timed out").failure(),
            Some(BackendFailure::Timeout)
        );
        assert_eq!(
            BackendError::new("artifact_mismatch", "different bytes").failure(),
            Some(BackendFailure::ArtifactMismatch)
        );
    }
}

pub type Result<T> = std::result::Result<T, BackendError>;
