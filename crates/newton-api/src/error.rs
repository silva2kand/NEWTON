use std::collections::BTreeMap;
use std::fmt;

use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::Json;
use newton_core::{BackendError, ResolveError, ScheduleError};
use newton_models::ModelError;
use serde_json::json;

#[derive(Debug)]
pub struct ApiError {
    pub status: StatusCode,
    pub code: String,
    pub message: String,
    pub details: BTreeMap<String, serde_json::Value>,
    /// Seconds the client should wait before it retries. Set on a 429 the
    /// client is expected to retry, and rendered as a `Retry-After` header.
    pub retry_after: Option<u64>,
}

impl ApiError {
    pub fn new(
        status: StatusCode,
        code: impl Into<String>,
        message: impl Into<String>,
    ) -> Self {
        Self {
            status,
            code: code.into(),
            message: message.into(),
            details: BTreeMap::new(),
            retry_after: None,
        }
    }

    /// A request the client should retry later. Agent frameworks retry a 429
    /// that carries `Retry-After`; they do not retry a 409.
    pub fn retry_later(
        code: impl Into<String>,
        message: impl Into<String>,
        retry_after: u64,
    ) -> Self {
        Self {
            status: StatusCode::TOO_MANY_REQUESTS,
            code: code.into(),
            message: message.into(),
            details: BTreeMap::new(),
            retry_after: Some(retry_after),
        }
    }

    pub fn with_details(
        mut self,
        details: impl IntoIterator<Item = (String, serde_json::Value)>,
    ) -> Self {
        self.details.extend(details);
        self
    }

    pub fn bad_request(message: impl Into<String>) -> Self {
        Self::new(StatusCode::BAD_REQUEST, "bad_request", message)
    }

    pub fn not_found(message: impl Into<String>) -> Self {
        Self::new(StatusCode::NOT_FOUND, "not_found", message)
    }

    pub fn conflict(message: impl Into<String>) -> Self {
        Self::new(StatusCode::CONFLICT, "conflict", message)
    }

    pub fn internal(message: impl Into<String>) -> Self {
        Self::new(StatusCode::INTERNAL_SERVER_ERROR, "internal_error", message)
    }
}

impl fmt::Display for ApiError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "[{}] {}", self.code, self.message)
    }
}

impl std::error::Error for ApiError {}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        let mut error = json!({
            "message": self.message,
            "type": self.code,
            "code": self.code,
        });
        if let serde_json::Value::Object(map) = &mut error {
            for (key, value) in self.details {
                map.insert(key, value);
            }
        }
        let body = Json(json!({ "error": error }));
        match self.retry_after {
            Some(seconds) => (
                self.status,
                [("retry-after", seconds.to_string())],
                body,
            )
                .into_response(),
            None => (self.status, body).into_response(),
        }
    }
}

impl From<BackendError> for ApiError {
    fn from(error: BackendError) -> Self {
        let status = match error.code.as_str() {
            "bad_request" | "cancelled" => StatusCode::BAD_REQUEST,
            "not_found" => StatusCode::NOT_FOUND,
            "timeout" => StatusCode::GATEWAY_TIMEOUT,
            "backend_exited" | "backend_unavailable" | "spawn_failed" => {
                StatusCode::SERVICE_UNAVAILABLE
            }
            "port_in_use_foreign_process" | "orphan_server_detected" | "orphan_stop_failed" => {
                StatusCode::CONFLICT
            }
            _ => StatusCode::BAD_GATEWAY,
        };
        let mut details = BTreeMap::new();
        if let Some(failure) = error.failure() {
            details.insert("error_kind".to_string(), json!(failure.as_str()));
        }
        Self {
            status,
            code: error.code,
            message: error.message,
            details,
            retry_after: None,
        }
    }
}

impl From<ModelError> for ApiError {
    fn from(error: ModelError) -> Self {
        match &error {
            ModelError::Invalid(_) | ModelError::Io(_) => Self::bad_request(error.to_string()),
            ModelError::NotFound(_) | ModelError::RecordNotFound(_) => {
                Self::not_found(error.to_string())
            }
            ModelError::ArtifactMismatch {
                expected,
                actual,
                path,
            } => Self::new(
                StatusCode::CONFLICT,
                "artifact_mismatch",
                error.to_string(),
            )
            .with_details([
                ("error_kind".into(), json!("artifact_mismatch")),
                ("expected_sha256".into(), json!(expected)),
                ("actual_sha256".into(), json!(actual)),
                ("path".into(), json!(path)),
            ]),
            ModelError::ArtifactInUse {
                model_id,
                profile_count,
            } => Self::new(
                StatusCode::CONFLICT,
                "artifact_in_use",
                error.to_string(),
            )
            .with_details([
                ("model_id".into(), json!(model_id)),
                ("profile_count".into(), json!(profile_count)),
            ]),
            _ => Self::internal(error.to_string()),
        }
    }
}

impl From<ScheduleError> for ApiError {
    fn from(error: ScheduleError) -> Self {
        match error {
            ScheduleError::UnsupportedCapability(message) => Self::new(
                StatusCode::SERVICE_UNAVAILABLE,
                "unsupported_capability",
                message,
            ),
            ScheduleError::InvalidPlacement(message) => {
                Self::bad_request(format!("invalid placement: {message}"))
            }
            ScheduleError::InsufficientVram {
                required,
                available,
            } => Self::new(
                StatusCode::CONFLICT,
                "insufficient_vram",
                format!(
                    "not enough free VRAM: need {} MiB, have {} MiB",
                    required / (1024 * 1024),
                    available / (1024 * 1024)
                ),
            )
            .with_details([("error_kind".into(), json!("out_of_memory"))]),
            ScheduleError::InsufficientRam {
                required,
                available,
            } => Self::new(
                StatusCode::CONFLICT,
                "insufficient_ram",
                format!(
                    "not enough free RAM: need {} MiB, have {} MiB",
                    required / (1024 * 1024),
                    available / (1024 * 1024)
                ),
            )
            .with_details([("error_kind".into(), json!("out_of_memory"))]),
            ScheduleError::InsufficientResources {
                required,
                available,
            } => Self::new(
                StatusCode::CONFLICT,
                "insufficient_resources",
                format!(
                    "reservation does not fit: need {} MiB VRAM / {} MiB RAM, have {} MiB / {} MiB",
                    required.vram_bytes / (1024 * 1024),
                    required.ram_bytes / (1024 * 1024),
                    available.vram_bytes / (1024 * 1024),
                    available.ram_bytes / (1024 * 1024)
                ),
            )
            .with_details([("error_kind".into(), json!("out_of_memory"))]),
            ScheduleError::Internal(message) => Self::internal(message),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::body::to_bytes;

    #[tokio::test]
    async fn artifact_mismatch_returns_both_hashes() {
        let error = ApiError::from(ModelError::ArtifactMismatch {
            expected: "aaa".into(),
            actual: "bbb".into(),
            path: "C:/models/m.gguf".into(),
        });
        assert_eq!(error.status, StatusCode::CONFLICT);
        let bytes = to_bytes(error.into_response().into_body(), 16 * 1024)
            .await
            .unwrap();
        let value: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(value["error"]["code"], "artifact_mismatch");
        assert_eq!(value["error"]["error_kind"], "artifact_mismatch");
        assert_eq!(value["error"]["expected_sha256"], "aaa");
        assert_eq!(value["error"]["actual_sha256"], "bbb");
        assert_eq!(value["error"]["path"], "C:/models/m.gguf");
    }
}

impl From<ResolveError> for ApiError {
    fn from(error: ResolveError) -> Self {
        match error {
            ResolveError::NoBinding(_) | ResolveError::ProfileNotFound(_) => {
                Self::not_found(error.to_string())
            }
            ResolveError::ModelMismatch { .. } => Self::conflict(error.to_string()),
            ResolveError::DuplicateProfile(_) => Self::conflict(error.to_string()),
        }
    }
}
