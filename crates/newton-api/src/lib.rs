//! Local OpenAI-compatible API and Newton control endpoints.

pub mod desktop;
pub mod error;
pub mod openai;
pub mod routes;
pub mod state;
mod terminal;

pub use error::ApiError;
pub use state::{AppState, HardwareProbe, LoadedModel};

use std::net::SocketAddr;
use std::sync::Arc;

use axum::body::Body;
use axum::http::{header, HeaderValue, Method, Request, StatusCode};
use axum::middleware::{self, Next};
use axum::response::{IntoResponse, Response};
use axum::Router;

pub fn app(state: Arc<AppState>) -> Router {
    routes::router()
        .layer(middleware::from_fn(dev_cors))
        .with_state(state)
}

/// Development CORS for a local UI on another port. It echoes the exact
/// request origin, never a pattern. Only `http://localhost` and
/// `http://127.0.0.1` with any port are allowed. Credentials stay off. The
/// shipped desktop shell is served by `newtond` and is same-origin.
async fn dev_cors(request: Request<Body>, next: Next) -> Response {
    let origin = request
        .headers()
        .get(header::ORIGIN)
        .and_then(|value| value.to_str().ok())
        .map(str::to_owned);
    let allowed = origin.as_deref().is_some_and(is_allowed_origin);
    let preflight = request.method() == Method::OPTIONS
        && request
            .headers()
            .contains_key(header::ACCESS_CONTROL_REQUEST_METHOD);

    let mut response = if preflight && allowed {
        StatusCode::NO_CONTENT.into_response()
    } else {
        next.run(request).await
    };

    response
        .headers_mut()
        .append(header::VARY, HeaderValue::from_static("Origin"));
    if allowed {
        if let Some(origin) = origin {
            if let Ok(value) = HeaderValue::from_str(&origin) {
                response
                    .headers_mut()
                    .insert(header::ACCESS_CONTROL_ALLOW_ORIGIN, value);
            }
        }
        if preflight {
            response.headers_mut().insert(
                header::ACCESS_CONTROL_ALLOW_METHODS,
                HeaderValue::from_static("GET, POST"),
            );
            response.headers_mut().insert(
                header::ACCESS_CONTROL_ALLOW_HEADERS,
                HeaderValue::from_static("Content-Type"),
            );
        }
    }
    response
}

/// Exact host match. A suffix such as `localhost.evil.example` is rejected.
fn is_allowed_origin(origin: &str) -> bool {
    let Some(rest) = origin.strip_prefix("http://") else {
        return false;
    };
    if rest.is_empty()
        || rest.contains('/')
        || rest.contains('?')
        || rest.contains('#')
    {
        return false;
    }
    let host = match rest.rsplit_once(':') {
        Some((host, port)) => {
            if port.is_empty() || !port.bytes().all(|byte| byte.is_ascii_digit()) {
                return false;
            }
            host
        }
        None => rest,
    };
    host == "localhost" || host == "127.0.0.1"
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::body::Body;
    use axum::http::{header, Request, StatusCode};
    use newton_backends::BackendRegistry;
    use newton_core::HardwareInfo;
    use newton_models::ModelStore;
    use std::time::{SystemTime, UNIX_EPOCH};
    use tower::ServiceExt;

    fn test_state() -> (Arc<AppState>, std::path::PathBuf) {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/test-tmp");
        std::fs::create_dir_all(&dir).unwrap();
        let unique = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let db_path = dir.join(format!("newton-desktop-{}-{unique}.db", std::process::id()));
        let store = ModelStore::open(&db_path).unwrap();
        (
            Arc::new(AppState::new(
                HardwareInfo::default(),
                BackendRegistry::new(),
                store,
            )),
            db_path,
        )
    }

    fn preflight(origin: &str) -> Request<Body> {
        Request::builder()
            .method("OPTIONS")
            .uri("/v1/newton/engine")
            .header(header::ORIGIN, origin)
            .header(header::ACCESS_CONTROL_REQUEST_METHOD, "GET")
            .body(Body::empty())
            .unwrap()
    }

    #[tokio::test]
    async fn desktop_shell_is_served_at_the_root() {
        let (state, db_path) = test_state();
        let response = app(state)
            .oneshot(Request::builder().uri("/").body(Body::empty()).unwrap())
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(
            response.headers()[header::CONTENT_TYPE],
            "text/html; charset=utf-8"
        );
        let body = axum::body::to_bytes(response.into_body(), 1024 * 1024)
            .await
            .unwrap();
        let html = String::from_utf8_lossy(&body);
        assert!(html.contains("Newton"));
        assert!(html.contains("/app.js"));

        let _ = std::fs::remove_file(&db_path);
        let _ = std::fs::remove_file(format!("{}-wal", db_path.display()));
        let _ = std::fs::remove_file(format!("{}-shm", db_path.display()));
    }

    #[tokio::test]
    async fn catalog_panel_script_is_served_before_app_js() {
        let (state, db_path) = test_state();

        let response = app(Arc::clone(&state))
            .oneshot(
                Request::builder()
                    .uri("/catalog-panel.js")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(
            response.headers()[header::CONTENT_TYPE],
            "text/javascript; charset=utf-8"
        );
        let body = axum::body::to_bytes(response.into_body(), 1024 * 1024)
            .await
            .unwrap();
        assert!(String::from_utf8_lossy(&body).contains("catalogRunHtml"));

        let response = app(state)
            .oneshot(Request::builder().uri("/").body(Body::empty()).unwrap())
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let body = axum::body::to_bytes(response.into_body(), 1024 * 1024)
            .await
            .unwrap();
        let html = String::from_utf8_lossy(&body);
        let panel = html
            .find("<script src=\"/catalog-panel.js\"></script>")
            .expect("index.html must load /catalog-panel.js");
        let app_js = html
            .find("<script src=\"/app.js\"></script>")
            .expect("index.html must load /app.js");
        assert!(
            panel < app_js,
            "index.html must load /catalog-panel.js before /app.js"
        );

        let _ = std::fs::remove_file(&db_path);
        let _ = std::fs::remove_file(format!("{}-wal", db_path.display()));
        let _ = std::fs::remove_file(format!("{}-shm", db_path.display()));
    }

    async fn cors_for(state: Arc<AppState>, origin: &str) -> axum::response::Response {
        app(state).oneshot(preflight(origin)).await.unwrap()
    }

    fn terminal_request(headers: &[(&str, &str)]) -> Request<Body> {
        let mut builder = Request::builder()
            .method("POST")
            .uri("/v1/newton/terminal/run")
            .header(header::HOST, "127.0.0.1:8422")
            .header(header::CONTENT_TYPE, "application/json");
        for (name, value) in headers {
            builder = builder.header(*name, *value);
        }
        // An empty command stops after the guard and never starts a shell.
        builder.body(Body::from(r#"{"command":""}"#)).unwrap()
    }

    async fn terminal_answer(state: Arc<AppState>, headers: &[(&str, &str)]) -> (StatusCode, serde_json::Value) {
        let response = app(state)
            .oneshot(terminal_request(headers))
            .await
            .unwrap();
        let status = response.status();
        let bytes = axum::body::to_bytes(response.into_body(), 64 * 1024)
            .await
            .unwrap();
        let body = serde_json::from_slice(&bytes).unwrap_or(serde_json::Value::Null);
        (status, body)
    }

    fn session_cookie() -> String {
        format!("newton_terminal={}", crate::routes::terminal_token())
    }

    #[tokio::test]
    async fn terminal_guard_needs_the_app_cookie() {
        let (state, db_path) = test_state();
        let (status, body) = terminal_answer(state, &[]).await;
        assert_eq!(status, StatusCode::FORBIDDEN);
        assert_eq!(body["error"]["code"], "terminal_locked");
        let _ = std::fs::remove_file(&db_path);
    }

    #[tokio::test]
    async fn terminal_guard_accepts_the_app_cookie_and_origin() {
        let (state, db_path) = test_state();
        let cookie = session_cookie();
        let (status, body) = terminal_answer(
            state,
            &[
                ("cookie", cookie.as_str()),
                ("origin", "http://127.0.0.1:8422"),
                ("sec-fetch-site", "same-origin"),
            ],
        )
        .await;
        // The guard passed: the empty command is rejected by the handler itself.
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert_eq!(body["error"]["code"], "bad_request");
        let _ = std::fs::remove_file(&db_path);
    }

    #[tokio::test]
    async fn terminal_guard_rejects_a_foreign_origin() {
        let (state, db_path) = test_state();
        let cookie = session_cookie();
        let (status, body) = terminal_answer(
            state,
            &[("cookie", cookie.as_str()), ("origin", "http://localhost:5173")],
        )
        .await;
        assert_eq!(status, StatusCode::FORBIDDEN);
        assert_eq!(body["error"]["code"], "terminal_locked");
        let _ = std::fs::remove_file(&db_path);
    }

    #[tokio::test]
    async fn terminal_guard_rejects_a_cross_site_fetch() {
        let (state, db_path) = test_state();
        let cookie = session_cookie();
        let (status, body) = terminal_answer(
            state,
            &[("cookie", cookie.as_str()), ("sec-fetch-site", "cross-site")],
        )
        .await;
        assert_eq!(status, StatusCode::FORBIDDEN);
        assert_eq!(body["error"]["code"], "terminal_locked");
        let _ = std::fs::remove_file(&db_path);
    }

    #[tokio::test]
    async fn terminal_guard_rejects_a_foreign_host() {
        let (state, db_path) = test_state();
        let cookie = session_cookie();
        let response = app(state)
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/newton/terminal/run")
                    .header(header::HOST, "evil.example")
                    .header(header::COOKIE, cookie)
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(r#"{"command":""}"#))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::FORBIDDEN);
        let _ = std::fs::remove_file(&db_path);
    }

    #[tokio::test]
    async fn desktop_shell_sets_the_terminal_cookie() {
        let (state, db_path) = test_state();
        let response = app(state)
            .oneshot(Request::builder().uri("/").body(Body::empty()).unwrap())
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let cookie = response.headers()[header::SET_COOKIE]
            .to_str()
            .unwrap()
            .to_string();
        assert!(cookie.starts_with("newton_terminal="));
        assert!(cookie.contains("HttpOnly"));
        assert!(cookie.contains("SameSite=Strict"));
        let _ = std::fs::remove_file(&db_path);
    }

    #[tokio::test]
    async fn dev_cors_echoes_the_exact_loopback_origin() {
        let (state, db_path) = test_state();
        let response = cors_for(state.clone(), "http://localhost:5173").await;
        assert_eq!(response.status(), StatusCode::NO_CONTENT);
        assert_eq!(
            response.headers()[header::ACCESS_CONTROL_ALLOW_ORIGIN],
            "http://localhost:5173"
        );
        assert_eq!(response.headers()[header::VARY], "Origin");
        assert_eq!(
            response.headers()[header::ACCESS_CONTROL_ALLOW_METHODS],
            "GET, POST"
        );
        assert_eq!(
            response.headers()[header::ACCESS_CONTROL_ALLOW_HEADERS],
            "Content-Type"
        );
        assert!(response
            .headers()
            .get(header::ACCESS_CONTROL_ALLOW_CREDENTIALS)
            .is_none());

        let ip = cors_for(state.clone(), "http://127.0.0.1:5173").await;
        assert_eq!(
            ip.headers()[header::ACCESS_CONTROL_ALLOW_ORIGIN],
            "http://127.0.0.1:5173"
        );

        let https = cors_for(state.clone(), "https://evil.example").await;
        assert!(
            https
                .headers()
                .get(header::ACCESS_CONTROL_ALLOW_ORIGIN)
                .is_none(),
            "https is not a dev origin"
        );

        let suffix = cors_for(state.clone(), "http://localhost.evil.example").await;
        assert!(
            suffix
                .headers()
                .get(header::ACCESS_CONTROL_ALLOW_ORIGIN)
                .is_none(),
            "the host check must be exact, not a suffix match"
        );

        let path = cors_for(state, "http://localhost:5173/path").await;
        assert!(
            path.headers()
                .get(header::ACCESS_CONTROL_ALLOW_ORIGIN)
                .is_none(),
            "an origin must not carry a path"
        );

        let _ = std::fs::remove_file(&db_path);
        let _ = std::fs::remove_file(format!("{}-wal", db_path.display()));
        let _ = std::fs::remove_file(format!("{}-shm", db_path.display()));
    }
}

pub async fn serve(state: Arc<AppState>, address: SocketAddr) -> std::io::Result<()> {
    let listener = tokio::net::TcpListener::bind(address).await?;
    axum::serve(listener, app(state))
        .with_graceful_shutdown(async {
            let _ = tokio::signal::ctrl_c().await;
        })
        .await
}
