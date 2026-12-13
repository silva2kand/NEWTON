//! The desktop shell that `newtond` serves at `/`. The files live in
//! `newton-desktop/` and are embedded, so the binary has no runtime asset path.

use axum::http::{header, HeaderValue};
use axum::response::{IntoResponse, Response};

const INDEX: &str = include_str!("../../../newton-desktop/index.html");
const SCRIPT: &str = include_str!("../../../newton-desktop/app.js");
const CATALOG_PANEL: &str = include_str!("../../../newton-desktop/catalog-panel.js");
const ENGINE_BUTTONS: &str = include_str!("../../../newton-desktop/engine-buttons.js");
const MODEL_TABLE: &str = include_str!("../../../newton-desktop/model-table.js");
const STYLES: &str = include_str!("../../../newton-desktop/styles.css");

pub async fn index() -> Response {
    let mut response = asset(INDEX, "text/html; charset=utf-8");
    // The terminal route requires this per-process token. HttpOnly keeps it
    // away from page scripts; SameSite=Strict keeps it off cross-site requests.
    let cookie = format!(
        "newton_terminal={}; HttpOnly; SameSite=Strict; Path=/",
        crate::routes::terminal_token()
    );
    if let Ok(value) = HeaderValue::from_str(&cookie) {
        response.headers_mut().insert(header::SET_COOKIE, value);
    }
    response
}

pub async fn script() -> Response {
    asset(SCRIPT, "text/javascript; charset=utf-8")
}

pub async fn catalog_panel() -> Response {
    asset(CATALOG_PANEL, "text/javascript; charset=utf-8")
}

pub async fn engine_buttons() -> Response {
    asset(ENGINE_BUTTONS, "text/javascript; charset=utf-8")
}

pub async fn model_table() -> Response {
    asset(MODEL_TABLE, "text/javascript; charset=utf-8")
}

pub async fn styles() -> Response {
    asset(STYLES, "text/css; charset=utf-8")
}

fn asset(body: &'static str, content_type: &'static str) -> Response {
    let mut response = body.into_response();
    response
        .headers_mut()
        .insert(header::CONTENT_TYPE, HeaderValue::from_static(content_type));
    response
        .headers_mut()
        .insert(header::CACHE_CONTROL, HeaderValue::from_static("no-store"));
    response
}
