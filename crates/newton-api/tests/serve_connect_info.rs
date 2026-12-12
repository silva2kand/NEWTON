//! The token gate must see the peer address that the real server gets from the
//! socket. The unit tests insert `ConnectInfo` by hand, so this test starts
//! `serve_on` and talks to it over TCP.

use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::path::Path;
use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use newton_api::{serve_on, AppState};
use newton_backends::BackendRegistry;
use newton_core::HardwareInfo;
use newton_models::ModelStore;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};

fn state_with_token(token: &str) -> (Arc<AppState>, std::path::PathBuf) {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/test-tmp");
    std::fs::create_dir_all(&dir).unwrap();
    let unique = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let db_path = dir.join(format!("newton-{}-{unique}.db", std::process::id()));
    let store = ModelStore::open(&db_path).unwrap();
    let state = AppState::new(
        HardwareInfo::default(),
        BackendRegistry::new(),
        store,
        Some(token.to_string()),
    );
    (Arc::new(state), db_path)
}

/// The address this computer uses for outbound traffic. A connection from it
/// does not come from loopback, so it looks like another computer. The UDP
/// connect sends no packets; it only asks the OS for the route.
async fn lan_address() -> Option<Ipv4Addr> {
    let socket = tokio::net::UdpSocket::bind((Ipv4Addr::UNSPECIFIED, 0))
        .await
        .ok()?;
    socket.connect((Ipv4Addr::new(8, 8, 8, 8), 80)).await.ok()?;
    match socket.local_addr().ok()?.ip() {
        IpAddr::V4(ip) if !ip.is_loopback() && !ip.is_unspecified() => Some(ip),
        _ => None,
    }
}

fn remove_db(db_path: &Path) {
    for suffix in ["", "-wal", "-shm"] {
        let _ = std::fs::remove_file(format!("{}{suffix}", db_path.display()));
    }
}

async fn status(address: SocketAddr, token: Option<&str>) -> u16 {
    let mut stream = TcpStream::connect(address)
        .await
        .unwrap_or_else(|error| panic!("connect to {address}: {error}"));
    let auth = token
        .map(|token| format!("Authorization: Bearer {token}\r\n"))
        .unwrap_or_default();
    let request =
        format!("GET /v1/models HTTP/1.1\r\nHost: {address}\r\n{auth}Connection: close\r\n\r\n");
    stream.write_all(request.as_bytes()).await.unwrap();
    let mut response = String::new();
    tokio::time::timeout(
        Duration::from_secs(10),
        stream.read_to_string(&mut response),
    )
    .await
    .expect("the server must close the response")
    .unwrap();
    response
        .split_whitespace()
        .nth(1)
        .and_then(|code| code.parse().ok())
        .unwrap_or_else(|| panic!("no status code in {response:?}"))
}

#[tokio::test]
async fn serve_uses_the_real_peer_address_for_the_token_gate() {
    let (state, db_path) = state_with_token("secret");

    // A real loopback listener reports 127.0.0.1, so the bundled UI needs no
    // token.
    let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).await.unwrap();
    let port = listener.local_addr().unwrap().port();
    let loopback = tokio::spawn(serve_on(Arc::clone(&state), listener));
    let address = SocketAddr::from((Ipv4Addr::LOCALHOST, port));
    assert_eq!(status(address, None).await, 200);

    // A connection from this computer's LAN address is not loopback, so the
    // server must ask for the token. An offline machine has no such address.
    let Some(lan) = lan_address().await else {
        eprintln!(
            "SKIP: no non-loopback IPv4 address on this computer, so the remote half did not run"
        );
        loopback.abort();
        remove_db(&db_path);
        return;
    };
    // Windows Firewall may prompt for a listener on 0.0.0.0.
    let listener = TcpListener::bind((Ipv4Addr::UNSPECIFIED, 0)).await.unwrap();
    let port = listener.local_addr().unwrap().port();
    let remote = tokio::spawn(serve_on(state, listener));
    let address = SocketAddr::from((lan, port));
    assert_eq!(status(address, None).await, 401);
    assert_eq!(status(address, Some("secret")).await, 200);

    loopback.abort();
    remote.abort();
    remove_db(&db_path);
}
