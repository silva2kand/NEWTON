//! The catalog panel is plain JS, shared by the browser and a Node test. This
//! test runs the Node test from cargo, so a panel text regression fails the
//! Rust suite without a browser. Node is required: the test fails, it never
//! skips.

use std::path::PathBuf;
use std::process::Command;

fn node_bin() -> Result<PathBuf, String> {
    let candidate = match std::env::var("NODE_BIN") {
        Ok(path) if !path.is_empty() => PathBuf::from(path),
        Ok(_) => return Err("NODE_BIN is empty; set it to a node binary".into()),
        Err(_) => PathBuf::from("node"),
    };
    match Command::new(&candidate).arg("--version").output() {
        Ok(output) if output.status.success() => Ok(candidate),
        _ => Err(format!(
            "node not found at {}; install Node or set NODE_BIN to a node binary",
            candidate.display()
        )),
    }
}

#[test]
fn catalog_panel_node_tests() {
    let node = node_bin().expect("node is required for catalog panel tests");
    let desktop = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../newton-desktop");
    let test_file = desktop.join("catalog-panel.test.js");
    let out = Command::new(node)
        .arg("--test")
        .arg(&test_file)
        .current_dir(&desktop)
        .output()
        .expect("failed to run node");
    if !out.status.success() {
        panic!(
            "catalog panel Node tests failed:\n{}\n{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
    }
}
