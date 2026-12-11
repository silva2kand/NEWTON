//! Shared test support. One temp root, never the system temp directory.

use std::path::PathBuf;

/// A directory under `target/test-tmp`, created if needed. Every test keeps
/// its files here, so the system temp directory is never used.
pub fn test_tempdir(name: &str) -> PathBuf {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../target/test-tmp")
        .join(name);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}
