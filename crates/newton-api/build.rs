use std::path::PathBuf;
use std::process::Command;

fn main() {
    let source = PathBuf::from("tests/support/stubborn_backend.rs");
    let out_dir = PathBuf::from(std::env::var("OUT_DIR").expect("OUT_DIR"));
    let target = out_dir.join(format!(
        "newton-stubborn-backend{}",
        std::env::consts::EXE_SUFFIX
    ));
    let rustc = std::env::var("RUSTC").unwrap_or_else(|_| "rustc".to_string());
    let mut command = Command::new(rustc);
    command
        .args([
            "--edition",
            "2021",
            "-O",
            "-C",
            "debuginfo=0",
            "--crate-name",
            "newton_stubborn_backend",
        ])
        .arg(&source)
        .arg("-o")
        .arg(&target);
    // The nested compiler must not join Cargo's jobserver. Keep the linker's
    // temporary files in OUT_DIR, where the build script can write them.
    command.env_remove("CARGO_MAKEFLAGS");
    command.env_remove("CARGO_ENCODED_RUSTFLAGS");
    command.env_remove("RUSTFLAGS");
    command.env("TMP", &out_dir);
    command.env("TEMP", &out_dir);
    command.env("TMPDIR", &out_dir);
    let status = command
        .status()
        .expect("run rustc for the stubborn backend helper");
    assert!(status.success(), "the stubborn backend helper must compile");
    println!("cargo:rerun-if-changed={}", source.display());
}
