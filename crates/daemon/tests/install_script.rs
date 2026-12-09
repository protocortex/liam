// SPDX-License-Identifier: Apache-2.0
//! `packaging/install.sh` over an unpacked tarball of stub binaries, in a
//! scratch home, so what it asks `liam setup` to do is checked without
//! installing anything real.

use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::Command;

/// A stub that appends its arguments to a call log and succeeds.
const STUB: &str = "#!/bin/sh\necho \"$(basename \"$0\") $*\" >> \"$CALL_LOG\"\n";

fn script() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../packaging/install.sh")
}

fn unpacked_tarball(dir: &Path) -> PathBuf {
    let src = dir.join("tarball");
    std::fs::create_dir(&src).unwrap();
    for binary in ["liamd", "liam"] {
        let path = src.join(binary);
        std::fs::write(&path, STUB).unwrap();
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755)).unwrap();
    }
    std::fs::copy(script(), src.join("install.sh")).unwrap();
    std::fs::write(src.join("liam.toml"), "# shipped config\n").unwrap();
    src
}

fn install(dir: &Path, home: &Path, extra: &[&str]) -> Vec<String> {
    let src = unpacked_tarball(dir);
    let log = dir.join("calls.log");
    let output = Command::new("sh")
        .arg(src.join("install.sh"))
        .args(extra)
        .arg("--prefix")
        .arg(dir.join("bin"))
        .env("HOME", home)
        .env("CALL_LOG", &log)
        .env("LIAM_PLATFORM_OVERRIDE", "Darwin/arm64")
        .output()
        .expect("run install.sh");
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    std::fs::read_to_string(&log)
        .unwrap_or_default()
        .lines()
        .map(str::to_owned)
        .collect()
}

#[test]
fn install_copies_the_binaries_then_hands_the_rest_to_setup() {
    // Arrange
    let dir = tempfile::tempdir().unwrap();
    let home = dir.path().join("home");
    std::fs::create_dir_all(&home).unwrap();

    // Act
    let calls = install(dir.path(), &home, &[]);

    // Assert
    let bin = dir.path().join("bin");
    assert_eq!(
        calls,
        [format!(
            "liam setup --receipt script --bin-dir {}",
            bin.display()
        )]
    );
    assert!(bin.join("liamd").is_file());
    assert!(bin.join("liam").is_file());
}

#[test]
fn skip_models_passes_no_model_to_setup() {
    // Arrange
    let dir = tempfile::tempdir().unwrap();
    let home = dir.path().join("home");
    std::fs::create_dir_all(&home).unwrap();

    // Act
    let calls = install(dir.path(), &home, &["--skip-models"]);

    // Assert
    let bin = dir.path().join("bin");
    assert_eq!(
        calls,
        [format!(
            "liam setup --receipt script --bin-dir {} --no-model",
            bin.display()
        )]
    );
}

#[test]
fn install_leaves_the_home_to_setup_and_never_writes_the_config_or_the_job() {
    // Arrange
    let dir = tempfile::tempdir().unwrap();
    let home = dir.path().join("home");
    std::fs::create_dir_all(&home).unwrap();

    // Act
    install(dir.path(), &home, &[]);

    // Assert
    assert!(!home.join(".liam").exists());
    assert!(!home.join("Library").exists());
}
