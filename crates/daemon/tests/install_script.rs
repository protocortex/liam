// SPDX-License-Identifier: Apache-2.0
//! `packaging/install.sh` over an unpacked tarball of stub binaries, in a
//! scratch home, so an upgrade over an old config is exercised without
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

fn install(dir: &Path, home: &Path) -> Vec<String> {
    let src = unpacked_tarball(dir);
    let log = dir.join("calls.log");
    let output = Command::new("sh")
        .arg(src.join("install.sh"))
        .args(["--no-launchd", "--prefix"])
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
fn an_existing_config_is_migrated_before_the_models_are_fetched() {
    // Arrange
    let dir = tempfile::tempdir().unwrap();
    let home = dir.path().join("home");
    std::fs::create_dir_all(home.join(".liam")).unwrap();
    std::fs::write(
        home.join(".liam/liam.toml"),
        "[extraction]\nprovider = \"local\"\n",
    )
    .unwrap();

    // Act
    let calls = install(dir.path(), &home);

    // Assert
    let config = home.join(".liam/liam.toml");
    assert_eq!(
        calls,
        [
            format!("liam upgrade --config-only --config {}", config.display()),
            format!("liam fetch-models --config {}", config.display()),
        ]
    );
}

#[test]
fn a_fresh_install_writes_the_shipped_config_and_has_nothing_to_migrate() {
    // Arrange
    let dir = tempfile::tempdir().unwrap();
    let home = dir.path().join("home");
    std::fs::create_dir_all(&home).unwrap();

    // Act
    let calls = install(dir.path(), &home);

    // Assert
    assert_eq!(calls.len(), 1, "{calls:?}");
    assert!(calls[0].starts_with("liam fetch-models"));
}
