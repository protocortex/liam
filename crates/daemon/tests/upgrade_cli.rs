// SPDX-License-Identifier: Apache-2.0
//! `liam upgrade` and `liam doctor` as a person runs them: the real binary over
//! a fresh v0.1.1 store, on the mock embedder, with a key file instead of the
//! keychain and `--no-launchd` so no launchd job is touched.

mod support;

use std::path::Path;
use std::process::{Command, Output};

use support::v011::{V011Store, REMOVED_KEYS, SECRET_PREFIX};

fn liam(dir: &Path, args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_liam"))
        .args(args)
        .current_dir(dir)
        .env("HOME", dir)
        .env_remove("LIAM_CONFIG")
        .stdin(std::process::Stdio::null())
        .output()
        .expect("run liam")
}

fn text(bytes: &[u8]) -> String {
    String::from_utf8_lossy(bytes).into_owned()
}

fn key_file_config(dir: &Path) -> String {
    format!(
        "[encryption]\nmaster_key = \"file\"\nkey_file = \"{}/master.key\"\n{REMOVED_KEYS}",
        dir.display()
    )
}

#[tokio::test]
async fn upgrading_a_v011_store_encrypts_it_rebuilds_it_and_passes_doctor() {
    // Arrange
    let dir = tempfile::tempdir().unwrap();
    let store = V011Store::build(dir.path(), 3, &key_file_config(dir.path())).await;
    let config = store.config_path.to_str().unwrap();

    // Act
    let upgrade = liam(
        dir.path(),
        &["--config", config, "upgrade", "--yes", "--no-launchd"],
    );
    let doctor = liam(dir.path(), &["--config", config, "doctor"]);

    // Assert
    assert_eq!(upgrade.status.code(), Some(0), "{}", text(&upgrade.stderr));
    let report = text(&upgrade.stdout);
    assert!(
        report.contains("nodes: 3"),
        "the database was rebuilt: {report}"
    );
    assert!(report.contains("ok    log"), "doctor ran: {report}");
    assert!(report.contains("the plaintext backup is kept"), "{report}");
    let raw = store.raw_log();
    assert!(!raw
        .windows(SECRET_PREFIX.len())
        .any(|w| w == SECRET_PREFIX.as_bytes()));
    assert!(dir.path().join("backup-v0.1").join("liam.db").exists());
    let doctor_out = text(&doctor.stdout);
    assert!(doctor_out.contains("ok    store"), "{doctor_out}");
    assert!(doctor_out.contains("ok    key"), "{doctor_out}");
    assert!(doctor_out.contains("ok    log"), "{doctor_out}");
    assert!(
        doctor_out.contains("FAIL  daemon"),
        "no daemon runs: {doctor_out}"
    );
    assert_eq!(doctor.status.code(), Some(1));
}

#[tokio::test]
async fn a_second_upgrade_reports_nothing_to_do() {
    // Arrange
    let dir = tempfile::tempdir().unwrap();
    let store = V011Store::build(dir.path(), 1, &key_file_config(dir.path())).await;
    let config = store.config_path.to_str().unwrap();
    let args = ["--config", config, "upgrade", "--yes", "--no-launchd"];
    assert_eq!(liam(dir.path(), &args).status.code(), Some(0));

    // Act
    let again = liam(dir.path(), &args);

    // Assert
    assert_eq!(again.status.code(), Some(0), "{}", text(&again.stderr));
    assert!(text(&again.stdout).contains("nothing to upgrade"));
}

#[tokio::test]
async fn config_only_fixes_an_old_config_and_leaves_the_store_alone() {
    // Arrange
    let dir = tempfile::tempdir().unwrap();
    let store = V011Store::build(dir.path(), 1, &key_file_config(dir.path())).await;
    let config = store.config_path.to_str().unwrap();
    let before = store.raw_log();

    // Act
    let output = liam(
        dir.path(),
        &["--config", config, "upgrade", "--config-only"],
    );

    // Assert
    assert_eq!(output.status.code(), Some(0), "{}", text(&output.stderr));
    assert_eq!(store.raw_log(), before);
    let after = std::fs::read_to_string(&store.config_path).unwrap();
    assert!(!after.contains("llm"), "{after}");
    assert!(!dir.path().join("backup-v0.1").exists());
    let models = liam(dir.path(), &["--config", config, "stats"]);
    assert_eq!(models.status.code(), Some(0), "the config loads now");
}

#[tokio::test]
async fn liamd_refuses_a_plaintext_store_and_names_the_upgrade_command() {
    // Arrange: a v0.1.1 store with a config that loads and names no key source
    let dir = tempfile::tempdir().unwrap();
    let store = V011Store::build(dir.path(), 1, "").await;

    // Act
    let output = Command::new(env!("CARGO_BIN_EXE_liamd"))
        .args(["--config", store.config_path.to_str().unwrap(), "serve"])
        .current_dir(dir.path())
        .env("HOME", dir.path())
        .env_remove("LIAM_CONFIG")
        .stdin(std::process::Stdio::null())
        .output()
        .expect("run liamd");

    // Assert
    assert_eq!(output.status.code(), Some(1));
    let stderr = text(&output.stderr);
    assert!(stderr.contains("liam upgrade"), "{stderr}");
    assert!(!dir.path().join("liam.log").join("keys.json").exists());
}
