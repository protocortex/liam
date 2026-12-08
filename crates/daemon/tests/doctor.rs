// SPDX-License-Identifier: Apache-2.0
//! `liam doctor` over scratch stores, with the keychain injected.

mod support;

use std::path::Path;
use std::sync::Arc;

use liam_daemon::config::Config;
use liam_daemon::doctor::{run, DaemonCheck, Report};
use liam_daemon::encrypt_log::encrypt_log;
use liam_log::crypto::{KeychainItems, LockedKeychain, MemoryKeychain};
use support::v011::V011Store;
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::net::UnixListener;

const KEYCHAIN_SOURCE: &str = "[encryption]\nmaster_key = \"keychain\"\n";

fn memory_keychain() -> Arc<dyn KeychainItems> {
    Arc::new(MemoryKeychain::default())
}

/// A store sealed under `keychain`, as `liam upgrade` leaves it.
async fn sealed_store(dir: &Path, keychain: &Arc<dyn KeychainItems>) -> V011Store {
    let store = V011Store::build(dir, 2, KEYCHAIN_SOURCE).await;
    let config = Config::load(&store.config_path).unwrap();
    encrypt_log(&config, &store.database, &store.log_dir, keychain)
        .await
        .unwrap();
    store
}

fn failed(report: &Report) -> Vec<&'static str> {
    report
        .checks
        .iter()
        .filter(|check| check.result.is_err())
        .map(|check| check.name)
        .collect()
}

#[tokio::test]
async fn a_sealed_store_passes_every_check() {
    // Arrange
    let dir = tempfile::tempdir().unwrap();
    let keychain = memory_keychain();
    let store = sealed_store(dir.path(), &keychain).await;

    // Act
    let report = run(&store.config_path, &keychain, DaemonCheck::Skip).await;

    // Assert
    assert!(report.passed(), "{}", report.render());
    let names: Vec<_> = report.checks.iter().map(|check| check.name).collect();
    assert_eq!(names, ["config", "store", "key", "log"]);
}

#[tokio::test]
async fn a_config_that_does_not_load_stops_the_other_checks() {
    // Arrange
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("liam.toml");
    std::fs::write(&path, "[extraction]\nprovider = \"local\"\n").unwrap();

    // Act
    let report = run(&path, &memory_keychain(), DaemonCheck::Skip).await;

    // Assert
    assert_eq!(failed(&report), ["config"]);
    assert_eq!(report.checks.len(), 1);
}

#[tokio::test]
async fn a_plaintext_log_fails_and_names_the_upgrade_command() {
    // Arrange
    let dir = tempfile::tempdir().unwrap();
    let store = V011Store::build(dir.path(), 1, "").await;

    // Act
    let report = run(&store.config_path, &memory_keychain(), DaemonCheck::Skip).await;

    // Assert
    assert_eq!(failed(&report), ["log"]);
    assert!(
        report.render().contains("liam upgrade"),
        "{}",
        report.render()
    );
}

#[tokio::test]
async fn a_locked_keychain_fails_the_log_check() {
    // Arrange
    let dir = tempfile::tempdir().unwrap();
    let store = sealed_store(dir.path(), &memory_keychain()).await;
    let locked: Arc<dyn KeychainItems> = Arc::new(LockedKeychain::default());

    // Act
    let report = run(&store.config_path, &locked, DaemonCheck::Skip).await;

    // Assert
    assert_eq!(failed(&report), ["log"]);
    assert!(
        report.render().contains("keychain is locked"),
        "{}",
        report.render()
    );
}

#[tokio::test]
async fn a_missing_store_is_reported_as_new_not_created() {
    // Arrange
    let dir = tempfile::tempdir().unwrap();
    let store = V011Store::build(dir.path(), 0, "").await;

    // Act
    let report = run(&store.config_path, &memory_keychain(), DaemonCheck::Skip).await;

    // Assert
    assert!(report.passed(), "{}", report.render());
    assert!(!store.database.exists());
    assert!(!store.log_dir.exists());
}

/// A listener that accepts connections and holds them without ever answering.
fn silent_listener(socket: &Path) -> tokio::task::JoinHandle<()> {
    let listener = UnixListener::bind(socket).unwrap();
    tokio::spawn(async move {
        let mut held = Vec::new();
        while let Ok((stream, _)) = listener.accept().await {
            held.push(stream);
        }
    })
}

/// A listener that answers every request that carries an id with an empty
/// result, which is all the health probe's handshake needs.
fn ready_listener(socket: &Path) -> tokio::task::JoinHandle<()> {
    let listener = UnixListener::bind(socket).unwrap();
    tokio::spawn(async move {
        while let Ok((stream, _)) = listener.accept().await {
            tokio::spawn(async move {
                let (read, mut write) = stream.into_split();
                let mut lines = BufReader::new(read).lines();
                while let Ok(Some(line)) = lines.next_line().await {
                    let request: serde_json::Value = serde_json::from_str(&line).unwrap();
                    if let Some(id) = request.get("id") {
                        let reply = serde_json::json!({"jsonrpc": "2.0", "id": id, "result": {}});
                        let _ = write.write_all(format!("{reply}\n").as_bytes()).await;
                    }
                }
            });
        }
    })
}

#[tokio::test]
async fn the_daemon_check_fails_without_a_socket() {
    // Arrange
    let dir = tempfile::tempdir().unwrap();
    let store = V011Store::build(dir.path(), 0, "").await;

    // Act
    let report = run(&store.config_path, &memory_keychain(), DaemonCheck::Probe).await;

    // Assert
    assert_eq!(failed(&report), ["daemon"]);
}

#[tokio::test]
async fn the_daemon_check_fails_against_a_listener_that_never_answers() {
    // Arrange
    let dir = tempfile::tempdir().unwrap();
    let store = V011Store::build(dir.path(), 0, "").await;
    let _listener = silent_listener(&dir.path().join("liamd.sock"));

    // Act
    let report = run(&store.config_path, &memory_keychain(), DaemonCheck::Probe).await;

    // Assert
    assert_eq!(failed(&report), ["daemon"], "{}", report.render());
}

#[tokio::test]
async fn the_daemon_check_reports_ready_against_a_server_that_answers() {
    // Arrange
    let dir = tempfile::tempdir().unwrap();
    let store = V011Store::build(dir.path(), 0, "").await;
    let _listener = ready_listener(&dir.path().join("liamd.sock"));

    // Act
    let report = run(&store.config_path, &memory_keychain(), DaemonCheck::Probe).await;

    // Assert
    assert!(report.passed(), "{}", report.render());
    assert!(
        report.render().contains("daemon: ready"),
        "{}",
        report.render()
    );
}

#[tokio::test]
async fn a_plaintext_log_fails_the_check_and_the_check_writes_nothing() {
    // Arrange: a v0.1 log, with a key source named in the config
    let dir = tempfile::tempdir().unwrap();
    let keychain = memory_keychain();
    let store = V011Store::build(dir.path(), 1, KEYCHAIN_SOURCE).await;

    // Act
    let report = run(&store.config_path, &keychain, DaemonCheck::Skip).await;

    // Assert
    assert_eq!(failed(&report), ["log"], "{}", report.render());
    assert!(!store.log_dir.join(liam_log::crypto::REGISTRY_FILE).exists());
}

#[tokio::test]
async fn a_passing_check_writes_no_stamp() {
    // Arrange
    let dir = tempfile::tempdir().unwrap();
    let keychain = memory_keychain();
    let store = sealed_store(dir.path(), &keychain).await;
    // Sealing opens the log, which stamps it; the check starts from no stamp.
    std::fs::remove_file(
        store
            .log_dir
            .join(liam_daemon::event_log::SEALED_STAMP_FILE),
    )
    .unwrap();

    // Act
    let report = run(&store.config_path, &keychain, DaemonCheck::Skip).await;

    // Assert
    assert!(report.passed(), "{}", report.render());
    assert!(!store
        .log_dir
        .join(liam_daemon::event_log::SEALED_STAMP_FILE)
        .exists());
}
