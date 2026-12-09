// SPDX-License-Identifier: Apache-2.0
//! The real store snapshot and restore and the real migrator `liam upgrade`
//! uses, on a temp store with mock models and a key file, so nothing downloads
//! and no Keychain is read.

mod support;

use std::future::Future;
use std::path::Path;
use std::sync::{Mutex, MutexGuard, PoisonError};

use liam_daemon::upgrade::{LiveStore, Migrator, ProcessMigrator, Store};
use liam_store::{DefaultGraph, GraphConfig, NewNode, NodeId};
use support::{fixture, insert_logged, DIMS};

/// The migrator starts a child itself, which would keep another test's open
/// log locked until it execs, so these tests run one at a time.
static ONE_AT_A_TIME: Mutex<()> = Mutex::new(());

fn one_at_a_time() -> MutexGuard<'static, ()> {
    ONE_AT_A_TIME.lock().unwrap_or_else(PoisonError::into_inner)
}

fn block_on<T>(future: impl Future<Output = T>) -> T {
    tokio::runtime::Runtime::new().unwrap().block_on(future)
}

/// A store with one logged memory and a config that reaches it offline.
async fn offline_store(dir: &Path) -> NodeId {
    let alpha = fixture(dir).await;
    std::fs::write(
        dir.join("liam.toml"),
        format!(
            "embedding_dims = {DIMS}\ndatabase_path = \"{0}/liam.db\"\nlog_file = \"\"\n\
             [embedder]\nprovider = \"mock\"\n\
             [encryption]\nmaster_key = \"file\"\nkey_file = \"{0}/master.key\"\n",
            dir.display()
        ),
    )
    .unwrap();
    alpha
}

async fn open_plain(dir: &Path) -> DefaultGraph {
    DefaultGraph::open(
        dir.join("liam.db").to_str().unwrap(),
        GraphConfig::new(DIMS),
    )
    .await
    .unwrap()
}

async fn holds(dir: &Path, id: &NodeId) -> bool {
    let store = open_plain(dir).await;
    store.get(id, store.now()).await.unwrap().is_some()
}

#[test]
fn a_restore_puts_back_the_store_as_the_snapshot_held_it() {
    // Arrange
    let _serial = one_at_a_time();
    let dir = tempfile::tempdir().unwrap();
    let alpha = block_on(offline_store(dir.path()));
    let live = LiveStore::new(dir.path().join("liam.toml"));
    let snapshot = dir.path().join("snapshot");
    live.snapshot(&snapshot).unwrap();
    let stray = block_on(async {
        open_plain(dir.path())
            .await
            .insert(NewNode::now("fact", "label", "written after the snapshot"))
            .await
            .unwrap()
    });
    assert!(block_on(holds(dir.path(), &stray)));

    // Act
    live.restore(&snapshot).unwrap();

    // Assert
    assert!(block_on(holds(dir.path(), &alpha)));
    assert!(!block_on(holds(dir.path(), &stray)));
}

#[test]
fn a_restore_also_puts_back_the_event_log_as_the_snapshot_held_it() {
    // Arrange
    let _serial = one_at_a_time();
    let dir = tempfile::tempdir().unwrap();
    let alpha = block_on(offline_store(dir.path()));
    let live = LiveStore::new(dir.path().join("liam.toml"));
    let snapshot = dir.path().join("snapshot");
    live.snapshot(&snapshot).unwrap();
    let stray = block_on(insert_logged(dir.path(), "logged after the snapshot"));
    assert!(block_on(holds(dir.path(), &stray)));

    // Act
    live.restore(&snapshot).unwrap();

    // Assert
    assert!(block_on(holds(dir.path(), &alpha)));
    assert!(!block_on(holds(dir.path(), &stray)));
}

#[test]
fn the_migrator_runs_the_binary_and_leaves_the_store_as_it_was() {
    // Arrange
    let _serial = one_at_a_time();
    let dir = tempfile::tempdir().unwrap();
    let alpha = block_on(offline_store(dir.path()));
    let migrator = ProcessMigrator::new(
        env!("CARGO_BIN_EXE_liam").into(),
        dir.path().join("liam.toml"),
    );

    // Act
    let result = migrator.migrate();

    // Assert
    result.unwrap();
    assert!(block_on(holds(dir.path(), &alpha)));
}

#[test]
fn the_migrator_reports_a_binary_that_cannot_run() {
    // Arrange
    let _serial = one_at_a_time();
    let dir = tempfile::tempdir().unwrap();
    let migrator = ProcessMigrator::new(
        dir.path().join("no-such-liam"),
        dir.path().join("liam.toml"),
    );

    // Act
    let error = migrator.migrate().unwrap_err();

    // Assert
    assert!(error.to_string().contains("could not run"), "{error:#}");
}

#[test]
fn a_store_that_was_never_started_snapshots_to_an_empty_folder() {
    // Arrange
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(
        dir.path().join("liam.toml"),
        format!(
            "embedding_dims = {DIMS}\ndatabase_path = \"{}/liam.db\"\n",
            dir.path().display()
        ),
    )
    .unwrap();
    let live = LiveStore::new(dir.path().join("liam.toml"));
    let snapshot = dir.path().join("snapshot");

    // Act
    live.snapshot(&snapshot).unwrap();

    // Assert
    assert!(snapshot.is_dir());
    assert_eq!(std::fs::read_dir(&snapshot).unwrap().count(), 0);
}

#[test]
fn restoring_a_folder_with_no_snapshot_changes_nothing() {
    // Arrange
    let _serial = one_at_a_time();
    let dir = tempfile::tempdir().unwrap();
    let alpha = block_on(offline_store(dir.path()));
    let live = LiveStore::new(dir.path().join("liam.toml"));
    let empty = dir.path().join("empty");
    std::fs::create_dir(&empty).unwrap();

    // Act
    live.restore(&empty).unwrap();

    // Assert
    assert!(block_on(holds(dir.path(), &alpha)));
}
