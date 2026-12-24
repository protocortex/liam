// SPDX-License-Identifier: Apache-2.0
//! The database file gives freed pages back to the file system, and a database
//! made without incremental auto-vacuum is converted when it is opened.

use std::os::unix::process::ExitStatusExt;
use std::path::{Path, PathBuf};
use std::process::Command;

use super::*;

const INCREMENTAL: i64 = 2;
const NODES: usize = 200;
/// Large enough that each node takes pages of its own.
const CONTENT_BYTES: usize = 8 * 1024;

const CHILD_DATABASE: &str = "LIAM_VACUUM_TEST_DATABASE";
const CHILD_LIMIT: &str = "LIAM_VACUUM_TEST_FILE_LIMIT";
const CHILD_DIES: &str = "LIAM_VACUUM_TEST_DIES";
const CHILD_TEST: &str = "graph::tests::vacuum::open_under_a_file_size_limit";

async fn open(path: &Path) -> DefaultGraph {
    DefaultGraph::open(path.to_str().unwrap(), GraphConfig::new(8))
        .await
        .unwrap()
}

async fn pragma(g: &DefaultGraph, name: &str) -> i64 {
    g.backend
        .query(&format!("PRAGMA {name}"), &[])
        .await
        .unwrap()[0]
        .get_i64(0)
        .unwrap()
}

async fn fill(g: &DefaultGraph) {
    for n in 0..NODES {
        g.insert(NewNode::now(
            "episode",
            format!("e{n}"),
            "x".repeat(CONTENT_BYTES),
        ))
        .await
        .unwrap();
    }
}

fn size(path: &Path) -> u64 {
    std::fs::metadata(path).unwrap().len()
}

/// A connection outside the store, to set up and inspect the file itself.
async fn raw(path: &Path) -> libsql::Connection {
    let database = libsql::Builder::new_local(path).build().await.unwrap();
    database.connect().unwrap()
}

async fn raw_text(path: &Path, sql: &str) -> String {
    let mut rows = raw(path).await.query(sql, ()).await.unwrap();
    let row = rows.next().await.unwrap().unwrap();
    match row.get_value(0).unwrap() {
        libsql::Value::Text(text) => text,
        libsql::Value::Integer(int) => int.to_string(),
        other => panic!("unexpected value {other:?}"),
    }
}

/// A filled store as an earlier release left it: WAL with auto-vacuum off.
async fn legacy_database(dir: &TempDir) -> PathBuf {
    let path = dir.path().join("legacy.db");
    fill(&open(&path).await).await;
    raw(&path)
        .await
        .execute_batch(
            "PRAGMA journal_mode = DELETE; PRAGMA auto_vacuum = NONE; VACUUM; \
             PRAGMA journal_mode = WAL;",
        )
        .await
        .unwrap();
    assert_eq!(raw_text(&path, "PRAGMA auto_vacuum").await, "0");
    path
}

#[tokio::test]
async fn a_new_file_database_uses_incremental_auto_vacuum() {
    // Arrange
    let dir = TempDir::new().unwrap();

    // Act
    let g = open(&dir.path().join("new.db")).await;

    // Assert
    assert_eq!(pragma(&g, "auto_vacuum").await, INCREMENTAL);
}

#[tokio::test]
async fn a_sweep_shrinks_the_database_file() {
    // Arrange
    let dir = TempDir::new().unwrap();
    let path = dir.path().join("sweep.db");
    let clock = Arc::new(FixedClock::new(Millis(1000)));
    let g =
        DefaultGraph::open_with_clock(path.to_str().unwrap(), GraphConfig::new(8), clock.clone())
            .await
            .unwrap();
    fill(&g).await;
    g.truncate_wal().await.unwrap();
    let before = size(&path);
    clock.set(Millis(1_000_000));

    // Act
    g.gc(&RetentionPolicy::keep("episode", Millis(1000)))
        .await
        .unwrap();

    // Assert
    let after = size(&path);
    assert!(after < before / 2, "{before} -> {after}");
    assert_eq!(pragma(&g, "freelist_count").await, 0);
}

#[tokio::test]
async fn a_scrub_returns_every_free_page() {
    // Arrange
    let dir = TempDir::new().unwrap();
    let g = open(&dir.path().join("scrub.db")).await;
    fill(&g).await;
    g.backend.execute("DELETE FROM nodes", &[]).await.unwrap();

    // Act
    let report = g.scrub().await.unwrap();

    // Assert
    assert_eq!(pragma(&g, "freelist_count").await, 0);
    assert!(report.bytes_after < report.bytes_before / 2, "{report:?}");
}

#[tokio::test]
async fn an_existing_database_is_converted_with_its_rows() {
    // Arrange
    let dir = TempDir::new().unwrap();
    let path = legacy_database(&dir).await;

    // Act
    let g = open(&path).await;

    // Assert
    assert_eq!(pragma(&g, "auto_vacuum").await, INCREMENTAL);
    assert_eq!(support::count(&g, "nodes").await, NODES as i64);
    assert_eq!(raw_text(&path, "PRAGMA integrity_check").await, "ok");
}

#[tokio::test]
async fn a_converted_database_is_not_rewritten_at_the_next_open() {
    // Arrange
    let dir = TempDir::new().unwrap();
    let path = legacy_database(&dir).await;
    let g = open(&path).await;
    g.backend.execute("DELETE FROM nodes", &[]).await.unwrap();
    let free = pragma(&g, "freelist_count").await;
    drop(g);

    // Act
    let g = open(&path).await;

    // Assert
    assert!(free > 0);
    assert_eq!(pragma(&g, "freelist_count").await, free);
}

/// The child half of the two tests below, run alone in a process of its own
/// because the limit applies to every file the process writes.
#[tokio::test]
#[ignore = "run by the conversion failure tests in a child process"]
async fn open_under_a_file_size_limit() {
    let Ok(path) = std::env::var(CHILD_DATABASE) else {
        return;
    };
    let limit: libc::rlim_t = std::env::var(CHILD_LIMIT).unwrap().parse().unwrap();
    let dies = std::env::var_os(CHILD_DIES).is_some();
    let limits = libc::rlimit {
        rlim_cur: limit,
        rlim_max: limit,
    };
    // SAFETY: both calls only change how this process is treated by the kernel,
    // and `limits` outlives the call that reads it.
    unsafe {
        if !dies {
            // A write past the limit then fails, as it does on a full disk.
            libc::signal(libc::SIGXFSZ, libc::SIG_IGN);
        }
        assert_eq!(libc::setrlimit(libc::RLIMIT_FSIZE, &limits), 0);
    }

    let g = open(Path::new(&path)).await;

    assert_eq!(support::count(&g, "nodes").await, NODES as i64);
    assert_eq!(pragma(&g, "auto_vacuum").await, 0);
}

fn open_in_child(path: &Path, limit: u64, dies: bool) -> std::process::ExitStatus {
    let mut child = Command::new(std::env::current_exe().unwrap());
    child
        .args(["--exact", CHILD_TEST, "--ignored", "--test-threads=1"])
        .env(CHILD_DATABASE, path)
        .env(CHILD_LIMIT, limit.to_string());
    if dies {
        child.env(CHILD_DIES, "1");
    }
    child.status().unwrap()
}

/// File size limits that stop the conversion while it builds the compact copy,
/// and while it writes that copy back through the write-ahead log.
fn limits(database_bytes: u64) -> [u64; 2] {
    [database_bytes / 2, database_bytes + 4096]
}

#[tokio::test]
async fn a_conversion_without_disk_space_leaves_the_store_usable_and_is_retried() {
    for index in 0..2 {
        // Arrange
        let dir = TempDir::new().unwrap();
        let path = legacy_database(&dir).await;
        let limit = limits(size(&path))[index];

        // Act
        let failed = open_in_child(&path, limit, false);
        let retried = open(&path).await;

        // Assert
        assert!(failed.success(), "limit {limit}: {failed:?}");
        assert_eq!(pragma(&retried, "auto_vacuum").await, INCREMENTAL);
        assert_eq!(support::count(&retried, "nodes").await, NODES as i64);
        assert_eq!(raw_text(&path, "PRAGMA integrity_check").await, "ok");
    }
}

#[tokio::test]
async fn a_conversion_killed_part_way_leaves_the_store_whole() {
    for index in 0..2 {
        // Arrange
        let dir = TempDir::new().unwrap();
        let path = legacy_database(&dir).await;
        let limit = limits(size(&path))[index];

        // Act
        let killed = open_in_child(&path, limit, true);
        let reopened = open(&path).await;

        // Assert
        assert_eq!(killed.signal(), Some(libc::SIGXFSZ), "limit {limit}");
        assert_eq!(pragma(&reopened, "auto_vacuum").await, INCREMENTAL);
        assert_eq!(support::count(&reopened, "nodes").await, NODES as i64);
        assert_eq!(raw_text(&path, "PRAGMA integrity_check").await, "ok");
    }
}
