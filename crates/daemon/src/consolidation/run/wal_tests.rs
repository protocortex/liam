// SPDX-License-Identifier: Apache-2.0
//! The write-ahead log a run leaves behind: it is emptied, not left to grow.

use std::path::Path;

use super::tests::*;
use super::*;

/// The smallest log the run must clear, so the test is not satisfied by a log
/// that was small to begin with.
const LARGE_WAL_BYTES: u64 = 64 * 1024 * 1024;
const FILLER_ROWS: usize = 64;
const FILLER_ROW_BYTES: usize = 1024 * 1024;

fn wal_of(database: &Path) -> PathBuf {
    let mut name = database.as_os_str().to_owned();
    name.push("-wal");
    PathBuf::from(name)
}

/// Grows the log past [`LARGE_WAL_BYTES`] from a second connection that never
/// checkpoints, then closes it while the store's own connections stay open.
async fn grow_the_wal(database: &Path) {
    let db = libsql::Builder::new_local(database).build().await.unwrap();
    let conn = db.connect().unwrap();
    conn.query("PRAGMA wal_autocheckpoint = 0", ())
        .await
        .unwrap();
    conn.execute("CREATE TABLE IF NOT EXISTS wal_filler (blob BLOB)", ())
        .await
        .unwrap();
    for _ in 0..FILLER_ROWS {
        conn.execute(
            "INSERT INTO wal_filler (blob) VALUES (zeroblob(?1))",
            [FILLER_ROW_BYTES as i64],
        )
        .await
        .unwrap();
    }
}

/// Grows the store's log past [`LARGE_WAL_BYTES`] and returns its path.
async fn large_wal(env: &Env) -> PathBuf {
    grow_the_wal(&env.database_path()).await;
    let wal = wal_of(&env.database_path());
    assert!(
        wal_bytes(&wal) >= LARGE_WAL_BYTES,
        "precondition: the log is large"
    );
    wal
}

/// A missing log counts as empty.
fn wal_bytes(wal: &Path) -> u64 {
    std::fs::metadata(wal).map(|m| m.len()).unwrap_or(0)
}

#[tokio::test]
async fn a_finished_run_leaves_the_write_ahead_log_empty() {
    // Arrange
    let env = Env::new();
    let shared = env.seeded().await;
    let wal = large_wal(&env).await;
    let run = env.consolidator(maintenance(), honest());

    // Act
    run.consolidate(&shared).await.unwrap();

    // Assert
    assert_eq!(wal_bytes(&wal), 0);
}

#[tokio::test]
async fn a_rolled_back_run_leaves_the_write_ahead_log_empty() {
    // Arrange
    let env = Env::new();
    let shared = env.seeded().await;
    let wal = large_wal(&env).await;
    let run = env.consolidator(maintenance(), env.regressing());

    // Act
    let manifest = run.consolidate(&shared).await.unwrap();

    // Assert
    assert_eq!(manifest.outcome, Some(RunOutcome::RolledBack));
    assert_eq!(wal_bytes(&wal), 0);
}

#[tokio::test]
async fn a_failed_run_leaves_the_write_ahead_log_empty() {
    // Arrange
    let env = Env::new();
    let shared = env.seeded().await;
    let wal = large_wal(&env).await;
    let mut run = env.consolidator(maintenance(), honest());
    run.crash_after = Some("dedup");

    // Act
    let error = run.consolidate(&shared).await.unwrap_err();

    // Assert
    assert!(
        error.to_string().contains("simulated crash after dedup"),
        "{error}"
    );
    assert_eq!(wal_bytes(&wal), 0);
}

#[tokio::test]
async fn a_reader_that_blocks_the_checkpoint_does_not_fail_the_run() {
    // Arrange
    let env = Env::new();
    let shared = env.seeded().await;
    let db = libsql::Builder::new_local(env.database_path())
        .build()
        .await
        .unwrap();
    let reader = db.connect().unwrap();
    reader.execute("BEGIN", ()).await.unwrap();
    let mut rows = reader
        .query("SELECT count(*) FROM nodes", ())
        .await
        .unwrap();
    rows.next().await.unwrap();
    let run = env.consolidator(maintenance(), honest());

    // Act
    let manifest = run.consolidate(&shared).await;

    // Assert
    assert_eq!(manifest.unwrap().outcome, Some(RunOutcome::Committed));
}
