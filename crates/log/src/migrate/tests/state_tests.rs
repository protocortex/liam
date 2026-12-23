// SPDX-License-Identifier: Apache-2.0
//! The progress marker a crashed migration leaves behind.

use super::*;

#[tokio::test]
async fn a_progress_marker_that_is_not_a_number_stops_the_run_and_leaves_the_log_alone() {
    // Arrange
    let fixture = plaintext_log().await;
    let before = raw(&fixture).await;
    let state = fixture.dir.path().join(STATE_FILE);
    fs::write(&state, b"not a sequence").unwrap();

    // Act
    let result = run(&fixture, &NoFault);

    // Assert
    assert!(
        matches!(&result, Err(MigrateError::StateCorrupt { path }) if *path == state),
        "{result:?}"
    );
    assert_eq!(raw(&fixture).await, before, "nothing was rewritten");
}

#[tokio::test]
async fn a_progress_marker_that_cannot_be_read_is_an_io_error() {
    // Arrange
    let fixture = plaintext_log().await;
    fs::create_dir(fixture.dir.path().join(STATE_FILE)).unwrap();

    // Act
    let result = run(&fixture, &NoFault);

    // Assert
    assert!(matches!(result, Err(MigrateError::Io(_))), "{result:?}");
}

#[tokio::test]
async fn a_marker_left_empty_by_a_crash_is_discarded_with_the_unverified_copy() {
    // Arrange
    let fixture = plaintext_log().await;
    let state = fixture.dir.path().join(STATE_FILE);
    let crashed = run(&fixture, &CrashAt::new(MigrateStep::Written));
    fs::write(&state, b"").unwrap();

    // Act
    let finished = finish_interrupted(fixture.dir.path());

    // Assert
    assert!(crashed.is_err());
    finished.unwrap();
    assert!(!state.exists());
    let events = raw(&fixture).await;
    assert_eq!(events.len(), EVENTS);
    assert!(events.iter().zip(&fixture.plain).all(|((_, a), b)| a == b));
}

#[tokio::test]
async fn a_marker_that_was_never_renamed_into_place_is_removed() {
    // Arrange
    let fixture = plaintext_log().await;
    let staged = temp_of(&fixture.dir.path().join(STATE_FILE));
    fs::write(&staged, b"").unwrap();

    // Act
    let finished = finish_interrupted(fixture.dir.path());

    // Assert
    finished.unwrap();
    assert!(!staged.exists());
}

/// Leaves a marker and a second name for its file just before the run writes
/// its own, then stops the run once it has.
struct WatchMarker {
    dir: PathBuf,
}

impl MigrateFault for WatchMarker {
    fn reached(&self, step: MigrateStep, _sequence: u64) -> io::Result<()> {
        match step {
            MigrateStep::Written => {
                fs::write(self.dir.join(STATE_FILE), "earlier")?;
                fs::hard_link(self.dir.join(STATE_FILE), self.dir.join("witness"))
            }
            _ => Err(io::Error::other("simulated crash")),
        }
    }
}

#[tokio::test]
async fn the_progress_marker_is_replaced_whole_never_rewritten_in_place() {
    // Arrange
    let fixture = plaintext_log().await;
    let dir = fixture.dir.path().to_path_buf();

    // Act
    let result = run(&fixture, &WatchMarker { dir: dir.clone() });

    // Assert
    assert!(result.is_err());
    assert_eq!(fs::read_to_string(dir.join("witness")).unwrap(), "earlier");
    assert_eq!(fs::read_to_string(dir.join(STATE_FILE)).unwrap(), "0");
}

#[tokio::test]
async fn a_damaged_twin_beside_a_whole_wal_is_ignored_and_replaced() {
    // Arrange
    let fixture = plaintext_log().await;
    let twin = parquet_path(fixture.dir.path(), 2);
    fs::write(&twin, b"not parquet").unwrap();

    // Act
    let result = run(&fixture, &NoFault);

    // Assert
    result.unwrap();
    assert_eq!(opened(&fixture).await.len(), EVENTS);
    assert!(decode_parquet(File::open(&twin).unwrap(), 2).is_ok());
}

#[tokio::test]
async fn a_damaged_parquet_file_without_a_wal_is_named_with_its_partition() {
    // Arrange
    let fixture = plaintext_log().await;
    let damaged = parquet_path(fixture.dir.path(), 0);
    fs::write(&damaged, b"not parquet").unwrap();

    // Act
    let message = run(&fixture, &NoFault).unwrap_err().to_string();

    // Assert
    assert!(message.contains("partition 0"), "{message}");
    assert!(
        message.contains(&damaged.display().to_string()),
        "{message}"
    );
}
