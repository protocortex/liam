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
