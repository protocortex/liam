// SPDX-License-Identifier: Apache-2.0
//! `liamd` started on a store whose key cannot be read: it exits non-zero,
//! names the key, and never opens its socket.

mod support;

use std::path::Path;
use std::process::{Command, Output};
use std::sync::mpsc;
use std::time::Duration;

use support::fixture;

/// How long a start that cannot read its key may take to give up. A start
/// that waits on the key instead of failing runs past it.
const FAIL_FAST_BOUND: Duration = Duration::from_secs(20);
const FAILURE_EXIT: i32 = 1;

fn start_liamd(home: &Path, config: &Path) -> Output {
    let (home, config) = (home.to_path_buf(), config.to_path_buf());
    let (done, finished) = mpsc::channel();
    std::thread::spawn(move || {
        let output = support::output(
            Command::new(env!("CARGO_BIN_EXE_liamd"))
                .args(["--config"])
                .arg(&config)
                .args(["serve"])
                .current_dir(&home)
                .env("HOME", &home)
                .env_remove("LIAM_CONFIG"),
        );
        let _ = done.send(output);
    });
    finished
        .recv_timeout(FAIL_FAST_BOUND)
        .expect("liamd did not exit within the fail-fast bound")
}

#[tokio::test]
async fn a_start_whose_key_file_is_gone_exits_with_the_key_error_logged_and_serves_nothing() {
    // Arrange: a store and sealed log under the default state directory, then
    // the key file removed
    let home = tempfile::tempdir().unwrap();
    let state = home.path().join(".liam").join("data");
    std::fs::create_dir_all(&state).unwrap();
    fixture(&state).await;
    std::fs::remove_file(state.join("master.key")).unwrap();
    let log_file = state.join("liamd.log");
    let config = state.join("liam.toml");
    let fixture_config = std::fs::read_to_string(&config).unwrap();
    std::fs::write(
        &config,
        format!("log_file = \"{}\"\n{fixture_config}", log_file.display()),
    )
    .unwrap();

    // Act
    let output = start_liamd(home.path(), &config);

    // Assert
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert_eq!(output.status.code(), Some(FAILURE_EXIT), "{stderr}");
    assert!(stderr.contains("master.key"), "{stderr}");
    assert!(
        !home.path().join(".liam").join("liamd.sock").exists(),
        "the failed start left a socket behind"
    );
    let log = std::fs::read_to_string(&log_file).unwrap_or_default();
    assert!(
        log.lines()
            .any(|line| line.contains("ERROR") && line.contains("master.key")),
        "the log file holds no error line naming the key: {log}"
    );
}

/// Starts `liamd` with `entry` as the state an upgrade left, on a store whose
/// key file is gone, so that a start which passes the check still exits.
/// Returns its error output and the state afterwards.
async fn start_after_upgrade_state(entry: &str) -> (String, String) {
    let home = tempfile::tempdir().unwrap();
    let state = home.path().join(".liam").join("data");
    std::fs::create_dir_all(&state).unwrap();
    fixture(&state).await;
    std::fs::remove_file(state.join("master.key")).unwrap();
    let journal = home.path().join(".liam").join("upgrade-state");
    std::fs::write(&journal, entry).unwrap();

    let output = start_liamd(home.path(), &state.join("liam.toml"));

    assert_eq!(output.status.code(), Some(FAILURE_EXIT));
    (
        String::from_utf8_lossy(&output.stderr).into_owned(),
        std::fs::read_to_string(&journal).unwrap(),
    )
}

#[tokio::test]
async fn a_start_during_a_half_finished_restore_is_refused_with_the_command_to_run() {
    // Arrange
    let entry = "restoring";

    // Act
    let (stderr, after) = start_after_upgrade_state(entry).await;

    // Assert
    assert!(stderr.contains("run `liam upgrade`"), "{stderr}");
    assert!(!stderr.contains("master.key"), "{stderr}");
    assert_eq!(after, entry);
}

#[tokio::test]
async fn a_start_after_a_killed_swap_records_that_the_store_may_have_new_writes() {
    // Arrange
    let entry = "swapping";

    // Act
    let (stderr, after) = start_after_upgrade_state(entry).await;

    // Assert
    assert!(stderr.contains("master.key"), "{stderr}");
    assert_eq!(after, format!("serving {}", env!("CARGO_PKG_VERSION")));
}
