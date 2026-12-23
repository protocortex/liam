// SPDX-License-Identifier: Apache-2.0
//! The `liam` commands that need no store and no model: the real binary, so
//! the exit code and the text a person reads are the shipped ones. Every case
//! stops before any weights would be fetched.

mod support;

use std::path::Path;
use std::process::{Command, Output};

const MOCK_CONFIG: &str = "embedding_dims = 8\n";
const FAILURE_EXIT: i32 = 1;
const USAGE_EXIT: i32 = 2;

fn liam(dir: &Path, args: &[&str]) -> Output {
    support::output(
        Command::new(env!("CARGO_BIN_EXE_liam"))
            .args(args)
            .current_dir(dir)
            .env("HOME", dir)
            .env_remove("LIAM_CONFIG"),
    )
}

fn text(bytes: &[u8]) -> String {
    String::from_utf8_lossy(bytes).into_owned()
}

fn with_config(dir: &Path) {
    std::fs::write(dir.join("liam.toml"), MOCK_CONFIG).unwrap();
}

#[test]
fn the_removed_devices_command_is_an_unknown_subcommand() {
    // Arrange
    let dir = tempfile::tempdir().unwrap();

    // Act
    let output = liam(dir.path(), &["devices"]);

    // Assert
    assert_eq!(output.status.code(), Some(USAGE_EXIT));
    assert!(
        text(&output.stderr).contains("unrecognized subcommand 'devices'"),
        "{}",
        text(&output.stderr)
    );
}

#[test]
fn consolidate_status_on_a_database_with_no_run_says_so_and_exits_zero() {
    // Arrange
    let dir = tempfile::tempdir().unwrap();

    with_config(dir.path());
    let config = dir.path().join("liam.toml");

    // Act
    let output = liam(
        dir.path(),
        &[
            "--config",
            config.to_str().unwrap(),
            "consolidate",
            "status",
        ],
    );

    // Assert
    assert!(output.status.success(), "{}", text(&output.stderr));
    assert_eq!(
        text(&output.stdout).trim(),
        "no consolidation run is recorded for this database"
    );
}

#[test]
fn consolidate_status_reads_the_database_named_by_the_flag() {
    // Arrange
    let dir = tempfile::tempdir().unwrap();
    let database = dir.path().join("elsewhere.db");
    with_config(dir.path());
    let config = dir.path().join("liam.toml");

    // Act
    let output = liam(
        dir.path(),
        &[
            "--config",
            config.to_str().unwrap(),
            "consolidate",
            "--database",
            database.to_str().unwrap(),
            "status",
        ],
    );

    // Assert
    assert!(output.status.success(), "{}", text(&output.stderr));
    assert!(text(&output.stdout).contains("no consolidation run is recorded"));
}

#[test]
fn a_retrieval_eval_refuses_the_vectors_flag_before_loading_any_model() {
    // Arrange
    let dir = tempfile::tempdir().unwrap();

    // Act
    let output = liam(
        dir.path(),
        &["eval", "retrieval", "--vectors-out", "vectors.json"],
    );

    // Assert
    assert_eq!(output.status.code(), Some(FAILURE_EXIT));
    assert!(
        text(&output.stderr).contains("--vectors-out is only supported by `liam eval embedder`"),
        "{}",
        text(&output.stderr)
    );
    assert!(!dir.path().join("vectors.json").exists());
}

#[test]
fn an_eval_with_a_removed_model_or_device_flag_is_refused_before_loading_any_model() {
    // Arrange
    let dir = tempfile::tempdir().unwrap();

    for command in ["retrieval", "embedder"] {
        for flag in [["--model", "acme/embed-9000"], ["--device", "cpu"]] {
            // Act
            let output = liam(dir.path(), &["eval", command, flag[0], flag[1]]);

            // Assert
            assert_eq!(output.status.code(), Some(USAGE_EXIT), "{command} {flag:?}");
            assert!(
                text(&output.stderr).contains(flag[0]),
                "{command}: {}",
                text(&output.stderr)
            );
        }
    }
}

const STEPS_DONE: &str =
    "steps done: snapshot, baseline, dedup, maintenance, extract:skipped, extract, \
     summarize:skipped, summarize, tier:skipped, tier, probes";

/// A store with its log, and the embedder record that `rebuild` writes.
async fn recorded_store(dir: &Path) {
    support::fixture(dir).await;
    let rebuilt = liam(
        dir,
        &["--config", "liam.toml", "rebuild", "--database", "liam.db"],
    );
    assert_eq!(rebuilt.status.code(), Some(0), "{}", text(&rebuilt.stderr));
}

#[tokio::test]
async fn a_consolidation_commits_and_a_later_status_reports_the_same_run() {
    // Arrange
    let dir = tempfile::tempdir().unwrap();
    recorded_store(dir.path()).await;
    let consolidate = [
        "--config",
        "liam.toml",
        "consolidate",
        "--database",
        "liam.db",
    ];
    let status = [consolidate.as_slice(), &["status"]].concat();

    // Act
    let ran = liam(dir.path(), &consolidate);
    let reported = liam(dir.path(), &status);

    // Assert
    assert_eq!(ran.status.code(), Some(0), "{}", text(&ran.stderr));
    let ran_text = text(&ran.stdout);
    assert!(ran_text.contains(": committed\n"), "{ran_text}");
    assert!(ran_text.contains(STEPS_DONE), "{ran_text}");
    assert_eq!(text(&reported.stdout), ran_text);
}

#[test]
fn a_consolidation_over_a_database_with_no_log_exits_one_and_says_how_to_make_one() {
    // Arrange
    let dir = tempfile::tempdir().unwrap();
    with_config(dir.path());

    // Act
    let output = liam(
        dir.path(),
        &[
            "--config",
            "liam.toml",
            "consolidate",
            "--database",
            "liam.db",
        ],
    );

    // Assert
    let stderr = text(&output.stderr);
    assert_eq!(output.status.code(), Some(FAILURE_EXIT));
    assert!(stderr.starts_with("liam consolidate: "), "{stderr}");
    assert!(stderr.contains("start liamd once to create it"), "{stderr}");
}

#[test]
fn doctor_on_a_fresh_home_reports_and_never_sets_up() {
    // Arrange
    let home = tempfile::tempdir().unwrap();

    // Act
    let output = liam(home.path(), &["doctor"]);

    // Assert
    assert!(!home.path().join(".liam").exists());
    assert!(
        !text(&output.stderr).contains("liam is not set up"),
        "{}",
        text(&output.stderr)
    );
}

#[test]
fn automatic_setup_is_skipped_when_home_is_not_the_users_home() {
    // Arrange
    let dir = tempfile::tempdir().unwrap();

    // Act
    let output = liam(dir.path(), &["stats"]);

    // Assert
    assert!(
        text(&output.stderr).contains(liam_daemon::setup::FOREIGN_HOME_NOTICE),
        "{}",
        text(&output.stderr)
    );
    assert!(!dir.path().join("Library/LaunchAgents").exists());
    assert!(!dir.path().join(".liam/setup.lock").exists());
}

#[test]
fn doctor_fails_on_an_unresolved_upgrade_until_the_owner_clears_it() {
    // Arrange
    let dir = tempfile::tempdir().unwrap();
    let state = dir.path().join(".liam");
    std::fs::create_dir(&state).unwrap();
    std::fs::write(state.join("liam.toml"), MOCK_CONFIG).unwrap();
    std::fs::write(
        state.join("upgrade-failed.toml"),
        "from = \"0.2.0\"\nto = \"0.3.0\"\ncause = \"it hung\"\nending = \"rolled-back\"\n\
         refused = 0\n",
    )
    .unwrap();

    // Act
    let failed = liam(dir.path(), &["doctor"]);
    let cleared = liam(dir.path(), &["upgrade", "--clear-failure"]);
    let after = liam(dir.path(), &["doctor"]);

    // Assert
    assert_eq!(failed.status.code(), Some(FAILURE_EXIT));
    let reported = text(&failed.stdout);
    assert!(
        reported.starts_with(
            "FAIL  upgrade: UPGRADE FAILED: the new daemon did not become ready. Rolled back to \
             0.2.0.\nCause: it hung\n"
        ),
        "{reported}"
    );
    assert!(cleared.status.success(), "{}", text(&cleared.stderr));
    assert!(!text(&after.stdout).contains("upgrade"));
}
