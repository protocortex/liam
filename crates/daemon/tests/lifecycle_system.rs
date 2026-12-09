// SPDX-License-Identifier: Apache-2.0
//! `liam setup`, `liam uninstall` and `liam uninstall --purge` against the real
//! launchd and the real login keychain. The job label and the keychain item are
//! fixed in liam, so the test uses the real ones, and the real `~/.liam`. It
//! also fails if macOS shows a keychain prompt while it runs. It is ignored,
//! and it refuses to run where liam is installed. The keychain job in
//! model-tests.yml runs it on a fresh macOS runner.

#![cfg(target_os = "macos")]

mod support;

use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::time::Duration;

use liam_daemon::health::{probe_health, Health};

const LABEL: &str = "dev.protocortex.liamd";
const KEYCHAIN_SERVICE: &str = "liam";
const KEYCHAIN_ACCOUNT: &str = "log-master-key";
const PROBE_WAIT: Duration = Duration::from_secs(5);
/// The securityd entry macOS writes when it shows a keychain prompt.
const KEYCHAIN_PROMPT_PREDICATE: &str =
    r#"process == "securityd" AND eventMessage CONTAINS "displaying keychain prompt""#;
/// The time format `log show --start` reads, in local time.
const LOG_SHOW_TIME_FORMAT: &str = "+%Y-%m-%d %H:%M:%S";

fn text(bytes: &[u8]) -> String {
    String::from_utf8_lossy(bytes).into_owned()
}

fn run(program: &str, args: &[&str]) -> Output {
    support::output(Command::new(program).args(args))
}

/// The real `liam`, with the real HOME: launchd and the keychain both belong
/// to the user that HOME names.
fn liam(args: &[&str]) -> Output {
    support::output(
        Command::new(env!("CARGO_BIN_EXE_liam"))
            .args(args)
            .env_remove("LIAM_CONFIG"),
    )
}

fn domain() -> String {
    // SAFETY: getuid has no preconditions and cannot fail.
    format!("gui/{}", unsafe { libc::getuid() })
}

fn job_loaded() -> bool {
    run("launchctl", &["print", &format!("{}/{LABEL}", domain())])
        .status
        .success()
}

fn key_exists() -> bool {
    run(
        "security",
        &[
            "find-generic-password",
            "-s",
            KEYCHAIN_SERVICE,
            "-a",
            KEYCHAIN_ACCOUNT,
        ],
    )
    .status
    .success()
}

fn plist_path() -> PathBuf {
    let home = std::env::var("HOME").expect("HOME is set");
    Path::new(&home)
        .join("Library/LaunchAgents")
        .join(format!("{LABEL}.plist"))
}

fn liam_dir() -> PathBuf {
    Path::new(&std::env::var("HOME").expect("HOME is set")).join(".liam")
}

/// Removes the job, its plist, the keychain item and `~/.liam` when the test
/// ends, pass or fail, so a failure midway leaves nothing behind.
///
/// Destructive: it deletes the real keychain item and folder. Make it only
/// after the test saw that none of them existed before it started.
struct Cleanup {
    plist: PathBuf,
    liam_dir: PathBuf,
}

impl Drop for Cleanup {
    fn drop(&mut self) {
        run("launchctl", &["bootout", &format!("{}/{LABEL}", domain())]);
        let _ = std::fs::remove_file(&self.plist);
        run(
            "security",
            &[
                "delete-generic-password",
                "-s",
                KEYCHAIN_SERVICE,
                "-a",
                KEYCHAIN_ACCOUNT,
            ],
        );
        let _ = std::fs::remove_dir_all(&self.liam_dir);
    }
}

/// The local time now, in the format `log show --start` reads.
fn log_show_time() -> String {
    text(&run("date", &[LOG_SHOW_TIME_FORMAT]).stdout)
        .trim()
        .to_owned()
}

/// Fails the test when macOS showed a keychain prompt since `start`, with the
/// entry text in the message.
fn assert_no_keychain_prompt_since(start: &str) {
    let shown = run(
        "log",
        &[
            "show",
            "--start",
            start,
            "--predicate",
            KEYCHAIN_PROMPT_PREDICATE,
        ],
    );
    assert!(
        shown.status.success(),
        "log show failed: {}",
        text(&shown.stderr)
    );
    // `log show` prints a header line even when nothing matched.
    let entries = text(&shown.stdout);
    let prompts: Vec<_> = entries
        .lines()
        .filter(|line| line.contains("displaying keychain prompt"))
        .collect();
    assert!(
        prompts.is_empty(),
        "a keychain prompt was shown during the run:\n{}",
        prompts.join("\n")
    );
}

fn succeeded(label: &str, output: &Output) -> String {
    let said = format!("{}{}", text(&output.stdout), text(&output.stderr));
    assert_eq!(output.status.code(), Some(0), "{label} failed: {said}");
    said
}

#[tokio::test]
#[ignore = "uses the real launchd and login keychain; run by the keychain job in model-tests.yml"]
async fn setup_then_uninstall_and_purge_leave_no_job_no_key_and_no_liam_folder() {
    // Arrange
    let plist = plist_path();
    let dir = liam_dir();
    assert!(
        !job_loaded() && !plist.exists() && !key_exists() && !dir.exists(),
        "liam is installed here ({LABEL}, its keychain item or {} exists), and this test would \
         replace all of them; run it on a machine without liam",
        dir.display()
    );
    let started_at = log_show_time();
    let _cleanup = Cleanup {
        plist: plist.clone(),
        liam_dir: dir.clone(),
    };

    // Act
    let setup = liam(&["setup", "--no-model"]);
    let health = probe_health(&dir.join("liamd.sock"), PROBE_WAIT).await;
    let loaded_after_setup = (job_loaded(), plist.exists(), key_exists());
    let uninstall = liam(&["uninstall"]);
    let after_uninstall = (
        job_loaded(),
        plist.exists(),
        key_exists(),
        dir.join("liam.toml").exists(),
        dir.join("models").exists(),
    );
    let purge = liam(&["uninstall", "--purge"]);

    // Assert
    let setup_out = succeeded("liam setup", &setup);
    assert_eq!(loaded_after_setup, (true, true, true), "{setup_out}");
    assert!(
        matches!(health, Ok(Health::Ready)),
        "the daemon is not ready: {health:?}{}",
        daemon_logs(&dir)
    );
    succeeded("liam uninstall", &uninstall);
    assert_eq!(
        after_uninstall,
        (false, false, true, true, false),
        "a plain uninstall removes the job and keeps the config and key"
    );
    succeeded("liam uninstall --purge", &purge);
    assert!(!job_loaded(), "the purge left {LABEL} loaded");
    assert!(!plist.exists(), "the purge left the plist");
    assert!(!key_exists(), "the purge left the keychain item");
    assert!(!dir.exists(), "the purge left {}", dir.display());
    assert_no_keychain_prompt_since(&started_at);
}

/// What the daemon wrote before and after its own log opened, for a failure
/// message.
fn daemon_logs(dir: &Path) -> String {
    ["liamd.boot.log", "liamd.log"]
        .iter()
        .map(|name| {
            let log = std::fs::read_to_string(dir.join("logs").join(name)).unwrap_or_default();
            format!("\n--- {name}\n{log}")
        })
        .collect()
}
