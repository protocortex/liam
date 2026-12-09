// SPDX-License-Identifier: Apache-2.0
//! `liam upgrade` against the real launchd and the real login keychain: the job
//! `packaging/install.sh` registers, and the keychain item the daemon reads its
//! master key from. Both names are fixed in liam, so the test uses the real
//! ones. It also fails if macOS shows a keychain prompt while it runs. It is
//! ignored, and it refuses to run where liam is installed. The keychain job in
//! model-tests.yml runs it on a fresh macOS runner.

#![cfg(target_os = "macos")]

mod support;

use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::time::{Duration, Instant};

use liam_daemon::health::{probe_health, Health};
use liam_daemon::service::launchd::render;
use liam_daemon::service::Plist;
use support::v011::{V011Store, REMOVED_KEYS};

const LABEL: &str = "dev.protocortex.liamd";
const KEYCHAIN_SERVICE: &str = "liam";
const KEYCHAIN_ACCOUNT: &str = "log-master-key";
const NODES: usize = 3;
/// How long launchd gets to start the daemon on the first connection, and how
/// often `liam doctor` asks again until it is ready.
const DAEMON_START_WAIT: Duration = Duration::from_secs(30);
const DOCTOR_RETRY: Duration = Duration::from_millis(500);
const DAEMON_READY: &str = "ok    daemon: ready";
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
fn liam(dir: &Path, config: &Path, args: &[&str]) -> Output {
    support::output(
        Command::new(env!("CARGO_BIN_EXE_liam"))
            .arg("--config")
            .arg(config)
            .args(args)
            .current_dir(dir)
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

/// The generated plist, pointed at the test build of liamd and at `dir` in
/// place of `~/.liam`.
fn plist_for(dir: &Path) -> String {
    render(&Plist {
        program: PathBuf::from(env!("CARGO_BIN_EXE_liamd")),
        config: dir.join("liam.toml"),
        working_dir: dir.to_path_buf(),
        socket: dir.join("liamd.sock"),
        boot_log: dir.join("logs/liamd.boot.log"),
    })
}

/// Removes the job, its plist and the keychain item when the test ends, pass
/// or fail.
///
/// Destructive: it deletes the real keychain item. Make it only after the
/// test saw that no job, plist or item existed before it started.
struct Cleanup {
    plist: PathBuf,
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

/// Runs `liam doctor` until the daemon is ready or the wait runs out, because
/// the first connection is what makes launchd start it.
fn doctor_until_the_daemon_is_ready(dir: &Path, config: &Path) -> Output {
    let started = Instant::now();
    loop {
        let doctor = liam(dir, config, &["doctor"]);
        if text(&doctor.stdout).contains(DAEMON_READY) || started.elapsed() >= DAEMON_START_WAIT {
            return doctor;
        }
        std::thread::sleep(DOCTOR_RETRY);
    }
}

#[tokio::test]
#[ignore = "uses the real launchd and login keychain; run by the keychain job in model-tests.yml"]
async fn an_upgrade_restarts_the_launchd_job_and_the_daemon_reads_the_key_it_made() {
    // Arrange: a v0.1.1 store under the job install.sh registers
    let plist = plist_path();
    assert!(
        !job_loaded() && !plist.exists() && !key_exists(),
        "liam is installed here ({LABEL} or its keychain item exists), and this test would \
         replace both; run it on a machine without liam"
    );
    let started_at = log_show_time();
    let dir = tempfile::tempdir().unwrap();
    let store = V011Store::build(dir.path(), NODES, REMOVED_KEYS).await;
    let _cleanup = Cleanup {
        plist: plist.clone(),
    };
    std::fs::create_dir_all(plist.parent().unwrap()).unwrap();
    std::fs::write(&plist, plist_for(dir.path())).unwrap();
    let bootstrap = run(
        "launchctl",
        &["bootstrap", &domain(), plist.to_str().unwrap()],
    );
    assert!(bootstrap.status.success(), "{}", text(&bootstrap.stderr));

    // Act
    let upgrade = liam(dir.path(), &store.config_path, &["upgrade", "--yes"]);
    let doctor = doctor_until_the_daemon_is_ready(dir.path(), &store.config_path);

    // Assert
    let upgrade_out = text(&upgrade.stdout);
    assert_eq!(
        upgrade.status.code(),
        Some(0),
        "{upgrade_out}{}",
        text(&upgrade.stderr)
    );
    assert!(!upgrade_out.contains("warning:"), "{upgrade_out}");
    assert!(job_loaded(), "the upgrade left {LABEL} unloaded");
    assert!(key_exists(), "the upgrade made no keychain item");
    let doctor_out = format!("{}{}", text(&doctor.stdout), daemon_logs(dir.path()));
    assert_eq!(doctor.status.code(), Some(0), "{doctor_out}");
    assert!(doctor_out.contains(DAEMON_READY), "{doctor_out}");
    let health = probe_health(&dir.path().join("liamd.sock"), PROBE_WAIT).await;
    assert!(
        matches!(health, Ok(Health::Ready)),
        "the daemon is not ready: {health:?}{}",
        daemon_logs(dir.path())
    );
    assert_no_keychain_prompt_since(&started_at);
}

/// What the daemon wrote before and after its own log opened, for a failure
/// message.
fn daemon_logs(dir: &Path) -> String {
    ["liamd.boot.log", "liamd.log"]
        .iter()
        .map(|name| {
            let log = std::fs::read_to_string(dir.join(name)).unwrap_or_default();
            format!("\n--- {name}\n{log}")
        })
        .collect()
}
