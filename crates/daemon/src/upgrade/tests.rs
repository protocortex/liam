// SPDX-License-Identifier: Apache-2.0
//! `liam upgrade` against fakes and a temporary home and bin directory.

use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use super::release::{Staged, STAGING_PREFIX};
use super::swap::leftovers;
use super::*;
use crate::receipt::{self, InstallMethod, Receipt};
use crate::service::Plist;

type Events = Arc<Mutex<Vec<String>>>;

fn note(events: &Events, line: &str) {
    events.lock().unwrap().push(line.to_owned());
}

struct FakeReleases {
    events: Events,
    latest: String,
    /// Stages a file where the download folder belongs, so it cannot be
    /// removed as a folder and holds no binaries to swap in.
    staging_is_file: bool,
}

impl Releases for FakeReleases {
    fn latest_version(&self) -> anyhow::Result<String> {
        note(&self.events, "latest");
        Ok(self.latest.clone())
    }

    fn download(&self, tag: &str, dest_dir: &Path) -> anyhow::Result<Staged> {
        note(&self.events, &format!("download {tag}"));
        let dir = dest_dir.join(format!("{STAGING_PREFIX}1-1"));
        if self.staging_is_file {
            std::fs::write(&dir, b"not a folder")?;
            return Ok(Staged {
                liam: dir.join("liam"),
                liamd: dir.join("liamd"),
                dir,
            });
        }
        std::fs::create_dir(&dir)?;
        std::fs::write(dir.join("liam"), b"new liam")?;
        std::fs::write(dir.join("liamd"), b"new liamd")?;
        Ok(Staged {
            liam: dir.join("liam"),
            liamd: dir.join("liamd"),
            dir,
        })
    }
}

struct FakeConfirm {
    events: Events,
    answer: bool,
}

impl Confirm for FakeConfirm {
    fn confirm(&self, _question: &str) -> bool {
        note(&self.events, "ask");
        self.answer
    }
}

struct FakeService {
    events: Events,
    fail_start: bool,
    fail_stop: bool,
    starts: AtomicUsize,
}

impl ServiceManager for FakeService {
    fn install(&self, _plist: &Plist) -> anyhow::Result<()> {
        Ok(())
    }
    fn remove(&self) -> anyhow::Result<()> {
        Ok(())
    }
    fn is_loaded(&self) -> anyhow::Result<bool> {
        Ok(true)
    }
    fn stop(&self) -> anyhow::Result<()> {
        note(&self.events, "stop");
        anyhow::ensure!(!self.fail_stop, "launchctl refused to stop");
        Ok(())
    }
    fn start(&self) -> anyhow::Result<()> {
        // Only the first start fails; the rollback's start works.
        let first = self.starts.fetch_add(1, Ordering::SeqCst) == 0;
        note(&self.events, "start");
        anyhow::ensure!(!(self.fail_start && first), "launchctl refused to start");
        Ok(())
    }
}

struct FakeStore {
    events: Events,
    database: PathBuf,
    fail_restore: bool,
    /// The snapshot is of a database other than the configured one.
    other_database: bool,
    /// Writes the snapshot as a file, which a later folder removal cannot delete.
    snapshot_as_file: bool,
    fail_snapshot: bool,
    fail_save: bool,
    open_delete: bool,
    refused: Option<u64>,
    /// Panics inside the restore, as a run killed there would end.
    die_in_restore: bool,
    /// Created during the restore, so that no later journal entry can be written.
    block_journal: Option<PathBuf>,
}

impl Store for FakeStore {
    fn database_path(&self) -> anyhow::Result<PathBuf> {
        Ok(self.database.clone())
    }
    fn snapshot(&self, dir: &Path) -> anyhow::Result<()> {
        note(&self.events, "snapshot");
        if self.fail_snapshot {
            std::fs::create_dir_all(dir)?;
            anyhow::bail!("snapshot boom");
        }
        if self.snapshot_as_file {
            std::fs::write(dir, b"not a folder")?;
            return Ok(());
        }
        std::fs::create_dir_all(dir)?;
        std::fs::write(dir.join("meta.json"), b"snapshot")?;
        Ok(())
    }
    fn check_restorable(&self, _dir: &Path) -> anyhow::Result<()> {
        anyhow::ensure!(!self.other_database, "another database");
        Ok(())
    }
    fn restore(&self, dir: &Path) -> anyhow::Result<()> {
        self.check_restorable(dir)?;
        anyhow::ensure!(!self.fail_restore, "restore boom");
        anyhow::ensure!(dir.join("meta.json").is_file(), "no snapshot to restore");
        note(&self.events, "restore");
        assert!(!self.die_in_restore, "killed during the restore");
        if let Some(path) = &self.block_journal {
            std::fs::create_dir_all(path)?;
        }
        Ok(())
    }
    fn check_rollback(&self, dir: &Path) -> anyhow::Result<()> {
        self.check_restorable(dir)?;
        anyhow::ensure!(dir.join("meta.json").is_file(), "no snapshot to restore");
        Ok(())
    }
    fn save_current(&self, dir: &Path) -> anyhow::Result<()> {
        note(&self.events, "save");
        std::fs::create_dir_all(dir)?;
        anyhow::ensure!(!self.fail_save, "save boom");
        Ok(())
    }
    fn restore_database(&self, dir: &Path) -> anyhow::Result<()> {
        self.check_rollback(dir)?;
        note(&self.events, "restore database");
        Ok(())
    }
    fn open_deletes(&self) -> anyhow::Result<Vec<String>> {
        Ok(self
            .open_delete
            .then(|| "job-7".to_owned())
            .into_iter()
            .collect())
    }
    fn undone_deletes(&self, _dir: &Path) -> anyhow::Result<UndoneJobs> {
        Ok(UndoneJobs::default())
    }
    fn reopen_deletes(&self, _dir: &Path) -> anyhow::Result<()> {
        Ok(())
    }
    fn refused_since(&self, _since: i64) -> anyhow::Result<u64> {
        self.refused.context("cannot count")
    }
}

struct FakeMigrator {
    events: Events,
    fail: bool,
    /// Panics inside the migration, as a run killed there would end.
    die: bool,
}

impl Migrator for FakeMigrator {
    fn migrate(&self) -> anyhow::Result<()> {
        note(&self.events, "migrate");
        assert!(!self.die, "killed during the migration");
        anyhow::ensure!(!self.fail, "migrate boom");
        Ok(())
    }
}

struct FakeReadiness {
    events: Events,
    fail: bool,
    /// Whether the waits after the first one fail too, such as the one that
    /// follows a rollback.
    fail_always: bool,
    waits: AtomicUsize,
    /// Panics once the daemon answers, as a run killed there would end.
    die_after_ready: bool,
    /// Created once the daemon answers, so that the receipt cannot be written.
    block_receipt: Option<PathBuf>,
}

impl Readiness for FakeReadiness {
    fn wait_ready(&self, _socket: &Path, _timeout: Duration) -> anyhow::Result<()> {
        let first = self.waits.fetch_add(1, Ordering::SeqCst) == 0;
        note(&self.events, "ready");
        anyhow::ensure!(!(self.fail && (first || self.fail_always)), "ready boom");
        if let Some(path) = &self.block_receipt {
            std::fs::create_dir_all(path)?;
        }
        assert!(!self.die_after_ready, "killed after the daemon answered");
        Ok(())
    }
}

struct Guard(Events);

impl Drop for Guard {
    fn drop(&mut self) {
        note(&self.0, "unlock");
    }
}

struct FakeLocker {
    events: Events,
    /// Where a daemon that runs just before the lock is taken records it.
    served_journal: Option<PathBuf>,
}

impl StoreLocker for FakeLocker {
    fn lock(&self, _database: &Path) -> anyhow::Result<Box<dyn Send>> {
        if let Some(journal) = &self.served_journal {
            std::fs::write(journal, "serving 0.2.0")?;
        }
        note(&self.events, "lock");
        Ok(Box::new(Guard(self.events.clone())))
    }
}

struct FakeDisk(u64);

impl DiskSpace for FakeDisk {
    fn available(&self, _path: &Path) -> anyhow::Result<u64> {
        Ok(self.0)
    }
}

/// A script install at 0.1.0 with a store file, and every fake.
struct World {
    home: tempfile::TempDir,
    bin: tempfile::TempDir,
    events: Events,
    latest: &'static str,
    version: &'static str,
    answer: bool,
    terminal: bool,
    free_bytes: u64,
    fail_migrate: bool,
    die_in_migrate: bool,
    fail_start: bool,
    fail_stop: bool,
    fail_restore: bool,
    other_database: bool,
    block_journal: bool,
    staging_is_file: bool,
    snapshot_as_file: bool,
    fail_ready: bool,
    fail_ready_always: bool,
    open_delete: bool,
    fail_snapshot: bool,
    fail_save: bool,
    refused: Option<u64>,
    die_in_restore: bool,
    die_after_ready: bool,
    block_receipt: bool,
    serve_before_lock: bool,
    out: Mutex<Vec<u8>>,
}

impl World {
    fn new() -> Self {
        let world = Self {
            home: tempfile::tempdir().unwrap(),
            bin: tempfile::tempdir().unwrap(),
            events: Events::default(),
            latest: "0.2.0",
            version: "0.1.0",
            answer: true,
            terminal: true,
            free_bytes: u64::MAX,
            fail_migrate: false,
            die_in_migrate: false,
            fail_start: false,
            fail_stop: false,
            fail_restore: false,
            other_database: false,
            block_journal: false,
            staging_is_file: false,
            snapshot_as_file: false,
            fail_ready: false,
            fail_ready_always: false,
            fail_snapshot: false,
            open_delete: false,
            fail_save: false,
            refused: Some(0),
            die_in_restore: false,
            die_after_ready: false,
            block_receipt: false,
            serve_before_lock: false,
            out: Mutex::new(Vec::new()),
        };
        std::fs::write(world.bin.path().join("liam"), b"old liam").unwrap();
        std::fs::write(world.bin.path().join("liamd"), b"old liamd").unwrap();
        std::fs::create_dir_all(world.home.path().join("data")).unwrap();
        std::fs::write(world.home.path().join("data/liam.db"), b"store").unwrap();
        world.write_receipt(InstallMethod::Script, "0.1.0");
        world
    }

    fn write_receipt(&self, method: InstallMethod, version: &str) {
        let receipt = Receipt {
            method,
            bin_dir: self.bin.path().to_path_buf(),
            version: version.to_owned(),
        };
        receipt::write(self.home.path(), &receipt).unwrap();
    }

    fn receipt_version(&self) -> String {
        receipt::read(self.home.path())
            .unwrap()
            .receipt
            .unwrap()
            .version
    }

    fn receipt_temp(&self) -> PathBuf {
        receipt::receipt_path(self.home.path()).with_file_name(receipt::RECEIPT_TEMP_FILE)
    }

    fn liam_dir(&self) -> PathBuf {
        self.home.path().join(".liam")
    }

    fn journal_temp(&self) -> PathBuf {
        self.liam_dir().join("upgrade-state.tmp")
    }

    /// The journal's text, or `None` when there is no entry.
    fn journal(&self) -> Option<String> {
        std::fs::read_to_string(self.liam_dir().join("upgrade-state")).ok()
    }

    fn write_journal(&self, text: &str) {
        std::fs::write(self.liam_dir().join("upgrade-state"), text).unwrap();
    }

    fn partial_dir(&self) -> PathBuf {
        self.liam_dir().join("upgrade-snapshot.partial")
    }

    /// Runs an upgrade that a fake kills with a panic.
    fn run_killed(&self) {
        let killed = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| self.run(true)));
        assert!(killed.is_err(), "the run was not killed: {killed:?}");
    }

    /// The snapshots set aside to keep them.
    fn set_aside(&self) -> Vec<PathBuf> {
        let prefix = format!("{SNAPSHOT_DIR}-kept-");
        std::fs::read_dir(self.home.path().join(".liam"))
            .unwrap()
            .map(|entry| entry.unwrap().path())
            .filter(|path| {
                path.file_name()
                    .is_some_and(|name| name.to_string_lossy().starts_with(&prefix))
            })
            .collect()
    }

    fn exe(&self) -> PathBuf {
        self.bin.path().join("liam")
    }

    fn run(&self, yes: bool) -> anyhow::Result<Outcome> {
        let releases = FakeReleases {
            events: self.events.clone(),
            latest: self.latest.to_owned(),
            staging_is_file: self.staging_is_file,
        };
        let confirm = FakeConfirm {
            events: self.events.clone(),
            answer: self.answer,
        };
        let service = FakeService {
            events: self.events.clone(),
            fail_start: self.fail_start,
            fail_stop: self.fail_stop,
            starts: AtomicUsize::new(0),
        };
        let store = FakeStore {
            events: self.events.clone(),
            database: self.home.path().join("data/liam.db"),
            fail_restore: self.fail_restore,
            other_database: self.other_database,
            snapshot_as_file: self.snapshot_as_file,
            fail_snapshot: self.fail_snapshot,
            open_delete: self.open_delete,
            fail_save: self.fail_save,
            refused: self.refused,
            die_in_restore: self.die_in_restore,
            block_journal: self.block_journal.then(|| self.journal_temp()),
        };
        let migrator = FakeMigrator {
            events: self.events.clone(),
            fail: self.fail_migrate,
            die: self.die_in_migrate,
        };
        let readiness = FakeReadiness {
            events: self.events.clone(),
            fail: self.fail_ready,
            fail_always: self.fail_ready_always,
            waits: AtomicUsize::new(0),
            die_after_ready: self.die_after_ready,
            block_receipt: self.block_receipt.then(|| self.receipt_temp()),
        };
        let locker = FakeLocker {
            events: self.events.clone(),
            served_journal: self
                .serve_before_lock
                .then(|| self.liam_dir().join("upgrade-state")),
        };
        let disk = FakeDisk(self.free_bytes);
        let exe = self.exe();
        let out: &Mutex<dyn Write + Send> = &self.out;
        let env = UpgradeEnv {
            home: self.home.path(),
            exe: &exe,
            version: self.version,
            releases: &releases,
            confirm: &confirm,
            stdin_is_terminal: self.terminal,
            service: &service,
            store: &store,
            migrator: &migrator,
            readiness: &readiness,
            locker: &locker,
            disk: &disk,
            out,
            lock_wait: Duration::from_secs(5),
        };
        upgrade(&env, UpgradeOptions { yes })
    }

    fn events(&self) -> Vec<String> {
        self.events.lock().unwrap().clone()
    }

    fn bin_bytes(&self, name: &str) -> String {
        String::from_utf8(std::fs::read(self.bin.path().join(name)).unwrap()).unwrap()
    }

    fn snapshot_dir(&self) -> PathBuf {
        self.home.path().join(".liam").join(SNAPSHOT_DIR)
    }

    fn printed(&self) -> String {
        String::from_utf8(self.out.lock().unwrap().clone()).unwrap()
    }
}

fn position(events: &[String], name: &str) -> usize {
    events
        .iter()
        .position(|event| event == name)
        .unwrap_or_else(|| panic!("no {name} in {events:?}"))
}

fn assert_old_install_restored(world: &World, events: &[String]) {
    assert_eq!(world.bin_bytes("liam"), "old liam");
    assert_eq!(world.bin_bytes("liamd"), "old liamd");
    assert!(events.contains(&"restore".to_owned()), "{events:?}");
    assert_eq!(
        events.last().map(String::as_str),
        Some("ready"),
        "{events:?}"
    );
    assert_eq!(world.receipt_version(), "0.1.0");
    assert!(leftovers(world.bin.path()).unwrap().is_empty());
    assert!(!world.snapshot_dir().exists());
}

#[test]
fn a_script_upgrade_runs_each_step_in_order_and_updates_the_receipt_last() {
    // Arrange
    let world = World::new();

    // Act
    let outcome = world.run(true).unwrap();

    // Assert
    assert_eq!(
        outcome,
        Outcome::Upgraded {
            from: "0.1.0".into(),
            to: "0.2.0".into()
        }
    );
    let events = world.events();
    let order = [
        "latest",
        "download v0.2.0",
        "stop",
        "lock",
        "snapshot",
        "migrate",
        "unlock",
        "start",
        "ready",
    ];
    let at: Vec<usize> = order.iter().map(|name| position(&events, name)).collect();
    assert!(at.windows(2).all(|pair| pair[0] < pair[1]), "{events:?}");
    assert_eq!(world.bin_bytes("liam"), "new liam");
    assert_eq!(world.bin_bytes("liamd"), "new liamd");
    assert_eq!(world.receipt_version(), "0.2.0");
    assert!(leftovers(world.bin.path()).unwrap().is_empty());
    assert!(!world.snapshot_dir().exists());
}

#[test]
fn an_up_to_date_install_says_so_and_stops_before_asking() {
    // Arrange
    let mut world = World::new();
    world.latest = "0.1.0";

    // Act
    let outcome = world.run(false).unwrap();

    // Assert
    assert_eq!(
        outcome,
        Outcome::UpToDate {
            version: "0.1.0".into()
        }
    );
    assert_eq!(world.events(), ["latest"]);
    assert!(
        world.printed().contains("up to date"),
        "{}",
        world.printed()
    );
}

#[test]
fn yes_skips_the_question() {
    // Arrange
    let world = World::new();

    // Act
    world.run(true).unwrap();

    // Assert
    assert!(!world.events().contains(&"ask".to_owned()));
}

#[test]
fn without_yes_the_owner_is_asked_before_the_download() {
    // Arrange
    let world = World::new();

    // Act
    world.run(false).unwrap();

    // Assert
    let events = world.events();
    assert!(position(&events, "ask") < position(&events, "download v0.2.0"));
}

#[test]
fn a_no_answer_downloads_nothing() {
    // Arrange
    let mut world = World::new();
    world.answer = false;

    // Act
    let outcome = world.run(false).unwrap();

    // Assert
    assert_eq!(outcome, Outcome::Declined);
    assert_eq!(world.events(), ["latest", "ask"]);
    assert_eq!(world.bin_bytes("liam"), "old liam");
}

#[test]
fn no_terminal_and_no_yes_refuses_without_downloading() {
    // Arrange
    let mut world = World::new();
    world.terminal = false;

    // Act
    let error = world.run(false).unwrap_err();

    // Assert
    assert!(format!("{error:#}").contains("--yes"), "{error:#}");
    assert_eq!(world.events(), ["latest"]);
}

#[test]
fn not_enough_free_space_stops_before_anything_changes() {
    // Arrange
    let mut world = World::new();
    world.free_bytes = 1;

    // Act
    let error = world.run(true).unwrap_err();

    // Assert
    assert!(format!("{error:#}").contains("free space"), "{error:#}");
    assert!(!world.events().contains(&"stop".to_owned()));
    assert_eq!(world.bin_bytes("liam"), "old liam");
    assert!(leftovers(world.bin.path()).unwrap().is_empty());
}

#[test]
fn a_migration_failure_restores_the_binaries_and_the_store_and_restarts() {
    // Arrange
    let mut world = World::new();
    world.fail_migrate = true;

    // Act
    let error = world.run(true).unwrap_err();

    // Assert
    assert!(format!("{error:#}").contains("migrate boom"), "{error:#}");
    assert_old_install_restored(&world, &world.events());
}

fn assert_rolled_back_with_the_log_kept(world: &World, error: &anyhow::Error) {
    let text = error.to_string();
    assert!(
        text.starts_with(
            "UPGRADE FAILED: the new daemon did not become ready. Rolled back to 0.1.0.\n"
        ),
        "{text}"
    );
    let events = world.events();
    assert!(position(&events, "save") < position(&events, "restore database"));
    assert!(!events.contains(&"restore".to_owned()), "{events:?}");
    assert_eq!(world.bin_bytes("liam"), "old liam");
    assert_eq!(world.bin_bytes("liamd"), "old liamd");
    assert_eq!(world.receipt_version(), "0.1.0");
    assert_eq!(world.journal(), None);
    assert!(leftovers(world.bin.path()).unwrap().is_empty());
}

fn unresolved(world: &World) -> Option<String> {
    unresolved_failure(world.home.path())
}

#[test]
fn a_new_job_that_does_not_start_is_rolled_back() {
    // Arrange
    let mut world = World::new();
    world.fail_start = true;

    // Act
    let error = world.run(true).unwrap_err();

    // Assert
    assert!(error.to_string().contains("refused to start"), "{error}");
    assert_rolled_back_with_the_log_kept(&world, &error);
}

#[test]
fn a_new_daemon_that_never_gets_ready_is_rolled_back_and_stays_reported() {
    // Arrange
    let mut world = World::new();
    world.fail_ready = true;
    crate::test_logs::capture();

    // Act
    let error = world.run(true).unwrap_err();

    // Assert
    assert_rolled_back_with_the_log_kept(&world, &error);
    let logged = crate::test_logs::captured();
    assert!(
        logged.contains("ERROR") && logged.contains("UPGRADE FAILED"),
        "{logged}"
    );
    assert_eq!(unresolved(&world), Some(error.to_string()));
}

#[test]
fn a_killed_upgrade_whose_daemon_is_not_ready_on_the_next_run_is_rolled_back() {
    // Arrange
    let mut world = World::new();
    world.die_after_ready = true;
    world.run_killed();
    world.die_after_ready = false;
    world.version = "0.2.0";
    world.fail_ready = true;
    world.events.lock().unwrap().clear();

    // Act
    let error = world.run(true).unwrap_err();

    // Assert
    assert_rolled_back_with_the_log_kept(&world, &error);
}

/// The new version stays, unharmed, with what a later run or the owner needs.
fn assert_new_version_kept(world: &World, error: &anyhow::Error, why: &str) {
    let text = error.to_string();
    assert!(
        text.starts_with(
            "UPGRADE FAILED: the new daemon did not become ready. liam 0.2.0 is still installed.\n"
        ),
        "{text}"
    );
    assert!(text.contains(why), "{text}");
    let events = world.events();
    assert!(
        !events.iter().any(|e| e.starts_with("restore")),
        "{events:?}"
    );
    assert_eq!(world.bin_bytes("liamd"), "new liamd");
    assert_eq!(world.journal().as_deref(), Some("serving 0.2.0"));
    assert!(unresolved(world).is_some());
}

#[test]
fn a_store_that_cannot_be_saved_is_not_rolled_back_and_the_job_comes_back() {
    // Arrange
    let mut world = World::new();
    world.fail_ready = true;
    world.fail_save = true;

    // Act
    let error = world.run(true).unwrap_err();

    // Assert
    assert_new_version_kept(&world, &error, "save boom");
    assert_eq!(world.events().last().map(String::as_str), Some("start"));
    assert!(!world.liam_dir().join("upgrade-failed.partial").exists());
}

#[test]
fn an_upgrade_without_both_old_binaries_is_not_rolled_back() {
    // Arrange
    let mut world = World::new();
    world.version = "0.2.0";
    leave_a_killed_swap(&world);
    world.write_journal("serving 0.2.0");
    for name in ["liam.prev", "liamd.prev"] {
        std::fs::remove_file(world.bin.path().join(name)).unwrap();
    }
    world.fail_ready = true;

    // Act
    let error = world.run(true).unwrap_err();

    // Assert
    assert_new_version_kept(&world, &error, "old binaries are no longer both in");
}

#[test]
fn an_upgrade_that_had_finished_is_not_rolled_back_for_a_later_failure() {
    // Arrange: killed after the receipt, before the clean up.
    let mut world = World::new();
    world.version = "0.2.0";
    world.write_receipt(InstallMethod::Script, "0.2.0");
    leave_a_killed_swap(&world);
    world.write_journal("serving 0.2.0");
    world.fail_ready = true;

    // Act
    let error = world.run(true).unwrap_err();

    // Assert
    assert_new_version_kept(&world, &error, "was ready once");
}

#[test]
fn a_later_run_that_finishes_the_upgrade_resolves_its_failure() {
    // Arrange
    let mut world = World::new();
    world.fail_ready = true;
    world.fail_save = true;
    world.run(true).unwrap_err();
    world.version = "0.2.0";
    world.fail_ready = false;

    // Act
    world.run(true).unwrap();

    // Assert
    assert_finished_without_a_restore(&world);
    assert_eq!(unresolved(&world), None);
}

#[test]
fn an_install_that_liam_does_not_own_keeps_its_binaries_and_snapshot() {
    for homebrew in [true, false] {
        // Arrange
        let mut world = World::new();
        if homebrew {
            world.write_receipt(InstallMethod::Homebrew, "0.1.0");
        } else {
            std::fs::remove_file(receipt::receipt_path(world.home.path())).unwrap();
        }
        world.fail_ready = true;

        // Act
        let error = world.run(true).unwrap_err();

        // Assert
        let text = error.to_string();
        assert!(
            text.starts_with("UPGRADE FAILED: the new daemon did not become ready. liam 0.1.0 is"),
            "{text}"
        );
        assert!(text.contains("cannot replace them"), "{text}");
        assert!(!world.events().iter().any(|e| e.starts_with("restore")));
        assert_eq!(world.bin_bytes("liam"), "old liam");
        assert!(world.snapshot_dir().join("meta.json").is_file());
        assert_eq!(world.journal().as_deref(), Some("held newer-writes"));
        assert!(unresolved(&world).is_some());
    }
}

#[test]
fn events_the_old_daemon_refused_are_reported_and_outlive_a_later_upgrade() {
    for (refused, said) in [
        (Some(3), "could not apply 3 of the events"),
        (None, "could not check"),
    ] {
        // Arrange
        let mut world = World::new();
        world.fail_ready = true;
        world.refused = refused;

        // Act
        let error = world.run(true).unwrap_err();
        world.fail_ready = false;
        world.run(true).unwrap();

        // Assert
        assert!(error.to_string().contains(said), "{error}");
        assert_eq!(unresolved(&world), Some(error.to_string()));
        assert!(world.printed().contains("is not resolved"));
    }
}

#[test]
fn a_second_failure_still_names_the_copy_of_the_first() {
    // Arrange
    let mut world = World::new();
    world.fail_ready = true;
    world.refused = Some(1);
    world.run(true).unwrap_err();
    let saved = |world: &World| {
        failure::read(world.home.path())
            .unwrap()
            .unwrap()
            .saved
            .unwrap()
    };
    let first = saved(&world);

    // Act
    let error = world.run(true).unwrap_err();

    // Assert
    assert_ne!(saved(&world), first);
    assert!(
        error
            .to_string()
            .contains(&format!("Saved copy of an earlier failure: {first}")),
        "{error}"
    );
}

#[test]
fn clearing_a_failure_keeps_the_saved_copy_and_says_where_it_is() {
    // Arrange
    let mut world = World::new();
    world.fail_ready = true;
    world.run(true).unwrap_err();
    let saved = failure::read(world.home.path())
        .unwrap()
        .unwrap()
        .saved
        .unwrap();

    // Act
    let said = clear_failure(world.home.path()).unwrap();
    let again = clear_failure(world.home.path()).unwrap();

    // Assert
    assert!(said.contains(&saved), "{said}");
    assert!(Path::new(&saved).is_dir());
    assert_eq!(unresolved(&world), None);
    assert!(again.contains("no failed upgrade"), "{again}");
}

#[test]
fn a_failure_is_not_cleared_while_its_rollback_is_unfinished() {
    // Arrange
    let world = World::new();
    world.write_journal("rollback restoring-database upgrade-failed-1");

    // Act
    let error = clear_failure(world.home.path()).unwrap_err();

    // Assert
    assert!(error.to_string().contains("not finished"), "{error}");
    assert!(world.journal().is_some());
}

#[test]
fn a_failure_record_that_cannot_be_read_is_reported_until_it_is_cleared() {
    // Arrange
    let world = World::new();
    std::fs::write(world.liam_dir().join("upgrade-failed.toml"), "not = [valid").unwrap();

    // Act
    let reported = unresolved(&world);
    clear_failure(world.home.path()).unwrap();

    // Assert
    assert!(reported.is_some_and(|text| text.contains("--clear-failure")));
    assert_eq!(unresolved(&world), None);
}

#[test]
fn the_daemon_logs_an_error_while_a_failure_is_unresolved() {
    // Arrange
    let mut world = World::new();
    world.fail_ready = true;
    world.run(true).unwrap_err();

    // Act
    crate::test_logs::capture();
    log_unresolved_failure(world.home.path());
    let unresolved = crate::test_logs::captured();
    clear_failure(world.home.path()).unwrap();
    crate::test_logs::capture();
    log_unresolved_failure(world.home.path());

    // Assert
    assert!(unresolved.contains("ERROR"), "{unresolved}");
    assert!(unresolved.contains("Rolled back to 0.1.0"), "{unresolved}");
    assert_eq!(crate::test_logs::captured(), "");
}

#[test]
fn the_store_opens_only_at_the_rollback_steps_that_leave_it_whole() {
    for (step, opens) in [
        ("restoring-database", false),
        ("trying-newer-log", true),
        ("restoring-log", false),
        ("replacing-log", false),
        ("trying-old-log", true),
    ] {
        // Arrange
        let world = World::new();
        let entry = format!("rollback {step} upgrade-failed-1");
        world.write_journal(&entry);

        // Act
        let settled = recovery::settle_pending_entry(world.home.path());

        // Assert
        assert_eq!(settled.is_ok(), opens, "{step}");
        assert_eq!(world.journal(), Some(entry));
    }
}

#[test]
fn a_rollback_that_a_release_without_a_journal_moved_past_is_dropped() {
    // Arrange: that release put its own snapshot beside the one of the rollback.
    let mut world = World::new();
    world.latest = "0.1.0";
    world.write_journal("rollback restoring-log upgrade-failed-1");
    std::fs::create_dir_all(world.liam_dir().join("upgrade-failed-1/upgrade-snapshot")).unwrap();
    std::fs::create_dir_all(world.snapshot_dir()).unwrap();

    // Act
    world.run(true).unwrap();

    // Assert
    assert!(!world.events().iter().any(|e| e.starts_with("restore")));
    assert_eq!(world.journal(), None);
}

#[test]
fn a_rollback_whose_daemon_never_gets_ready_says_so_and_keeps_the_snapshot() {
    // Arrange
    let mut world = World::new();
    world.fail_migrate = true;
    world.fail_ready = true;
    world.fail_ready_always = true;

    // Act
    let error = world.run(true).unwrap_err();

    // Assert
    let text = format!("{error:#}");
    assert!(text.contains("going back also failed"), "{text}");
    assert!(text.contains("start the job"), "{text}");
    assert!(!text.contains("the previous version is back"), "{text}");
    assert!(world.snapshot_dir().exists());
}

#[test]
fn a_homebrew_migration_failure_restores_the_store_and_restarts_the_job() {
    // Arrange
    let mut world = World::new();
    world.write_receipt(InstallMethod::Homebrew, "0.1.0");
    world.fail_migrate = true;

    // Act
    let error = world.run(true).unwrap_err();

    // Assert
    assert!(format!("{error:#}").contains("migrate boom"), "{error:#}");
    let events = world.events();
    assert!(position(&events, "snapshot") < position(&events, "migrate"));
    assert!(position(&events, "migrate") < position(&events, "restore"));
    assert!(position(&events, "restore") < position(&events, "start"));
    assert_eq!(
        events.last().map(String::as_str),
        Some("ready"),
        "{events:?}"
    );
    assert!(!world.snapshot_dir().exists());
}

#[test]
fn a_homebrew_install_prints_the_brew_command_and_migrates_without_touching_binaries() {
    // Arrange
    let world = World::new();
    world.write_receipt(InstallMethod::Homebrew, "0.1.0");

    // Act
    let outcome = world.run(true).unwrap();

    // Assert
    assert_eq!(outcome, Outcome::Migrated);
    assert!(world.printed().contains("brew upgrade liam"));
    let events = world.events();
    assert!(
        !events.iter().any(|e| e.starts_with("download")),
        "{events:?}"
    );
    assert!(position(&events, "stop") < position(&events, "snapshot"));
    assert!(position(&events, "snapshot") < position(&events, "migrate"));
    assert!(position(&events, "migrate") < position(&events, "start"));
    assert!(position(&events, "start") < position(&events, "ready"));
    assert!(!world.snapshot_dir().exists());
    assert_eq!(world.bin_bytes("liam"), "old liam");
    assert!(leftovers(world.bin.path()).unwrap().is_empty());
}

#[test]
fn an_unmanaged_install_stops_the_job_around_the_migration_and_leaves_the_binaries() {
    // Arrange
    let world = World::new();
    std::fs::remove_file(receipt::receipt_path(world.home.path())).unwrap();

    // Act
    let outcome = world.run(true).unwrap();

    // Assert
    assert_eq!(outcome, Outcome::Migrated);
    let events = world.events();
    assert!(position(&events, "stop") < position(&events, "migrate"));
    assert!(position(&events, "migrate") < position(&events, "start"));
    assert!(position(&events, "start") < position(&events, "ready"));
    assert_eq!(world.bin_bytes("liam"), "old liam");
    assert!(leftovers(world.bin.path()).unwrap().is_empty());
}

/// What a run killed after the swap leaves: new binaries in place, the old ones
/// as `.prev`, a snapshot and a staging folder.
fn leave_a_killed_swap(world: &World) {
    std::fs::write(world.bin.path().join("liam"), b"new liam").unwrap();
    std::fs::write(world.bin.path().join("liamd"), b"new liamd").unwrap();
    std::fs::write(world.bin.path().join("liam.prev"), b"old liam").unwrap();
    std::fs::write(world.bin.path().join("liamd.prev"), b"old liamd").unwrap();
    std::fs::create_dir(world.bin.path().join(format!("{STAGING_PREFIX}9-9"))).unwrap();
    std::fs::create_dir_all(world.snapshot_dir()).unwrap();
    std::fs::write(world.snapshot_dir().join("meta.json"), b"snapshot").unwrap();
}

#[test]
fn leftovers_from_a_run_killed_before_the_start_are_rolled_back() {
    // Arrange: the new binaries run, and the receipt still names the old version.
    let mut world = World::new();
    world.version = "0.2.0";
    leave_a_killed_swap(&world);
    world.write_journal("swapping");

    // Act
    let outcome = world.run(true).unwrap();

    // Assert
    assert_eq!(
        outcome,
        Outcome::UpToDate {
            version: "0.2.0".into()
        }
    );
    let events = world.events();
    assert!(position(&events, "stop") < position(&events, "restore"));
    assert_old_install_restored(&world, &events[..events.len() - 1]);
}

#[test]
fn leftovers_from_a_run_that_reached_ready_are_removed_and_the_new_binaries_stay() {
    // Arrange: the receipt was updated, so the run got as far as ready.
    let mut world = World::new();
    world.version = "0.2.0";
    world.write_receipt(InstallMethod::Script, "0.2.0");
    leave_a_killed_swap(&world);

    // Act
    let outcome = world.run(true).unwrap();

    // Assert
    assert_eq!(
        outcome,
        Outcome::UpToDate {
            version: "0.2.0".into()
        }
    );
    assert!(!world.events().contains(&"restore".to_owned()));
    assert_eq!(world.bin_bytes("liam"), "new liam");
    assert_eq!(world.bin_bytes("liamd"), "new liamd");
    assert!(leftovers(world.bin.path()).unwrap().is_empty());
    assert!(!world.snapshot_dir().exists());
}

#[test]
fn a_snapshot_left_before_any_swap_is_removed_without_a_restore() {
    // Arrange
    let world = World::new();
    std::fs::create_dir_all(world.snapshot_dir()).unwrap();
    std::fs::write(world.snapshot_dir().join("meta.json"), b"snapshot").unwrap();
    let mut world = world;
    world.latest = "0.1.0";

    // Act
    world.run(true).unwrap();

    // Assert
    assert!(!world.events().contains(&"restore".to_owned()));
    assert!(!world.snapshot_dir().exists());
    assert_eq!(world.bin_bytes("liam"), "old liam");
}

#[test]
fn an_unreadable_receipt_is_reported_and_the_install_is_treated_as_unmanaged() {
    // Arrange
    let world = World::new();
    std::fs::write(receipt::receipt_path(world.home.path()), b"not = [valid").unwrap();

    // Act
    let outcome = world.run(true).unwrap();

    // Assert
    assert_eq!(outcome, Outcome::Migrated);
    assert!(
        world.printed().contains("does not parse"),
        "{}",
        world.printed()
    );
}

#[test]
fn a_snapshot_left_beside_a_missing_bin_dir_is_removed() {
    // Arrange
    let mut world = World::new();
    world.latest = "0.1.0";
    std::fs::create_dir_all(world.snapshot_dir()).unwrap();
    std::fs::remove_dir_all(world.bin.path()).unwrap();

    // Act
    let outcome = world.run(true);

    // Assert
    assert!(outcome.is_ok(), "{outcome:?}");
    assert!(!world.snapshot_dir().exists());
}

#[test]
fn a_job_that_will_not_stop_is_started_again_and_nothing_is_swapped() {
    // Arrange
    let mut world = World::new();
    world.fail_stop = true;

    // Act
    let error = world.run(true).unwrap_err();

    // Assert
    let text = format!("{error:#}");
    assert!(text.contains("refused to stop"), "{text}");
    assert!(text.contains("the previous version is back"), "{text}");
    let events = world.events();
    assert!(position(&events, "stop") < position(&events, "start"));
    assert!(!events.contains(&"snapshot".to_owned()), "{events:?}");
    assert_eq!(world.bin_bytes("liam"), "old liam");
    assert!(leftovers(world.bin.path()).unwrap().is_empty());
}

#[test]
fn a_rollback_with_no_snapshot_restores_only_the_binaries() {
    // Arrange: the owner removed the snapshot of a run killed after the swap.
    let mut world = World::new();
    world.version = "0.2.0";
    leave_a_killed_swap(&world);
    world.write_journal("swapping");
    std::fs::remove_dir_all(world.snapshot_dir()).unwrap();

    // Act
    let outcome = world.run(true).unwrap();

    // Assert
    assert_eq!(
        outcome,
        Outcome::UpToDate {
            version: "0.2.0".into()
        }
    );
    assert!(!world.events().contains(&"restore".to_owned()));
    assert_eq!(world.bin_bytes("liam"), "old liam");
    assert!(leftovers(world.bin.path()).unwrap().is_empty());
}

#[test]
fn a_migration_failure_whose_restore_also_fails_keeps_the_snapshot_and_says_where() {
    // Arrange
    let mut world = World::new();
    world.write_receipt(InstallMethod::Homebrew, "0.1.0");
    world.fail_migrate = true;
    world.fail_restore = true;

    // Act
    let error = world.run(true).unwrap_err();

    // Assert
    let text = format!("{error:#}");
    assert!(text.contains("going back also failed"), "{text}");
    assert!(text.contains("restore boom"), "{text}");
    assert!(
        text.contains(&world.snapshot_dir().display().to_string()),
        "{text}"
    );
}

#[test]
fn a_snapshot_path_that_cannot_be_removed_stops_the_upgrade_with_the_path() {
    // Arrange
    let world = World::new();
    std::fs::create_dir_all(world.home.path().join(".liam")).unwrap();
    std::fs::write(world.snapshot_dir(), b"a file where the folder belongs").unwrap();

    // Act
    let error = world.run(true).unwrap_err();

    // Assert
    let text = format!("{error:#}");
    assert!(text.contains("could not remove"), "{text}");
    assert!(
        text.contains(&world.snapshot_dir().display().to_string()),
        "{text}"
    );
}

#[test]
fn a_download_folder_that_cannot_be_removed_after_a_failed_upgrade_is_reported() {
    // Arrange
    let mut world = World::new();
    world.staging_is_file = true;

    // Act
    let error = world.run(true).unwrap_err();

    // Assert
    assert!(
        format!("{error:#}").contains("the previous version is back"),
        "{error:#}"
    );
    assert!(
        world
            .printed()
            .contains("could not remove the download folder"),
        "{}",
        world.printed()
    );
    assert_eq!(world.bin_bytes("liam"), "old liam");
}

#[test]
fn leftovers_that_cannot_be_cleaned_up_after_an_upgrade_only_warn() {
    // Arrange
    let mut world = World::new();
    world.snapshot_as_file = true;

    // Act
    let outcome = world.run(true).unwrap();

    // Assert
    assert_eq!(
        outcome,
        Outcome::Upgraded {
            from: "0.1.0".into(),
            to: "0.2.0".into()
        }
    );
    assert!(
        world
            .printed()
            .contains("could not clean up after the upgrade"),
        "{}",
        world.printed()
    );
    assert_eq!(world.receipt_version(), "0.2.0");
}

#[test]
fn an_up_to_date_install_still_pins_the_local_provider_for_an_arctic_store() {
    // Arrange
    let mut world = World::new();
    world.latest = "0.1.0";
    let config_path = world.home.path().join(".liam/liam.toml");
    std::fs::create_dir_all(config_path.parent().unwrap()).unwrap();
    std::fs::write(&config_path, "[embedder]\n").unwrap();
    let database = world.home.path().join("data/liam.db");
    let fingerprint = crate::embedder_fingerprint::EmbedderFingerprint {
        provider: crate::models::LOCAL_PROVIDER.to_string(),
        ..crate::embedder_fingerprint::EmbedderFingerprint::from_config(
            &crate::config::Config::with_mock_embedder(),
        )
    };
    crate::embedder_fingerprint::record(&database, &fingerprint).unwrap();

    // Act
    let outcome = world.run(false).unwrap();

    // Assert
    assert!(matches!(outcome, Outcome::UpToDate { .. }));
    assert_eq!(
        std::fs::read_to_string(&config_path).unwrap(),
        "[embedder]\nprovider = \"local\"\n"
    );
}

fn assert_finished_without_a_restore(world: &World) {
    assert!(!world.events().contains(&"restore".to_owned()));
    assert_eq!(world.bin_bytes("liam"), "new liam");
    assert_eq!(world.bin_bytes("liamd"), "new liamd");
    assert_eq!(world.receipt_version(), "0.2.0");
    assert!(leftovers(world.bin.path()).unwrap().is_empty());
    assert!(world.snapshot_dir().join("meta.json").is_file());
    let printed = world.printed();
    assert!(
        printed.contains(&world.snapshot_dir().display().to_string()),
        "{printed}"
    );
}

#[test]
fn a_run_killed_after_the_new_daemon_answered_is_finished_without_a_restore() {
    // Arrange
    let mut world = World::new();
    world.die_after_ready = true;
    world.run_killed();
    world.die_after_ready = false;
    world.version = "0.2.0";

    // Act
    world.run(true).unwrap();

    // Assert
    assert_finished_without_a_restore(&world);
}

#[test]
fn a_receipt_that_cannot_be_written_leaves_the_new_version_in_place_for_the_next_run() {
    // Arrange
    let mut world = World::new();
    world.block_receipt = true;
    let error = world.run(true).unwrap_err();
    assert!(format!("{error:#}").contains("not recorded"), "{error:#}");
    std::fs::remove_dir(world.receipt_temp()).unwrap();
    world.block_receipt = false;
    world.version = "0.2.0";

    // Act
    world.run(true).unwrap();

    // Assert
    assert_finished_without_a_restore(&world);
}

#[test]
fn the_snapshot_of_a_failed_rollback_survives_the_next_run() {
    // Arrange
    let mut world = World::new();
    world.fail_migrate = true;
    world.fail_restore = true;
    world.run(true).unwrap_err();
    world.fail_migrate = false;
    world.fail_restore = false;
    world.latest = "0.1.0";

    // Act
    world.run(true).unwrap();

    // Assert
    assert!(world.snapshot_dir().join("meta.json").is_file());
    assert!(!world.events().contains(&"restore".to_owned()));
}

#[test]
fn a_later_upgrade_sets_the_snapshot_of_a_failed_restore_aside() {
    // Arrange
    let mut world = World::new();
    world.write_receipt(InstallMethod::Homebrew, "0.1.0");
    world.fail_migrate = true;
    world.fail_restore = true;
    world.run(true).unwrap_err();
    world.fail_migrate = false;

    // Act
    world.run(true).unwrap();

    // Assert
    let kept = world.set_aside();
    assert_eq!(kept.len(), 1, "{kept:?}");
    assert!(kept[0].join("meta.json").is_file());
}

#[test]
fn a_snapshot_that_fails_leaves_the_older_one_in_place() {
    // Arrange
    let mut world = World::new();
    world.write_receipt(InstallMethod::Homebrew, "0.1.0");
    std::fs::create_dir_all(world.snapshot_dir()).unwrap();
    std::fs::write(world.snapshot_dir().join("meta.json"), b"older").unwrap();
    world.fail_snapshot = true;

    // Act
    let error = world.run(true).unwrap_err();

    // Assert
    assert!(format!("{error:#}").contains("snapshot boom"), "{error:#}");
    assert_eq!(
        std::fs::read(world.snapshot_dir().join("meta.json")).unwrap(),
        b"older"
    );
}

#[test]
fn a_rollback_killed_during_the_store_restore_is_retried_by_the_next_run() {
    // Arrange
    let mut world = World::new();
    world.fail_migrate = true;
    world.die_in_restore = true;
    world.run_killed();
    world.fail_migrate = false;
    world.die_in_restore = false;
    world.latest = "0.1.0";
    world.events.lock().unwrap().clear();

    // Act
    world.run(true).unwrap();

    // Assert
    let events = world.events();
    assert!(events.contains(&"restore".to_owned()), "{events:?}");
    assert_eq!(world.bin_bytes("liam"), "old liam");
    assert!(!world.snapshot_dir().exists());
}

#[test]
fn a_run_killed_during_the_migration_is_rolled_back_by_the_next_run() {
    // Arrange
    let mut world = World::new();
    world.die_in_migrate = true;
    world.run_killed();
    assert_eq!(world.journal().as_deref(), Some("swapping"));
    world.die_in_migrate = false;
    world.latest = "0.1.0";

    // Act
    world.run(true).unwrap();

    // Assert
    let events = world.events();
    assert_old_install_restored(&world, &events[..events.len() - 1]);
}

#[test]
fn a_run_killed_between_the_two_renames_is_rolled_back_by_the_next_run() {
    // Arrange: only `liam` was swapped.
    let mut world = World::new();
    world.version = "0.2.0";
    leave_a_half_done_swap(&world);
    world.write_journal("swapping");

    // Act
    world.run(true).unwrap();

    // Assert
    let events = world.events();
    assert_old_install_restored(&world, &events[..events.len() - 1]);
}

/// What a run killed between the two renames leaves: `liam` is new, `liamd` old.
fn leave_a_half_done_swap(world: &World) {
    leave_a_killed_swap(world);
    std::fs::remove_file(world.bin.path().join("liamd.prev")).unwrap();
    std::fs::write(world.bin.path().join("liamd"), b"old liamd").unwrap();
}

#[test]
fn prev_files_without_an_entry_are_finished_and_the_snapshot_is_held() {
    // Arrange: a release that kept no entry was killed after its daemon served.
    let mut world = World::new();
    world.version = "0.2.0";
    leave_a_killed_swap(&world);

    // Act
    world.run(true).unwrap();

    // Assert
    assert_finished_without_a_restore(&world);
    assert_eq!(world.journal().as_deref(), Some("held newer-writes"));
}

#[test]
fn a_half_done_swap_whose_old_daemon_may_have_served_goes_back_without_the_store() {
    for entry in [None, Some("serving 0.1.0")] {
        // Arrange
        let mut world = World::new();
        world.version = "0.2.0";
        leave_a_half_done_swap(&world);
        if let Some(entry) = entry {
            world.write_journal(entry);
        }

        // Act
        world.run(true).unwrap();

        // Assert
        assert!(!world.events().contains(&"restore".to_owned()), "{entry:?}");
        assert_eq!(world.bin_bytes("liam"), "old liam", "{entry:?}");
        assert_eq!(world.bin_bytes("liamd"), "old liamd", "{entry:?}");
        assert_eq!(world.receipt_version(), "0.1.0", "{entry:?}");
        assert!(
            world.snapshot_dir().join("meta.json").is_file(),
            "{entry:?}"
        );
    }
}

#[test]
fn a_restore_whose_end_cannot_be_recorded_does_not_start_the_job() {
    for method in [InstallMethod::Script, InstallMethod::Homebrew] {
        // Arrange
        let mut world = World::new();
        world.write_receipt(method, "0.1.0");
        world.fail_migrate = true;
        world.block_journal = true;

        // Act
        let error = world.run(true).unwrap_err();

        // Assert
        assert!(
            format!("{error:#}").contains("was not started"),
            "{method:?}: {error:#}"
        );
        let events = world.events();
        assert!(!events.contains(&"start".to_owned()), "{events:?}");
        assert_eq!(world.journal().as_deref(), Some("restoring"), "{method:?}");
    }
}

#[test]
fn a_killed_restore_is_retried_for_an_install_that_liam_does_not_own() {
    for homebrew in [true, false] {
        // Arrange
        let mut world = World::new();
        if homebrew {
            world.write_receipt(InstallMethod::Homebrew, "0.1.0");
        } else {
            std::fs::remove_file(receipt::receipt_path(world.home.path())).unwrap();
        }
        world.fail_migrate = true;
        world.die_in_restore = true;
        world.run_killed();
        world.fail_migrate = false;
        world.die_in_restore = false;
        world.events.lock().unwrap().clear();

        // Act
        world.run(true).unwrap();

        // Assert
        let events = world.events();
        assert!(
            position(&events, "restore") < position(&events, "start"),
            "{events:?}"
        );
        assert!(
            position(&events, "restore") < position(&events, "snapshot"),
            "{events:?}"
        );
        assert!(!world.snapshot_dir().exists());
        assert_eq!(world.journal(), None);
    }
}

#[test]
fn a_store_that_a_daemon_used_before_the_lock_is_not_restored() {
    // Arrange
    let mut world = World::new();
    world.version = "0.2.0";
    leave_a_killed_swap(&world);
    world.write_journal("swapping");
    world.serve_before_lock = true;

    // Act
    let error = world.run(true).unwrap_err();

    // Assert
    assert!(
        format!("{error:#}").contains("used the store meanwhile"),
        "{error:#}"
    );
    assert!(!world.events().contains(&"restore".to_owned()));
    assert_eq!(world.bin_bytes("liam"), "new liam");
}

#[test]
fn a_restore_over_another_database_changes_nothing() {
    for entry in ["restoring", "swapping"] {
        // Arrange
        let mut world = World::new();
        leave_a_killed_swap(&world);
        world.write_journal(entry);
        world.other_database = true;

        // Act
        let error = world.run(true).unwrap_err();

        // Assert
        assert!(
            format!("{error:#}").contains("another database"),
            "{error:#}"
        );
        assert_eq!(world.journal().as_deref(), Some(entry));
        assert_eq!(world.bin_bytes("liam"), "new liam", "{entry}");
        let events = world.events();
        assert!(!events.contains(&"stop".to_owned()), "{events:?}");
        assert!(!events.contains(&"start".to_owned()), "{events:?}");
    }
}

#[test]
fn a_restore_that_failed_is_reported_as_failed_on_every_later_run() {
    // Arrange
    let mut world = World::new();
    world.fail_migrate = true;
    world.fail_restore = true;
    world.run(true).unwrap_err();
    assert_eq!(world.journal().as_deref(), Some("held restore-failed"));
    world.latest = "0.1.0";

    // Act
    world.run(true).unwrap();

    // Assert
    let printed = world.printed();
    assert!(printed.contains("could not be put back"), "{printed}");
    assert!(printed.contains("do not delete"), "{printed}");
}

#[test]
fn an_entry_whose_snapshot_the_owner_deleted_is_cleared() {
    // Arrange
    let mut world = World::new();
    world.latest = "0.1.0";
    world.write_journal("held newer-writes");

    // Act
    world.run(true).unwrap();

    // Assert
    assert_eq!(world.journal(), None);
}

#[test]
fn a_snapshot_that_fails_leaves_no_partial_copy() {
    // Arrange
    let mut world = World::new();
    world.fail_snapshot = true;

    // Act
    world.run(true).unwrap_err();

    // Assert
    assert!(!world.partial_dir().exists());
}

#[test]
fn a_partial_snapshot_of_a_killed_run_is_removed_by_the_next_run() {
    // Arrange
    let mut world = World::new();
    world.latest = "0.1.0";
    std::fs::create_dir_all(world.partial_dir()).unwrap();

    // Act
    world.run(true).unwrap();

    // Assert
    assert!(!world.partial_dir().exists());
}

#[test]
fn an_open_delete_job_stops_the_upgrade_before_any_snapshot() {
    // Arrange
    let mut world = World::new();
    world.open_delete = true;

    // Act
    let error = world.run(true).unwrap_err();

    // Assert
    assert!(format!("{error:#}").contains("job-7"), "{error:#}");
    assert!(!world.events().contains(&"snapshot".to_owned()));
    assert!(!world.snapshot_dir().exists());
}
