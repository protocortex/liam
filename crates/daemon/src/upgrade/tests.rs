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
}

impl Releases for FakeReleases {
    fn latest_version(&self) -> anyhow::Result<String> {
        note(&self.events, "latest");
        Ok(self.latest.clone())
    }

    fn download(&self, tag: &str, dest_dir: &Path) -> anyhow::Result<Staged> {
        note(&self.events, &format!("download {tag}"));
        let dir = dest_dir.join(format!("{STAGING_PREFIX}1-1"));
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
}

impl Store for FakeStore {
    fn database_path(&self) -> anyhow::Result<PathBuf> {
        Ok(self.database.clone())
    }
    fn snapshot(&self, dir: &Path) -> anyhow::Result<()> {
        note(&self.events, "snapshot");
        std::fs::create_dir_all(dir)?;
        std::fs::write(dir.join("meta.json"), b"snapshot")?;
        Ok(())
    }
    fn restore(&self, dir: &Path) -> anyhow::Result<()> {
        anyhow::ensure!(dir.join("meta.json").is_file(), "no snapshot to restore");
        note(&self.events, "restore");
        Ok(())
    }
}

struct FakeMigrator {
    events: Events,
    fail: bool,
}

impl Migrator for FakeMigrator {
    fn migrate(&self) -> anyhow::Result<()> {
        note(&self.events, "migrate");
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
}

impl Readiness for FakeReadiness {
    fn wait_ready(&self, _socket: &Path, _timeout: Duration) -> anyhow::Result<()> {
        let first = self.waits.fetch_add(1, Ordering::SeqCst) == 0;
        note(&self.events, "ready");
        anyhow::ensure!(!(self.fail && (first || self.fail_always)), "ready boom");
        Ok(())
    }
}

struct Guard(Events);

impl Drop for Guard {
    fn drop(&mut self) {
        note(&self.0, "unlock");
    }
}

struct FakeLocker(Events);

impl StoreLocker for FakeLocker {
    fn lock(&self, _database: &Path) -> anyhow::Result<Box<dyn Send>> {
        note(&self.0, "lock");
        Ok(Box::new(Guard(self.0.clone())))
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
    fail_start: bool,
    fail_ready: bool,
    fail_ready_always: bool,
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
            fail_start: false,
            fail_ready: false,
            fail_ready_always: false,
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

    fn exe(&self) -> PathBuf {
        self.bin.path().join("liam")
    }

    fn run(&self, yes: bool) -> anyhow::Result<Outcome> {
        let releases = FakeReleases {
            events: self.events.clone(),
            latest: self.latest.to_owned(),
        };
        let confirm = FakeConfirm {
            events: self.events.clone(),
            answer: self.answer,
        };
        let service = FakeService {
            events: self.events.clone(),
            fail_start: self.fail_start,
            starts: AtomicUsize::new(0),
        };
        let store = FakeStore {
            events: self.events.clone(),
            database: self.home.path().join("data/liam.db"),
        };
        let migrator = FakeMigrator {
            events: self.events.clone(),
            fail: self.fail_migrate,
        };
        let readiness = FakeReadiness {
            events: self.events.clone(),
            fail: self.fail_ready,
            fail_always: self.fail_ready_always,
            waits: AtomicUsize::new(0),
        };
        let locker = FakeLocker(self.events.clone());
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

#[test]
fn a_start_failure_restores_the_binaries_and_the_store_and_restarts() {
    // Arrange
    let mut world = World::new();
    world.fail_start = true;

    // Act
    let error = world.run(true).unwrap_err();

    // Assert
    assert!(
        format!("{error:#}").contains("refused to start"),
        "{error:#}"
    );
    assert_old_install_restored(&world, &world.events());
}

#[test]
fn a_daemon_that_never_gets_ready_restores_the_binaries_and_the_store_and_restarts() {
    // Arrange
    let mut world = World::new();
    world.fail_ready = true;

    // Act
    let error = world.run(true).unwrap_err();

    // Assert
    let text = format!("{error:#}");
    assert!(text.contains("ready boom"), "{text}");
    assert_old_install_restored(&world, &world.events());
}

#[test]
fn a_rollback_whose_daemon_never_gets_ready_says_so_and_keeps_the_snapshot() {
    // Arrange
    let mut world = World::new();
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
fn leftovers_from_a_run_that_never_reached_ready_are_rolled_back() {
    // Arrange: the new binaries run, and the receipt still names the old version.
    let mut world = World::new();
    world.version = "0.2.0";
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
