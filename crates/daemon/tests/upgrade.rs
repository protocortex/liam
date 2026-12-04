// SPDX-License-Identifier: Apache-2.0
//! `liam upgrade` over fresh v0.1.1 stores, with the daemon, the lock, the disk,
//! the keychain, the prompt, the copies and the rebuild all injected. Nothing
//! here touches the real keychain, launchd or `~/.liam`.

mod support;

use std::path::Path;
use std::sync::{Arc, Mutex};

use async_trait::async_trait;
use liam_daemon::config::{Config, EncryptionConfig, MasterKeySource};
use liam_daemon::event_log;
use liam_daemon::storelock::StoreLock;
use liam_daemon::upgrade::{
    run, store_bytes, Confirm, DaemonControl, DiskSpace, Env, FileCopier, Options, Outcome,
    Question, Rebuilder, StoreLocker, SystemLocker,
};
use liam_log::crypto::{KeychainItems, LockedKeychain, MemoryKeychain};
use support::v011::{V011Store, OLD_CONFIG_COMMENT, REMOVED_KEYS, SECRET_PREFIX};

const KEYCHAIN_SOURCE: &str = "[encryption]\nmaster_key = \"keychain\"\n";
const MARKER: &str = "upgrade-v0.2.marker";
const BACKUP_DIR: &str = "backup-v0.1";
const CONFIG_BACKUP: &str = "liam.toml.v0.1.bak";

type Events = Arc<Mutex<Vec<String>>>;

fn note(events: &Events, what: &str) {
    events.lock().unwrap().push(what.to_owned());
}

fn noted(events: &Events) -> Vec<String> {
    events.lock().unwrap().clone()
}

/// A daemon that holds the real store lock until it is stopped.
struct FakeDaemon {
    events: Events,
    lock: Mutex<Option<StoreLock>>,
    /// A start that never happens, as when the upgrade is killed first.
    fail_start: bool,
}

impl FakeDaemon {
    fn running(events: &Events, database: &Path) -> Self {
        Self {
            events: events.clone(),
            lock: Mutex::new(Some(StoreLock::acquire(database).unwrap())),
            fail_start: false,
        }
    }

    fn stopped(events: &Events) -> Self {
        Self {
            events: events.clone(),
            lock: Mutex::new(None),
            fail_start: false,
        }
    }
}

impl DaemonControl for FakeDaemon {
    fn stop(&self) -> anyhow::Result<bool> {
        note(&self.events, "stop");
        Ok(self.lock.lock().unwrap().take().is_some())
    }

    fn start(&self) -> anyhow::Result<()> {
        note(&self.events, "start");
        anyhow::ensure!(!self.fail_start, "the daemon did not start");
        Ok(())
    }
}

struct RecordingLocker(Events);

impl StoreLocker for RecordingLocker {
    fn lock(&self, database: &Path) -> anyhow::Result<Box<dyn Send>> {
        let guard = SystemLocker.lock(database)?;
        note(&self.0, "lock");
        Ok(guard)
    }
}

struct FakeDisk {
    events: Events,
    available: u64,
}

impl DiskSpace for FakeDisk {
    fn available(&self, _path: &Path) -> anyhow::Result<u64> {
        note(&self.events, "space");
        Ok(self.available)
    }
}

struct Answers {
    upgrade: bool,
    delete_backup: bool,
    asked: Mutex<Vec<Question>>,
}

impl Answers {
    fn new(upgrade: bool, delete_backup: bool) -> Self {
        Self {
            upgrade,
            delete_backup,
            asked: Mutex::new(Vec::new()),
        }
    }
}

impl Confirm for Answers {
    fn confirm(&self, question: Question) -> bool {
        self.asked.lock().unwrap().push(question);
        match question {
            Question::Upgrade => self.upgrade,
            Question::DeleteBackup => self.delete_backup,
        }
    }
}

/// Copies whole files, or only the first half of each when `truncate` is set.
struct Copier {
    events: Events,
    truncate: bool,
}

impl FileCopier for Copier {
    fn copy(&self, from: &Path, to: &Path) -> std::io::Result<()> {
        note(&self.events, "copy");
        if self.truncate {
            let bytes = std::fs::read(from)?;
            return std::fs::write(to, &bytes[..bytes.len() / 2]);
        }
        std::fs::copy(from, to).map(drop)
    }
}

/// Stands in for the rebuild. It checks the store lock is still held.
struct FakeRebuild {
    events: Events,
    database: std::path::PathBuf,
    log_dir: std::path::PathBuf,
    fail: bool,
    break_log: bool,
}

#[async_trait(?Send)]
impl Rebuilder for FakeRebuild {
    async fn rebuild(&self, config: &Config, _config_path: &Path) -> anyhow::Result<()> {
        note(&self.events, "rebuild");
        assert!(
            StoreLock::acquire(&self.database).is_err(),
            "the lock must be held during the rebuild"
        );
        assert!(
            config.ignored_tuning_keys.is_empty(),
            "the rebuild sees the migrated config"
        );
        anyhow::ensure!(!self.fail, "the rebuild failed");
        if self.break_log {
            std::fs::remove_file(self.log_dir.join(liam_log::crypto::REGISTRY_FILE))?;
        }
        Ok(())
    }
}

struct Rig {
    store: V011Store,
    events: Events,
    keychain: Arc<dyn KeychainItems>,
    daemon: FakeDaemon,
    disk_available: u64,
    answers: Answers,
    truncate: bool,
    fail_rebuild: bool,
    break_log: bool,
    config_only: bool,
    _dir: tempfile::TempDir,
}

impl Rig {
    async fn new(nodes: usize, key_lines: &str) -> Self {
        let dir = tempfile::tempdir().unwrap();
        let events: Events = Arc::default();
        let store = V011Store::build(dir.path(), nodes, key_lines).await;
        let daemon = FakeDaemon::running(&events, &store.database);
        Self {
            store,
            events,
            keychain: Arc::new(MemoryKeychain::default()),
            daemon,
            disk_available: u64::MAX,
            answers: Answers::new(true, false),
            truncate: false,
            fail_rebuild: false,
            break_log: false,
            config_only: false,
            _dir: dir,
        }
    }

    async fn with_nodes(nodes: usize) -> Self {
        Self::new(nodes, &format!("{KEYCHAIN_SOURCE}{REMOVED_KEYS}")).await
    }

    fn options(&self) -> Options {
        Options {
            config_path: self.store.config_path.clone(),
            config_only: self.config_only,
            assume_yes: false,
        }
    }

    async fn upgrade(&self) -> anyhow::Result<Outcome> {
        let locker = RecordingLocker(self.events.clone());
        let disk = FakeDisk {
            events: self.events.clone(),
            available: self.disk_available,
        };
        let copier = Copier {
            events: self.events.clone(),
            truncate: self.truncate,
        };
        let rebuilder = FakeRebuild {
            events: self.events.clone(),
            database: self.store.database.clone(),
            log_dir: self.store.log_dir.clone(),
            fail: self.fail_rebuild,
            break_log: self.break_log,
        };
        let env = Env {
            process: &self.daemon,
            locker: &locker,
            disk: &disk,
            keychain: &self.keychain,
            confirm: &self.answers,
            copier: &copier,
            rebuilder: &rebuilder,
        };
        run(&self.options(), &env, &mut Vec::new()).await
    }

    fn backup(&self) -> std::path::PathBuf {
        self.store.dir.join(BACKUP_DIR)
    }

    fn marker(&self) -> std::path::PathBuf {
        self.store.dir.join(MARKER)
    }
}

fn contains(haystack: &[u8], needle: &str) -> bool {
    haystack
        .windows(needle.len())
        .any(|window| window == needle.as_bytes())
}

#[tokio::test]
async fn a_v011_store_is_backed_up_encrypted_rebuilt_and_checked() {
    // Arrange
    let rig = Rig::with_nodes(3).await;
    let plain_log = rig.store.raw_log();
    assert!(contains(&plain_log, SECRET_PREFIX));

    // Act
    let outcome = rig.upgrade().await.unwrap();

    // Assert
    assert_eq!(
        outcome,
        Outcome::Upgraded {
            backup_deleted: false
        }
    );
    assert!(!contains(&rig.store.raw_log(), SECRET_PREFIX), "sealed");
    assert!(has_registry(&rig.store.log_dir));
    assert_eq!(
        noted(&rig.events)
            .iter()
            .filter(|e| *e == "rebuild")
            .count(),
        1
    );
    let config = Config::load(&rig.store.config_path).expect("the config loads again");
    assert!(config.ignored_tuning_keys.is_empty());
    assert!(
        !rig.marker().exists(),
        "the marker goes once the check passed"
    );
    let backup_log = std::fs::read(rig.backup().join("liam.log").join(first_wal(&rig))).unwrap();
    assert!(
        contains(&backup_log, SECRET_PREFIX),
        "the backup stays plaintext"
    );
    let old_config = std::fs::read_to_string(rig.store.dir.join(CONFIG_BACKUP)).unwrap();
    assert!(old_config.contains(OLD_CONFIG_COMMENT));
    assert!(old_config.contains("provider = \"local\""));
    assert!(event_log::open_key_registry_with(
        &rig.store.log_dir,
        &config.encryption,
        &rig.keychain
    )
    .is_ok());
}

fn has_registry(log_dir: &Path) -> bool {
    log_dir.join(liam_log::crypto::REGISTRY_FILE).is_file()
}

fn first_wal(rig: &Rig) -> std::ffi::OsString {
    let mut names: Vec<_> = std::fs::read_dir(&rig.store.log_dir)
        .unwrap()
        .map(|entry| entry.unwrap().file_name())
        .filter(|name| name.to_string_lossy().ends_with(".wal"))
        .collect();
    names.sort();
    names.remove(0)
}

#[tokio::test]
async fn the_command_stops_the_daemon_and_holds_the_lock_before_its_first_write() {
    // Arrange: a live daemon holds the real store lock
    let rig = Rig::with_nodes(2).await;
    assert!(StoreLock::acquire(&rig.store.database).is_err());

    // Act
    rig.upgrade().await.unwrap();

    // Assert
    let events = noted(&rig.events);
    assert_eq!(events[..4], ["stop", "lock", "space", "copy"], "{events:?}");
    assert!(
        events.contains(&"start".to_owned()),
        "the daemon comes back"
    );
}

#[tokio::test]
async fn the_space_check_comes_before_the_backup_and_needs_twice_the_store_size() {
    // Arrange: one byte short of twice the store
    let mut rig = Rig::with_nodes(2).await;
    let size = store_bytes(&rig.store.database, &rig.store.log_dir).unwrap();
    rig.disk_available = 2 * size - 1;
    let before = rig.store.raw_log();

    // Act
    let result = rig.upgrade().await;

    // Assert
    let message = format!("{:#}", result.expect_err("must abort"));
    assert!(message.contains("free space"), "{message}");
    assert!(!rig.backup().exists());
    assert!(!rig.marker().exists());
    assert_eq!(rig.store.raw_log(), before, "the log was not touched");
    let events = noted(&rig.events);
    assert_eq!(events, ["stop", "lock", "space", "start"], "{events:?}");
    assert!(
        StoreLock::acquire(&rig.store.database).is_ok(),
        "the lock is released"
    );
}

#[tokio::test]
async fn exactly_twice_the_store_size_is_enough() {
    // Arrange
    let mut rig = Rig::with_nodes(2).await;
    let size = store_bytes(&rig.store.database, &rig.store.log_dir).unwrap();
    rig.disk_available = 2 * size;

    // Act
    let outcome = rig.upgrade().await.unwrap();

    // Assert
    assert!(matches!(outcome, Outcome::Upgraded { .. }));
}

#[tokio::test]
async fn a_truncated_backup_aborts_before_anything_is_rewritten() {
    // Arrange
    let mut rig = Rig::with_nodes(2).await;
    rig.truncate = true;
    let before = rig.store.raw_log();

    // Act
    let result = rig.upgrade().await;

    // Assert
    let message = format!("{:#}", result.expect_err("must abort"));
    assert!(message.contains("backup"), "{message}");
    assert!(!rig.backup().exists(), "a bad backup is never put in place");
    assert!(!rig.marker().exists());
    assert_eq!(rig.store.raw_log(), before);
    let events = noted(&rig.events);
    assert_eq!(
        events.last().map(String::as_str),
        Some("start"),
        "{events:?}"
    );
    assert!(!events.contains(&"rebuild".to_owned()));
}

#[tokio::test]
async fn a_failure_midway_restarts_the_daemon_releases_the_lock_and_keeps_the_plaintext() {
    // Arrange
    let mut rig = Rig::with_nodes(2).await;
    rig.fail_rebuild = true;
    let plain_log = rig.store.raw_log();

    // Act
    let result = rig.upgrade().await;

    // Assert
    assert!(result.is_err());
    assert_eq!(noted(&rig.events).last().map(String::as_str), Some("start"));
    assert!(
        StoreLock::acquire(&rig.store.database).is_ok(),
        "the lock is released"
    );
    assert!(rig.marker().exists(), "a rerun resumes");
    let backed_up = std::fs::read(rig.backup().join("liam.log").join(first_wal(&rig))).unwrap();
    assert_eq!(backed_up, plain_log, "the plaintext copy is untouched");
}

#[tokio::test]
async fn a_rerun_after_a_failure_resumes_and_never_rewrites_the_backup() {
    // Arrange: the first run fails at the rebuild
    let mut rig = Rig::with_nodes(2).await;
    rig.fail_rebuild = true;
    rig.upgrade().await.unwrap_err();
    let backup_log = rig.backup().join("liam.log").join(first_wal(&rig));
    let backup_before = std::fs::read(&backup_log).unwrap();
    let copies_before = noted(&rig.events).iter().filter(|e| *e == "copy").count();
    rig.fail_rebuild = false;
    rig.daemon = FakeDaemon::stopped(&rig.events);

    // Act
    let outcome = rig.upgrade().await.unwrap();

    // Assert
    assert!(matches!(outcome, Outcome::Upgraded { .. }));
    assert_eq!(
        std::fs::read(&backup_log).unwrap(),
        backup_before,
        "backup bytes unchanged"
    );
    let copies_after = noted(&rig.events).iter().filter(|e| *e == "copy").count();
    assert_eq!(copies_after, copies_before, "no second backup");
    assert!(!contains(&rig.store.raw_log(), SECRET_PREFIX));
    assert!(!rig.marker().exists());
}

#[tokio::test]
async fn an_existing_backup_is_never_overwritten() {
    // Arrange: a backup from an earlier attempt, and a marker
    let rig = Rig::with_nodes(1).await;
    std::fs::create_dir(rig.backup()).unwrap();
    std::fs::write(rig.backup().join("keep.txt"), b"earlier backup").unwrap();
    std::fs::write(rig.marker(), b"started").unwrap();

    // Act
    rig.upgrade().await.unwrap();

    // Assert
    assert_eq!(
        std::fs::read(rig.backup().join("keep.txt")).unwrap(),
        b"earlier backup"
    );
    assert!(!rig.backup().join("liam.db").exists());
    assert!(
        !noted(&rig.events).contains(&"space".to_owned()),
        "no second store backup"
    );
}

#[tokio::test]
async fn a_second_run_on_an_upgraded_store_changes_nothing() {
    // Arrange
    let mut rig = Rig::with_nodes(2).await;
    rig.upgrade().await.unwrap();
    let sealed_log = rig.store.raw_log();
    let config = std::fs::read(&rig.store.config_path).unwrap();
    rig.events.lock().unwrap().clear();
    rig.daemon = FakeDaemon::stopped(&rig.events);

    // Act
    let outcome = rig.upgrade().await.unwrap();

    // Assert
    assert_eq!(outcome, Outcome::NothingToDo);
    assert!(
        noted(&rig.events).is_empty(),
        "the daemon is not stopped for a no-op"
    );
    assert_eq!(rig.store.raw_log(), sealed_log);
    assert_eq!(std::fs::read(&rig.store.config_path).unwrap(), config);
}

#[tokio::test]
async fn an_empty_store_has_nothing_to_upgrade() {
    // Arrange: a clean v0.2 config and no store at all
    let rig = Rig::new(0, KEYCHAIN_SOURCE).await;

    // Act
    let outcome = rig.upgrade().await.unwrap();

    // Assert
    assert_eq!(outcome, Outcome::NothingToDo);
    assert!(noted(&rig.events).is_empty());
    assert!(!rig.store.database.exists());
}

#[tokio::test]
async fn a_config_that_cannot_be_read_stops_the_upgrade_and_names_the_file() {
    // Arrange: the config path is a directory, which reads as an I/O error
    let rig = Rig::new(0, KEYCHAIN_SOURCE).await;
    std::fs::remove_file(&rig.store.config_path).unwrap();
    std::fs::create_dir(&rig.store.config_path).unwrap();

    // Act
    let error = rig.upgrade().await.unwrap_err();

    // Assert
    let message = format!("{error:#}");
    assert!(message.contains("reading"), "{message}");
    assert!(
        message.contains(&rig.store.config_path.display().to_string()),
        "{message}"
    );
    assert!(noted(&rig.events).is_empty());
}

#[tokio::test]
async fn a_config_that_is_not_toml_stops_the_upgrade_before_any_change() {
    // Arrange
    let rig = Rig::new(0, KEYCHAIN_SOURCE).await;
    std::fs::write(&rig.store.config_path, "this = is = not toml").unwrap();

    // Act
    let error = rig.upgrade().await.unwrap_err();

    // Assert
    assert!(
        format!("{error:#}").contains("is not valid TOML"),
        "{error:#}"
    );
    assert!(noted(&rig.events).is_empty());
}

#[tokio::test]
async fn an_empty_store_with_an_old_config_only_has_its_config_migrated() {
    // Arrange
    let rig = Rig::with_nodes(0).await;

    // Act
    let outcome = rig.upgrade().await.unwrap();

    // Assert
    let Outcome::ConfigMigrated(keys) = outcome else {
        panic!("expected a config migration");
    };
    assert_eq!(
        keys,
        [
            "extraction.provider",
            "summary.provider",
            "extraction.port",
            "metrics.model_calls_per_hour"
        ]
    );
    assert_eq!(noted(&rig.events), ["copy"], "no daemon stop and no lock");
    assert!(rig.store.dir.join(CONFIG_BACKUP).exists());
    Config::load(&rig.store.config_path).expect("the config loads");
}

#[tokio::test]
async fn a_locked_keychain_stops_the_upgrade_before_any_write() {
    // Arrange
    let mut rig = Rig::with_nodes(2).await;
    let locked = Arc::new(LockedKeychain::default());
    rig.keychain = locked.clone();
    let before = rig.store.raw_log();
    let config = std::fs::read(&rig.store.config_path).unwrap();

    // Act
    let result = rig.upgrade().await;

    // Assert
    let message = format!("{:#}", result.expect_err("must stop"));
    assert!(message.contains("keychain is locked"), "{message}");
    assert!(!rig.backup().exists());
    assert!(!rig.marker().exists());
    assert_eq!(rig.store.raw_log(), before);
    assert_eq!(std::fs::read(&rig.store.config_path).unwrap(), config);
    assert_eq!(noted(&rig.events).last().map(String::as_str), Some("start"));
}

#[tokio::test]
async fn declining_the_upgrade_changes_nothing_and_never_stops_the_daemon() {
    // Arrange
    let mut rig = Rig::with_nodes(1).await;
    rig.answers = Answers::new(false, false);

    // Act
    let result = rig.upgrade().await;

    // Assert
    assert!(result.is_err());
    assert!(noted(&rig.events).is_empty());
    assert!(contains(&rig.store.raw_log(), SECRET_PREFIX));
}

#[tokio::test]
async fn the_backup_is_deleted_only_when_the_owner_confirms_after_the_check() {
    // Arrange
    let mut rig = Rig::with_nodes(1).await;
    rig.answers = Answers::new(true, true);

    // Act
    let outcome = rig.upgrade().await.unwrap();

    // Assert
    assert_eq!(
        outcome,
        Outcome::Upgraded {
            backup_deleted: true
        }
    );
    assert!(!rig.backup().exists());
    assert_eq!(
        *rig.answers.asked.lock().unwrap(),
        [Question::Upgrade, Question::DeleteBackup]
    );
}

#[tokio::test]
async fn the_backup_is_kept_when_the_owner_declines_to_delete_it() {
    // Arrange
    let rig = Rig::with_nodes(1).await;

    // Act
    let outcome = rig.upgrade().await.unwrap();

    // Assert
    assert_eq!(
        outcome,
        Outcome::Upgraded {
            backup_deleted: false
        }
    );
    assert!(rig.backup().exists());
}

#[tokio::test]
async fn a_failed_upgrade_never_offers_to_delete_the_backup() {
    // Arrange
    let mut rig = Rig::with_nodes(1).await;
    rig.answers = Answers::new(true, true);
    rig.fail_rebuild = true;

    // Act
    rig.upgrade().await.unwrap_err();

    // Assert
    assert_eq!(*rig.answers.asked.lock().unwrap(), [Question::Upgrade]);
    assert!(rig.backup().exists());
}

#[tokio::test]
async fn a_failed_doctor_check_blocks_the_backup_deletion_and_keeps_the_marker() {
    // Arrange: the rebuild leaves the log without its key registry
    let mut rig = Rig::with_nodes(1).await;
    rig.answers = Answers::new(true, true);
    rig.break_log = true;

    // Act
    let result = rig.upgrade().await;

    // Assert
    let message = format!("{:#}", result.expect_err("the check must fail"));
    assert!(message.contains("FAIL"), "{message}");
    assert_eq!(*rig.answers.asked.lock().unwrap(), [Question::Upgrade]);
    assert!(rig.backup().exists());
    assert!(rig.marker().exists());
}

#[tokio::test]
async fn a_plaintext_store_is_refused_by_the_log_open_and_names_the_command() {
    // Arrange
    let rig = Rig::with_nodes(1).await;

    // Act
    let result = event_log::open_key_registry_with(
        &rig.store.log_dir,
        &EncryptionConfig::default(),
        &rig.keychain,
    );

    // Assert
    let Err(error) = result else {
        panic!("a plaintext log must be refused");
    };
    let message = format!("{error:#}");
    assert!(message.contains("liam upgrade"), "{message}");
}

/// The registry a daemon start leaves once `[encryption] master_key` is named.
fn named_keychain() -> EncryptionConfig {
    EncryptionConfig {
        master_key: Some(MasterKeySource::Keychain),
        key_file: None,
    }
}

fn make_registry(rig: &Rig) {
    event_log::open_key_registry_for_sealing(&rig.store.log_dir, &named_keychain(), &rig.keychain)
        .unwrap();
}

#[tokio::test]
async fn a_plaintext_log_that_already_has_a_registry_is_backed_up_and_sealed() {
    // Arrange
    let rig = Rig::with_nodes(2).await;
    make_registry(&rig);
    assert!(contains(&rig.store.raw_log(), SECRET_PREFIX));

    // Act
    let outcome = rig.upgrade().await.unwrap();

    // Assert
    assert!(matches!(outcome, Outcome::Upgraded { .. }), "{outcome:?}");
    assert!(!contains(&rig.store.raw_log(), SECRET_PREFIX), "sealed");
    assert!(rig
        .store
        .log_dir
        .join(event_log::SEALED_STAMP_FILE)
        .is_file());
    let backup_log = std::fs::read(rig.backup().join("liam.log").join(first_wal(&rig))).unwrap();
    assert!(contains(&backup_log, SECRET_PREFIX));
}

#[tokio::test]
async fn a_plaintext_log_is_refused_by_the_log_open_even_with_a_registry_and_a_named_key() {
    // Arrange
    let rig = Rig::with_nodes(1).await;
    make_registry(&rig);

    // Act
    let result =
        event_log::open_key_registry_with(&rig.store.log_dir, &named_keychain(), &rig.keychain);

    // Assert
    let Err(error) = result else {
        panic!("a plaintext log must be refused");
    };
    assert!(format!("{error:#}").contains("liam upgrade"));
}

#[tokio::test]
async fn an_upgrade_killed_before_it_restarted_the_daemon_restarts_it_on_the_rerun() {
    // Arrange: the first run fails and cannot start the daemon again
    let mut rig = Rig::with_nodes(1).await;
    rig.fail_rebuild = true;
    rig.daemon.fail_start = true;
    rig.upgrade().await.unwrap_err();
    rig.fail_rebuild = false;
    rig.events.lock().unwrap().clear();
    rig.daemon = FakeDaemon::stopped(&rig.events);

    // Act
    rig.upgrade().await.unwrap();

    // Assert
    assert_eq!(noted(&rig.events).last().map(String::as_str), Some("start"));
}

#[tokio::test]
async fn a_truncated_copy_of_the_config_is_never_kept_as_its_backup() {
    // Arrange
    let mut rig = Rig::with_nodes(0).await;
    rig.truncate = true;
    rig.config_only = true;
    let config = std::fs::read(&rig.store.config_path).unwrap();

    // Act
    let result = rig.upgrade().await;

    // Assert
    assert!(result.is_err());
    assert!(!rig.store.dir.join(CONFIG_BACKUP).exists());
    assert_eq!(std::fs::read(&rig.store.config_path).unwrap(), config);
}

#[tokio::test]
async fn a_later_run_that_finds_only_the_backup_asks_to_delete_it() {
    // Arrange: an upgraded store whose backup was kept
    let mut rig = Rig::with_nodes(1).await;
    rig.upgrade().await.unwrap();
    rig.answers = Answers::new(true, true);
    rig.daemon = FakeDaemon::stopped(&rig.events);

    // Act
    let outcome = rig.upgrade().await.unwrap();

    // Assert
    assert_eq!(outcome, Outcome::BackupDeleted);
    assert!(!rig.backup().exists());
    assert_eq!(*rig.answers.asked.lock().unwrap(), [Question::DeleteBackup]);
}
