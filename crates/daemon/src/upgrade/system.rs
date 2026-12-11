// SPDX-License-Identifier: Apache-2.0
//! The real lock and disk probe `liam upgrade` uses.

use std::io::{BufRead, IsTerminal, Write};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use anyhow::Context;
use liam_store::DefaultGraph;
use sysinfo::Disks;

use super::config_pin::pin_local_provider;
use super::release::ReleaseSource;
use super::{
    recover_interrupted_upgrade, upgrade, Confirm, DiskSpace, InterruptedUpgrade, Migrator,
    Outcome, Store, StoreLocker, UpgradeEnv, UpgradeOptions,
};
use crate::config::{Config, DEFAULT_CONFIG, LIAM_DIR};
use crate::receipt::{self, InstallMethod};
use crate::service::launchd::{Launchd, SystemRunner};
use crate::setup::{self, ProbeReadiness, LOCK_WAIT as SETUP_LOCK_WAIT};
use crate::store_open::{open_database, open_store_on_log};
use crate::storelock::StoreLock;
use crate::{event_log, models};

/// How long a stopping daemon gets to release the lock, which is its drain
/// deadline plus a margin.
const LOCK_WAIT: Duration = Duration::from_secs(25);
const LOCK_POLL: Duration = Duration::from_millis(250);

/// The folder inside a snapshot that holds the copy of the event log.
const LOG_COPY_DIR: &str = "event-log";

/// The store lock, retried while a daemon that was just stopped finishes
/// exiting.
pub struct SystemLocker;

impl StoreLocker for SystemLocker {
    fn lock(&self, database: &Path) -> anyhow::Result<Box<dyn Send>> {
        let started = Instant::now();
        loop {
            match StoreLock::acquire(database) {
                Ok(lock) => return Ok(Box::new(lock)),
                Err(error) if started.elapsed() >= LOCK_WAIT => {
                    return Err(error)
                        .context("liam upgrade needs the store to itself: stop liamd, then rerun")
                }
                Err(_) => std::thread::sleep(LOCK_POLL),
            }
        }
    }
}

/// Free space from the mounted volume that holds the path.
pub struct SystemDisk;

impl DiskSpace for SystemDisk {
    fn available(&self, path: &Path) -> anyhow::Result<u64> {
        let path = std::fs::canonicalize(path.parent().unwrap_or(path))?;
        Disks::new_with_refreshed_list()
            .list()
            .iter()
            .filter(|disk| path.starts_with(disk.mount_point()))
            .max_by_key(|disk| disk.mount_point().as_os_str().len())
            .map(sysinfo::Disk::available_space)
            .with_context(|| format!("could not find the volume that holds {}", path.display()))
    }
}

/// Asks on the terminal and takes `y` or `yes` as a yes.
struct StdinConfirm;

impl Confirm for StdinConfirm {
    fn confirm(&self, question: &str) -> bool {
        print!("{question} [y/N] ");
        let _ = std::io::stdout().flush();
        let mut answer = String::new();
        if std::io::stdin().lock().read_line(&mut answer).is_err() {
            return false;
        }
        matches!(answer.trim().to_lowercase().as_str(), "y" | "yes")
    }
}

/// The store the config names, opened on its event log the way `liamd` does.
pub struct LiveStore {
    config_path: PathBuf,
}

/// A store open on its log, with what a restore needs to reopen it.
struct OpenStore {
    store: DefaultGraph,
    config: Config,
    database: PathBuf,
    log_dir: PathBuf,
    log: liam_store::SharedLog,
    embedder: Arc<dyn liam_model::Embedder>,
}

impl LiveStore {
    pub fn new(config_path: PathBuf) -> Self {
        Self { config_path }
    }

    fn config(&self) -> anyhow::Result<Config> {
        Config::load(&self.config_path)
    }

    async fn open(&self) -> anyhow::Result<OpenStore> {
        let config = self.config()?;
        let database = models::resolve_config_path("database_path", &config.database_path)?;
        let log_dir = models::resolve_log_dir(&config, &database)?;
        let embedder = models::build_embedder(&config)?;
        let log = open_log(&config, &log_dir)?;
        let store = open_database(&config, &database).await?;
        let store = open_store_on_log(
            store,
            &database,
            &log_dir,
            log.clone(),
            models::store_embedder(&config, embedder.clone()),
        )
        .await?;
        Ok(OpenStore {
            store,
            config,
            database,
            log_dir,
            log,
            embedder,
        })
    }
}

fn open_log(config: &Config, log_dir: &Path) -> anyhow::Result<liam_store::SharedLog> {
    let writer = event_log::open_writer(log_dir, config.log.wal())?;
    let keys = event_log::open_key_registry(log_dir, &config.encryption)?;
    event_log::shared_log(writer, log_dir, config.log.bloom()?, None, keys)
}

/// The snapshot's metadata file, which `Graph::snapshot` writes last.
fn snapshot_meta(dir: &Path) -> anyhow::Result<Option<PathBuf>> {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return Ok(None);
    };
    for entry in entries {
        let path = entry?.path();
        if path
            .extension()
            .is_some_and(|extension| extension == "json")
        {
            return Ok(Some(path));
        }
    }
    Ok(None)
}

/// Copies every file under `from` into `to`. Files are cloned where the volume
/// allows it, so a large log costs little.
fn copy_dir(from: &Path, to: &Path) -> anyhow::Result<()> {
    let context = || format!("could not copy {} to {}", from.display(), to.display());
    std::fs::create_dir_all(to).with_context(context)?;
    std::fs::set_permissions(
        to,
        std::fs::metadata(from).with_context(context)?.permissions(),
    )
    .with_context(context)?;
    for entry in std::fs::read_dir(from).with_context(context)? {
        let entry = entry.with_context(context)?;
        let target = to.join(entry.file_name());
        if entry.file_type().with_context(context)?.is_dir() {
            copy_dir(&entry.path(), &target)?;
        } else {
            std::fs::copy(entry.path(), &target).with_context(context)?;
        }
    }
    Ok(())
}

/// Puts the log copy in `snapshot` in place of the live log folder. This runs
/// before the store reopens, so nothing replays a record written after the
/// snapshot.
fn restore_log(snapshot: &Path, log_dir: &Path) -> anyhow::Result<()> {
    let copy = snapshot.join(LOG_COPY_DIR);
    if !copy.is_dir() {
        return Ok(());
    }
    match std::fs::remove_dir_all(log_dir) {
        Err(error) if error.kind() != std::io::ErrorKind::NotFound => {
            return Err(error)
                .with_context(|| format!("could not remove the log {}", log_dir.display()))
        }
        _ => {}
    }
    copy_dir(&copy, log_dir)
}

fn runtime() -> anyhow::Result<tokio::runtime::Runtime> {
    tokio::runtime::Runtime::new().context("could not start the async runtime")
}

impl Store for LiveStore {
    fn database_path(&self) -> anyhow::Result<PathBuf> {
        models::resolve_config_path("database_path", &self.config()?.database_path)
    }

    fn snapshot(&self, dir: &Path) -> anyhow::Result<()> {
        // A store that was never started has nothing to keep.
        if !self.database_path()?.exists() {
            return std::fs::create_dir_all(dir).context("could not create the snapshot folder");
        }
        let log_dir = runtime()?.block_on(async {
            let open = self.open().await?;
            open.store
                .snapshot(dir)
                .await
                .context("could not snapshot the store before the upgrade")?;
            Ok::<_, anyhow::Error>(open.log_dir.clone())
        })?;
        // The log is copied with the store closed, so the copy is whole. A
        // rollback needs both: a log with newer records than the snapshot
        // would replay them into the restored store.
        copy_dir(&log_dir, &dir.join(LOG_COPY_DIR))
    }

    fn restore(&self, dir: &Path) -> anyhow::Result<()> {
        let Some(meta) = snapshot_meta(dir)? else {
            return Ok(());
        };
        runtime()?.block_on(async {
            let OpenStore {
                store,
                config,
                database,
                log_dir,
                log,
                embedder,
            } = self.open().await?;
            store
                .restore_snapshot(&database, &meta)
                .await
                .context("could not restore the store snapshot")?;
            // The log goes back after the database, whose check needs the
            // longer log, and before the reopen, which replays what it finds.
            drop(log);
            restore_log(dir, &log_dir)?;
            let log = open_log(&config, &log_dir)?;
            let store = open_database(&config, &database).await?;
            open_store_on_log(
                store,
                &database,
                &log_dir,
                log,
                models::store_embedder(&config, embedder),
            )
            .await
            .context("the restored store could not catch up with its log")?;
            Ok(())
        })
    }
}

/// Opens the store, which applies the schema changes of the running version,
/// then closes it. `liam upgrade --migrate-only` runs this from the new binary.
pub fn migrate_store(config_path: &Path) -> anyhow::Result<()> {
    let config = Config::load(config_path)?;
    let database = models::resolve_config_path("database_path", &config.database_path)?;
    // Before the open, because once the default provider is none a config that
    // never named one would otherwise stop meaning local.
    pin_local_provider(config_path, &database)?;
    let store = LiveStore::new(config_path.to_path_buf());
    runtime()?.block_on(async { store.open().await.map(|_| ()) })
}

/// Runs the installed `liam` as `liam upgrade --migrate-only`, because the
/// running process still holds the old release's migrations.
pub struct ProcessMigrator {
    liam: PathBuf,
    config_path: PathBuf,
}

impl ProcessMigrator {
    pub fn new(liam: PathBuf, config_path: PathBuf) -> Self {
        Self { liam, config_path }
    }
}

impl Migrator for ProcessMigrator {
    fn migrate(&self) -> anyhow::Result<()> {
        let status = std::process::Command::new(&self.liam)
            .arg("--config")
            .arg(&self.config_path)
            .args(["upgrade", "--migrate-only"])
            .status()
            .with_context(|| format!("could not run {}", self.liam.display()))?;
        anyhow::ensure!(status.success(), "the store migration failed: {status}");
        Ok(())
    }
}

/// Builds the real environment for `home` and runs `then` with it.
fn with_system_env<T>(
    home: &Path,
    config_path: &Path,
    then: impl FnOnce(&UpgradeEnv<'_>) -> anyhow::Result<T>,
) -> anyhow::Result<T> {
    let exe = std::env::current_exe()
        .and_then(std::fs::canonicalize)
        .context("could not find the path of this liam binary")?;
    let service: Launchd<SystemRunner> = setup::system_launchd(home)?;
    // A script install keeps its binaries in the receipt's bin dir.
    let liam = receipt::read(home)?
        .receipt
        .filter(|receipt| receipt.method == InstallMethod::Script)
        .map_or_else(|| exe.clone(), |receipt| receipt.bin_dir.join("liam"));
    let store = LiveStore::new(config_path.to_path_buf());
    let migrator = ProcessMigrator::new(liam, config_path.to_path_buf());
    let out = Mutex::new(std::io::stdout());
    let env = UpgradeEnv {
        home,
        exe: &exe,
        version: env!("CARGO_PKG_VERSION"),
        releases: &ReleaseSource::github(),
        confirm: &StdinConfirm,
        stdin_is_terminal: std::io::stdin().is_terminal(),
        service: &service,
        store: &store,
        migrator: &migrator,
        readiness: &ProbeReadiness,
        locker: &SystemLocker,
        disk: &SystemDisk,
        out: &out,
        lock_wait: SETUP_LOCK_WAIT,
    };
    then(&env)
}

/// Runs `liam upgrade` against the real machine.
pub fn run_upgrade(
    home: &Path,
    config_path: &Path,
    options: UpgradeOptions,
) -> anyhow::Result<Outcome> {
    with_system_env(home, config_path, |env| upgrade(env, options))
}

/// Recovers an interrupted upgrade with the real daemon, store and releases.
pub struct SystemRecovery;

impl InterruptedUpgrade for SystemRecovery {
    fn recover(&self, home: &Path) -> anyhow::Result<()> {
        let config_path = home.join(LIAM_DIR).join(DEFAULT_CONFIG);
        with_system_env(home, &config_path, |env| {
            recover_interrupted_upgrade(env).map(|_| ())
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_locker_retries_until_a_held_lock_is_released() {
        // Arrange
        let dir = tempfile::tempdir().unwrap();
        let database = dir.path().join("liam.db");
        let held = StoreLock::acquire(&database).unwrap();
        let release = std::thread::spawn(move || {
            std::thread::sleep(LOCK_POLL * 2);
            drop(held);
        });

        // Act
        let lock = SystemLocker.lock(&database);

        // Assert
        release.join().unwrap();
        assert!(lock.is_ok());
    }

    #[test]
    fn the_disk_probe_reports_space_for_an_existing_path_and_fails_for_a_missing_one() {
        // Arrange
        let dir = tempfile::tempdir().unwrap();

        // Act
        let present = SystemDisk.available(&dir.path().join("liam.db"));
        let missing = SystemDisk.available(&dir.path().join("absent/liam.db"));

        // Assert
        assert!(present.is_ok());
        assert!(missing.is_err());
    }

    #[test]
    fn a_snapshot_folder_that_is_missing_has_no_metadata_file() {
        // Arrange
        let dir = tempfile::tempdir().unwrap();

        // Act
        let meta = snapshot_meta(&dir.path().join("absent")).unwrap();

        // Assert
        assert_eq!(meta, None);
    }

    #[test]
    fn a_snapshot_folder_without_a_json_file_has_no_metadata_file() {
        // Arrange
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("data.bin"), b"x").unwrap();

        // Act
        let meta = snapshot_meta(dir.path()).unwrap();

        // Assert
        assert_eq!(meta, None);
    }

    #[test]
    fn the_json_file_in_a_snapshot_folder_is_its_metadata() {
        // Arrange
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("data.bin"), b"x").unwrap();
        std::fs::write(dir.path().join("meta.json"), b"{}").unwrap();

        // Act
        let meta = snapshot_meta(dir.path()).unwrap();

        // Assert
        assert_eq!(meta, Some(dir.path().join("meta.json")));
    }

    #[test]
    fn copying_a_folder_keeps_nested_files() {
        // Arrange
        let dir = tempfile::tempdir().unwrap();
        let from = dir.path().join("from");
        std::fs::create_dir_all(from.join("nested")).unwrap();
        std::fs::write(from.join("top"), b"top").unwrap();
        std::fs::write(from.join("nested/deep"), b"deep").unwrap();
        let to = dir.path().join("to");

        // Act
        copy_dir(&from, &to).unwrap();

        // Assert
        assert_eq!(std::fs::read(to.join("top")).unwrap(), b"top");
        assert_eq!(std::fs::read(to.join("nested/deep")).unwrap(), b"deep");
    }

    #[test]
    fn copying_a_folder_that_is_missing_names_both_paths() {
        // Arrange
        let dir = tempfile::tempdir().unwrap();

        // Act
        let error = copy_dir(&dir.path().join("absent"), &dir.path().join("to")).unwrap_err();

        // Assert
        assert!(format!("{error:#}").contains("could not copy"), "{error:#}");
    }

    #[test]
    fn a_snapshot_without_a_log_copy_leaves_the_live_log_alone() {
        // Arrange
        let dir = tempfile::tempdir().unwrap();
        let snapshot = dir.path().join("snapshot");
        std::fs::create_dir(&snapshot).unwrap();
        let log_dir = dir.path().join("log");
        std::fs::create_dir(&log_dir).unwrap();
        std::fs::write(log_dir.join("segment"), b"live").unwrap();

        // Act
        restore_log(&snapshot, &log_dir).unwrap();

        // Assert
        assert_eq!(std::fs::read(log_dir.join("segment")).unwrap(), b"live");
    }

    #[test]
    fn a_log_copy_replaces_the_live_log() {
        // Arrange
        let dir = tempfile::tempdir().unwrap();
        let snapshot = dir.path().join("snapshot");
        std::fs::create_dir_all(snapshot.join(LOG_COPY_DIR)).unwrap();
        std::fs::write(snapshot.join(LOG_COPY_DIR).join("segment"), b"copy").unwrap();
        let log_dir = dir.path().join("log");
        std::fs::create_dir(&log_dir).unwrap();
        std::fs::write(log_dir.join("segment"), b"live").unwrap();
        std::fs::write(log_dir.join("newer"), b"after the snapshot").unwrap();

        // Act
        restore_log(&snapshot, &log_dir).unwrap();

        // Assert
        assert_eq!(std::fs::read(log_dir.join("segment")).unwrap(), b"copy");
        assert!(!log_dir.join("newer").exists());
    }

    #[test]
    fn a_live_log_path_that_cannot_be_removed_is_reported() {
        // Arrange
        let dir = tempfile::tempdir().unwrap();
        let snapshot = dir.path().join("snapshot");
        std::fs::create_dir_all(snapshot.join(LOG_COPY_DIR)).unwrap();
        let log_dir = dir.path().join("log");
        std::fs::write(&log_dir, b"a file where the folder belongs").unwrap();

        // Act
        let error = restore_log(&snapshot, &log_dir).unwrap_err();

        // Assert
        assert!(
            format!("{error:#}").contains("could not remove the log"),
            "{error:#}"
        );
    }
}
