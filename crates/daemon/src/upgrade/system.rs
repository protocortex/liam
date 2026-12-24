// SPDX-License-Identifier: Apache-2.0
//! The real lock and disk probe `liam upgrade` uses.

use std::ffi::OsString;
use std::fs::File;
use std::io::{BufRead, ErrorKind, IsTerminal, Write};
use std::os::unix::ffi::{OsStrExt, OsStringExt};
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::{Duration, Instant};

use anyhow::Context;
use liam_log::private_fs::create_private_dir_all;
use liam_log::wal::{sync_dir_for, write_atomically, FileOps, OsFileOps};
use liam_store::{
    count_quarantined_since, restore_snapshot_with_its_log, verify_snapshot, DefaultGraph, Millis,
};
use sysinfo::Disks;

use super::config_pin::pin_local_provider;
use super::release::ReleaseSource;
use super::{
    recover_interrupted_upgrade, remove_dir_if_present, upgrade, Confirm, DiskSpace,
    InterruptedUpgrade, Migrator, Outcome, Store, StoreLocker, UpgradeEnv, UpgradeOptions,
};
use crate::config::{Config, DEFAULT_CONFIG, LIAM_DIR};
use crate::delete_job::{job_file_path_for, JobStore, JobsThen, UndoneJobs};
use crate::embedder_fingerprint::fingerprint_path_for;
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
/// Ends the name of the folder a log copy is staged in before it replaces the log.
const LOG_STAGING_SUFFIX: &str = ".restore";
/// Ends the name the live log is moved to while the copy takes its place.
const LOG_ASIDE_SUFFIX: &str = ".pre-restore";
/// The file inside a snapshot that names the database it was taken of.
const DATABASE_RECORD: &str = "database-path";
/// The copy, inside a snapshot, of the record of the embedder the vectors came
/// from. Not a `.json` file, which would read as the snapshot's metadata.
const EMBEDDER_RECORD: &str = "embedder-record";
/// The copy, inside a snapshot, of the delete jobs. Not a `.json` file either.
const DELETE_JOBS_RECORD: &str = "delete-jobs";
/// Ends the name of the file with the commits that the database does not hold yet.
const WAL_SUFFIX: &str = "-wal";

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
            .with_context(|| "could not read the list of volumes")?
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

/// A store open on its log, with what a snapshot needs of it.
struct OpenStore {
    store: DefaultGraph,
    log_dir: PathBuf,
}

impl LiveStore {
    pub fn new(config_path: PathBuf) -> Self {
        Self { config_path }
    }

    fn config(&self) -> anyhow::Result<Config> {
        Config::load(&self.config_path)
    }

    fn jobs(&self) -> anyhow::Result<JobStore> {
        Ok(JobStore::new(job_file_path_for(&self.database_path()?)))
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
            log,
            models::store_embedder(&config, embedder),
        )
        .await?;
        Ok(OpenStore { store, log_dir })
    }
}

fn open_log(config: &Config, log_dir: &Path) -> anyhow::Result<liam_store::SharedLog> {
    let writer = event_log::open_writer(log_dir, config.log.wal())?;
    let keys = event_log::open_key_registry(log_dir, &config.encryption)?;
    event_log::shared_log(writer, log_dir, config.log.bloom()?, None, keys)
}

/// What the snapshot in `dir` says of the delete jobs at the time.
fn jobs_then(dir: &Path) -> anyhow::Result<JobsThen> {
    let record = dir.join(DELETE_JOBS_RECORD);
    if record.exists() {
        return Ok(JobsThen::Copied(JobStore::new(record).load()?));
    }
    // Releases up to 0.2.0 kept no copy.
    let meta = snapshot_meta(dir)?
        .with_context(|| format!("there is no store snapshot in {}", dir.display()))?;
    let taken_at = liam_store::snapshot_meta(&meta)?.created_at.0;
    Ok(JobsThen::NotCopied { taken_at })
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

/// Copies every file under `from` into `to`, synced to disk before it returns.
/// Files are cloned where the volume allows it, so a large log costs little.
fn copy_dir(ops: &mut dyn FileOps, from: &Path, to: &Path) -> anyhow::Result<()> {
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
            copy_dir(ops, &entry.path(), &target)?;
        } else {
            std::fs::copy(entry.path(), &target).with_context(context)?;
            File::open(&target)
                .and_then(|file| ops.sync_file(&file))
                .with_context(context)?;
        }
    }
    ops.sync_dir(to).with_context(context)
}

/// Copies `from` to `to` and syncs it. A missing file is skipped.
fn copy_file_if_present(from: &Path, to: &Path) -> anyhow::Result<()> {
    match std::fs::copy(from, to) {
        Ok(_) => File::open(to)
            .and_then(|file| file.sync_all())
            .with_context(|| format!("could not sync {}", to.display())),
        Err(error) if error.kind() == ErrorKind::NotFound => Ok(()),
        Err(error) => Err(error)
            .with_context(|| format!("could not copy {} to {}", from.display(), to.display())),
    }
}

/// Puts the embedder record in `snapshot` back beside `database`. A newer release
/// may have written one that the old daemon refuses.
fn restore_embedder_record(snapshot: &Path, database: &Path) -> anyhow::Result<()> {
    let bytes = match std::fs::read(snapshot.join(EMBEDDER_RECORD)) {
        Ok(bytes) => bytes,
        Err(error) if error.kind() == ErrorKind::NotFound => return Ok(()),
        Err(error) => return Err(error).context("could not read the saved embedder record"),
    };
    let record = fingerprint_path_for(database);
    write_atomically(&record, &bytes, &mut OsFileOps)
        .with_context(|| format!("could not write {}", record.display()))
}

/// Copies the log into the snapshot in `dir`.
fn copy_log(ops: &mut dyn FileOps, log_dir: &Path, dir: &Path) -> anyhow::Result<()> {
    copy_dir(ops, log_dir, &dir.join(LOG_COPY_DIR))?;
    ops.sync_dir(dir)
        .with_context(|| format!("could not sync {}", dir.display()))
}

/// Puts the log copy in `snapshot` in place of the live log folder. This runs
/// before the store reopens, so nothing replays a record written after the
/// snapshot. The live log is only removed once the copy is in place on disk.
fn restore_log(ops: &mut dyn FileOps, snapshot: &Path, log_dir: &Path) -> anyhow::Result<()> {
    let copy = snapshot.join(LOG_COPY_DIR);
    if !copy.is_dir() {
        return Ok(());
    }
    let staged = beside(log_dir, LOG_STAGING_SUFFIX);
    let aside = beside(log_dir, LOG_ASIDE_SUFFIX);
    let parent = sync_dir_for(log_dir);
    remove_dir_if_present(&staged)?;
    copy_dir(ops, &copy, &staged)?;
    ops.sync_dir(parent)
        .with_context(|| format!("could not sync {}", parent.display()))?;
    remove_dir_if_present(&aside)?;
    if log_dir.exists() {
        ops.rename(log_dir, &aside)
            .with_context(|| format!("could not move the log {} aside", log_dir.display()))?;
    }
    if let Err(error) = ops.rename(&staged, log_dir) {
        let put_back = ops.rename(&aside, log_dir);
        tracing::warn!(
            ?put_back,
            "the log copy did not land, putting the live log back"
        );
        return Err(error)
            .with_context(|| format!("could not move the log copy to {}", log_dir.display()));
    }
    ops.sync_dir(parent)
        .with_context(|| format!("could not sync {}", parent.display()))?;
    remove_dir_if_present(&aside)
        .with_context(|| format!("could not remove the log {}", aside.display()))
}

/// `path` with `suffix` added to its name.
fn beside(path: &Path, suffix: &str) -> PathBuf {
    let mut name = path.as_os_str().to_owned();
    name.push(suffix);
    PathBuf::from(name)
}

/// Refuses a snapshot of another database, which a config other than the one the
/// upgrade ran with would replace.
fn check_same_database(snapshot: &Path, database: &Path) -> anyhow::Result<()> {
    let record = snapshot.join(DATABASE_RECORD);
    let taken_of = match std::fs::read(&record) {
        Ok(bytes) => PathBuf::from(OsString::from_vec(bytes)),
        // Releases up to 0.2.0 recorded no path.
        Err(error) if error.kind() == ErrorKind::NotFound => return Ok(()),
        Err(error) => {
            return Err(error).with_context(|| format!("could not read {}", record.display()))
        }
    };
    anyhow::ensure!(
        taken_of == database,
        "the snapshot in {} was taken of {}, not of {}, so it was not put back; rerun `liam \
         --config <file> upgrade` with the config whose database_path is {}",
        snapshot.display(),
        taken_of.display(),
        database.display(),
        taken_of.display()
    );
    Ok(())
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
        let database = self.database_path()?;
        if !database.exists() {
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
        let ops = &mut OsFileOps;
        let record = dir.join(DATABASE_RECORD);
        write_atomically(&record, database.as_os_str().as_bytes(), ops)
            .with_context(|| format!("could not write {}", record.display()))?;
        copy_file_if_present(&fingerprint_path_for(&database), &dir.join(EMBEDDER_RECORD))?;
        let jobs = JobStore::new(job_file_path_for(&database)).load()?;
        JobStore::new(dir.join(DELETE_JOBS_RECORD)).replace(jobs)?;
        copy_log(ops, &log_dir, dir)
    }

    fn check_restorable(&self, dir: &Path) -> anyhow::Result<()> {
        check_same_database(dir, &self.database_path()?)
    }

    /// Opens neither the store being replaced, which may be what failed, nor the
    /// one put back: this process may carry a newer schema than the binaries that
    /// come back with it. The daemon catches the store up with its log at start.
    fn restore(&self, dir: &Path) -> anyhow::Result<()> {
        let Some(meta) = snapshot_meta(dir)? else {
            return Ok(());
        };
        let config = self.config()?;
        let database = models::resolve_config_path("database_path", &config.database_path)?;
        let log_dir = models::resolve_log_dir(&config, &database)?;
        check_same_database(dir, &database)?;
        anyhow::ensure!(
            dir.join(LOG_COPY_DIR).is_dir(),
            "the snapshot in {} has no copy of the event log",
            dir.display()
        );
        restore_snapshot_with_its_log(&database, &meta)
            .context("could not restore the store snapshot")?;
        restore_embedder_record(dir, &database)?;
        restore_log(&mut OsFileOps, dir, &log_dir)
    }

    fn check_rollback(&self, dir: &Path) -> anyhow::Result<()> {
        self.check_restorable(dir)?;
        let meta = snapshot_meta(dir)?
            .with_context(|| format!("there is no store snapshot in {}", dir.display()))?;
        anyhow::ensure!(
            dir.join(LOG_COPY_DIR).is_dir(),
            "the snapshot in {} has no copy of the event log",
            dir.display()
        );
        verify_snapshot(&meta)
            .map(drop)
            .context("the store snapshot cannot be used")
    }

    fn save_current(&self, dir: &Path) -> anyhow::Result<()> {
        let config = self.config()?;
        let database = models::resolve_config_path("database_path", &config.database_path)?;
        let log_dir = models::resolve_log_dir(&config, &database)?;
        create_private_dir_all(dir)
            .with_context(|| format!("could not create {}", dir.display()))?;
        for file in [
            database.clone(),
            beside(&database, WAL_SUFFIX),
            fingerprint_path_for(&database),
        ] {
            let name = file.file_name().context("the database path has no name")?;
            copy_file_if_present(&file, &dir.join(name))?;
        }
        let record = dir.join(DATABASE_RECORD);
        write_atomically(&record, database.as_os_str().as_bytes(), &mut OsFileOps)
            .with_context(|| format!("could not write {}", record.display()))?;
        // A restore of the log that was killed can have left none in place.
        if log_dir.is_dir() {
            copy_log(&mut OsFileOps, &log_dir, dir)?;
        }
        Ok(())
    }

    fn restore_database(&self, dir: &Path) -> anyhow::Result<()> {
        self.check_rollback(dir)?;
        let database = self.database_path()?;
        let meta = snapshot_meta(dir)?
            .with_context(|| format!("there is no store snapshot in {}", dir.display()))?;
        // The log only grew since the snapshot, so its cursor is still in there. A log
        // that was replaced stops the old daemon, which then gets the old log back.
        restore_snapshot_with_its_log(&database, &meta)
            .context("could not restore the database")?;
        restore_embedder_record(dir, &database)
    }

    fn open_deletes(&self) -> anyhow::Result<Vec<String>> {
        let jobs = self.jobs()?.load()?;
        let open = jobs.into_iter().filter(|job| !job.state.is_final());
        Ok(open.map(|job| job.id).collect())
    }

    fn undone_deletes(&self, dir: &Path) -> anyhow::Result<UndoneJobs> {
        self.jobs()?.undone_since(&jobs_then(dir)?)
    }

    fn reopen_deletes(&self, dir: &Path) -> anyhow::Result<()> {
        self.jobs()?.go_back_to(&jobs_then(dir)?)
    }

    fn refused_since(&self, since: i64) -> anyhow::Result<u64> {
        let database = self.database_path()?;
        runtime()?
            .block_on(count_quarantined_since(&database, Millis(since)))
            .context("could not read which events were refused")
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
    out: &Mutex<dyn Write + Send>,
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
        out,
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
    let out = Mutex::new(std::io::stdout());
    with_system_env(home, config_path, &out, |env| upgrade(env, options))
}

/// Where recovery reports progress. Not stdout: setup runs it as a step, and
/// its stdout can be a pipe that carries another program's data.
fn recovery_out() -> Mutex<std::io::Stderr> {
    Mutex::new(std::io::stderr())
}

/// Recovers an interrupted upgrade with the real daemon, store and releases.
pub struct SystemRecovery;

impl InterruptedUpgrade for SystemRecovery {
    fn recover(&self, home: &Path) -> anyhow::Result<()> {
        let config_path = home.join(LIAM_DIR).join(DEFAULT_CONFIG);
        with_system_env(home, &config_path, &recovery_out(), |env| {
            recover_interrupted_upgrade(env).map(|_| ())
        })
    }
}

/// The store of `config_path`, opened and caught up with its log as `liamd` does.
#[cfg(test)]
pub(super) async fn open_for_test(config_path: &Path) -> anyhow::Result<DefaultGraph> {
    Ok(LiveStore::new(config_path.to_path_buf())
        .open()
        .await?
        .store)
}

#[cfg(test)]
mod tests {
    use liam_store::NewNode;

    use super::*;

    const REPORT_CHILD_MARKER: &str = "LIAM_RECOVERY_OUT_CHILD";
    const REPORT_CHILD_TEST: &str =
        "upgrade::system::tests::recovery_progress_is_written_by_the_child";
    const PROGRESS_LINE: &str = "recovery progress line";

    /// Run only inside the child process of the test below, which can see
    /// which stream the process wrote to.
    #[test]
    fn recovery_progress_is_written_by_the_child() {
        if std::env::var_os(REPORT_CHILD_MARKER).is_none() {
            return;
        }

        let out = recovery_out();
        writeln!(out.lock().unwrap(), "{PROGRESS_LINE}").expect("write progress");
    }

    #[test]
    fn recovery_progress_does_not_touch_stdout() {
        // Arrange
        let mut command = std::process::Command::new(std::env::current_exe().expect("test binary"));
        command
            .args([
                REPORT_CHILD_TEST,
                "--exact",
                "--nocapture",
                "--test-threads=1",
            ])
            .env(REPORT_CHILD_MARKER, "1");

        // Act
        let output = command.output().expect("run the child test");

        // Assert
        let stdout = String::from_utf8_lossy(&output.stdout);
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(output.status.success(), "{stdout}{stderr}");
        assert!(!stdout.contains(PROGRESS_LINE), "{stdout}");
        assert!(stderr.contains(PROGRESS_LINE), "{stderr}");
    }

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
        copy_dir(&mut OsFileOps, &from, &to).unwrap();

        // Assert
        assert_eq!(std::fs::read(to.join("top")).unwrap(), b"top");
        assert_eq!(std::fs::read(to.join("nested/deep")).unwrap(), b"deep");
    }

    #[test]
    fn copying_a_folder_that_is_missing_names_both_paths() {
        // Arrange
        let dir = tempfile::tempdir().unwrap();

        // Act
        let error = copy_dir(
            &mut OsFileOps,
            &dir.path().join("absent"),
            &dir.path().join("to"),
        )
        .unwrap_err();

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
        restore_log(&mut OsFileOps, &snapshot, &log_dir).unwrap();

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
        restore_log(&mut OsFileOps, &snapshot, &log_dir).unwrap();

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
        let error = restore_log(&mut OsFileOps, &snapshot, &log_dir).unwrap_err();

        // Assert
        assert!(
            format!("{error:#}").contains("could not remove the log"),
            "{error:#}"
        );
    }

    /// A store on the mock embedder with a file key, so no model or keychain is used.
    fn live_store(dir: &Path) -> (LiveStore, PathBuf) {
        let database = dir.join("liam.db");
        let config_path = dir.join("liam.toml");
        std::fs::write(
            &config_path,
            format!(
                "embedding_dims = 8\ndatabase_path = {database:?}\n[embedder]\nprovider = \"mock\"\n\
                 [encryption]\nmaster_key = \"file\"\nkey_file = {:?}\n",
                dir.join("key")
            ),
        )
        .unwrap();
        (LiveStore::new(config_path), database)
    }

    #[test]
    fn a_store_that_no_longer_opens_is_still_restored() {
        // Arrange
        let dir = tempfile::tempdir().unwrap();
        let (live, database) = live_store(dir.path());
        let fact = block_on(async {
            let store = live.open().await.unwrap().store;
            store
                .insert(NewNode::now("fact", "label", "written before the snapshot"))
                .await
                .unwrap()
        });
        let snapshot = dir.path().join("snapshot");
        live.snapshot(&snapshot).unwrap();
        std::fs::write(&database, b"not a database ".repeat(512)).unwrap();

        // Act
        live.restore(&snapshot).unwrap();

        // Assert
        let read_back = block_on(async {
            let store = live.open().await.unwrap().store;
            store.get(&fact, store.now()).await.unwrap()
        });
        assert!(read_back.is_some());
    }

    fn block_on<T>(future: impl std::future::Future<Output = T>) -> T {
        runtime().unwrap().block_on(future)
    }

    #[test]
    fn a_restore_opens_nothing_so_the_restored_file_is_the_snapshot_itself() {
        // Arrange
        let dir = tempfile::tempdir().unwrap();
        let (live, database) = live_store(dir.path());
        drop(block_on(live.open()).unwrap());
        let snapshot = dir.path().join("snapshot");
        live.snapshot(&snapshot).unwrap();
        let taken = snapshot_meta(&snapshot).unwrap().unwrap();

        // Act
        live.restore(&snapshot).unwrap();

        // Assert
        assert_eq!(
            std::fs::read(&database).unwrap(),
            std::fs::read(taken.with_extension("db")).unwrap()
        );
        assert!(!beside(&database, "-wal").exists());
    }

    #[test]
    fn a_snapshot_of_another_database_is_refused() {
        // Arrange
        let (one, other) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
        let (first, _) = live_store(one.path());
        drop(block_on(first.open()).unwrap());
        let snapshot = one.path().join("snapshot");
        first.snapshot(&snapshot).unwrap();
        let (second, database) = live_store(other.path());
        std::fs::write(&database, b"newer writes").unwrap();

        // Act
        let error = second.restore(&snapshot).unwrap_err();

        // Assert
        assert!(format!("{error:#}").contains("was taken of"), "{error:#}");
        assert_eq!(std::fs::read(&database).unwrap(), b"newer writes");
    }

    #[test]
    fn a_snapshot_of_another_database_cannot_be_restored_and_says_which_config_to_use() {
        // Arrange
        let (one, other) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
        let (first, database) = live_store(one.path());
        drop(block_on(first.open()).unwrap());
        let snapshot = one.path().join("snapshot");
        first.snapshot(&snapshot).unwrap();
        let (second, _) = live_store(other.path());

        // Act
        let error = second.check_restorable(&snapshot).unwrap_err();

        // Assert
        let message = format!("{error:#}");
        let advice = format!("whose database_path is {}", database.display());
        assert!(message.contains(&advice), "{message}");
        assert!(message.contains("liam --config"), "{message}");
    }

    /// Does the real work and records the order of it.
    #[derive(Default)]
    struct RecordingOps {
        calls: Vec<String>,
        fail_rename_to: Option<PathBuf>,
    }

    fn name(path: &Path) -> String {
        path.file_name().unwrap().to_string_lossy().into_owned()
    }

    impl FileOps for RecordingOps {
        fn write_all(&mut self, file: &mut File, bytes: &[u8]) -> std::io::Result<()> {
            OsFileOps.write_all(file, bytes)
        }
        fn sync_file(&mut self, file: &File) -> std::io::Result<()> {
            self.calls.push("sync file".to_owned());
            OsFileOps.sync_file(file)
        }
        fn truncate(&mut self, file: &File, len: u64) -> std::io::Result<()> {
            OsFileOps.truncate(file, len)
        }
        fn sync_dir(&mut self, dir: &Path) -> std::io::Result<()> {
            self.calls.push(format!("sync {}", name(dir)));
            OsFileOps.sync_dir(dir)
        }
        fn rename(&mut self, from: &Path, to: &Path) -> std::io::Result<()> {
            self.calls.push(format!("rename to {}", name(to)));
            if self.fail_rename_to.take_if(|path| path == to).is_some() {
                return Err(std::io::Error::other("rename boom"));
            }
            OsFileOps.rename(from, to)
        }
    }

    /// A folder `home` with a one-file live log and a snapshot that holds a copy
    /// of another one.
    fn log_and_copy(root: &Path) -> (PathBuf, PathBuf) {
        let home = root.join("home");
        let snapshot = home.join("snapshot");
        std::fs::create_dir_all(snapshot.join(LOG_COPY_DIR)).unwrap();
        std::fs::write(snapshot.join(LOG_COPY_DIR).join("segment"), b"copy").unwrap();
        let log_dir = home.join("log");
        std::fs::create_dir(&log_dir).unwrap();
        std::fs::write(log_dir.join("segment"), b"live").unwrap();
        (snapshot, log_dir)
    }

    #[test]
    fn a_restored_log_is_on_disk_before_the_live_log_goes() {
        // Arrange
        let dir = tempfile::tempdir().unwrap();
        let (snapshot, log_dir) = log_and_copy(dir.path());
        let mut ops = RecordingOps::default();

        // Act
        restore_log(&mut ops, &snapshot, &log_dir).unwrap();

        // Assert
        assert_eq!(
            ops.calls,
            [
                "sync file",
                "sync log.restore",
                "sync home",
                "rename to log.pre-restore",
                "rename to log",
                "sync home"
            ]
        );
        assert!(!beside(&log_dir, LOG_ASIDE_SUFFIX).exists());
    }

    #[test]
    fn a_log_copy_in_a_snapshot_is_synced_with_its_folders() {
        // Arrange
        let dir = tempfile::tempdir().unwrap();
        let (_, log_dir) = log_and_copy(dir.path());
        let taken = dir.path().join("taken");
        let mut ops = RecordingOps::default();

        // Act
        copy_log(&mut ops, &log_dir, &taken).unwrap();

        // Assert
        assert_eq!(ops.calls, ["sync file", "sync event-log", "sync taken"]);
    }

    #[test]
    fn a_log_copy_that_does_not_land_puts_the_live_log_back() {
        // Arrange
        let dir = tempfile::tempdir().unwrap();
        let (snapshot, log_dir) = log_and_copy(dir.path());
        let mut ops = RecordingOps {
            fail_rename_to: Some(log_dir.clone()),
            ..RecordingOps::default()
        };

        // Act
        let restored = restore_log(&mut ops, &snapshot, &log_dir);

        // Assert
        assert!(restored.is_err());
        assert_eq!(std::fs::read(log_dir.join("segment")).unwrap(), b"live");
    }

    #[test]
    fn a_log_copy_that_cannot_be_read_leaves_the_live_log_alone() {
        // Arrange
        let dir = tempfile::tempdir().unwrap();
        let snapshot = dir.path().join("snapshot");
        std::fs::create_dir_all(snapshot.join(LOG_COPY_DIR)).unwrap();
        std::os::unix::fs::symlink(
            dir.path().join("absent"),
            snapshot.join(LOG_COPY_DIR).join("segment"),
        )
        .unwrap();
        let log_dir = dir.path().join("log");
        std::fs::create_dir(&log_dir).unwrap();
        std::fs::write(log_dir.join("segment"), b"live").unwrap();

        // Act
        let restored = restore_log(&mut OsFileOps, &snapshot, &log_dir);

        // Assert
        assert!(restored.is_err());
        assert_eq!(std::fs::read(log_dir.join("segment")).unwrap(), b"live");
    }
}
