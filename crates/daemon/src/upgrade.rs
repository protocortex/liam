// SPDX-License-Identifier: Apache-2.0
//! The outside effects `liam upgrade` needs, each behind a trait so tests run
//! none of them for real: the store lock, free disk space and the prompt. The
//! daemon is stopped and started through `ServiceManager`.

pub(crate) mod config_pin;
mod failure;
mod journal;
mod recovery;
pub mod release;
mod rollback;
pub mod swap;
mod system;

use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, PoisonError};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use anyhow::Context;

use crate::config::{DEFAULT_CONFIG, LIAM_DIR};
use crate::delete_job::UndoneJobs;
use crate::receipt::{self, detect_method, InstallMethod, Receipt};
use crate::service::ServiceManager;
use crate::setup::{Readiness, SetupLock, READY_TIMEOUT, SOCKET_FILE};
use config_pin::pin_local_provider;
use failure::Failure;
use journal::{Entry, HeldReason};
use recovery::{held_message, MANUAL_RECOVERY};
use release::{ReleaseSource, Staged};

pub use failure::{log_unresolved_failure, unresolved_failure, UpgradeFailed};
pub use recovery::{before_store_use, recover_interrupted_upgrade, Recovery};
pub use system::{
    migrate_store, run_upgrade, LiveStore, ProcessMigrator, SystemDisk, SystemLocker,
    SystemRecovery,
};

/// Where the pre-upgrade store snapshot lives, under `~/.liam`.
const SNAPSHOT_DIR: &str = "upgrade-snapshot";
/// Where a snapshot is written before it is renamed into `SNAPSHOT_DIR`, and
/// where one that is no longer needed goes to be removed.
const SNAPSHOT_PARTIAL_DIR: &str = "upgrade-snapshot.partial";
/// Starts the name of a snapshot set aside so that a newer one cannot replace it.
const SNAPSHOT_KEPT_PREFIX: &str = "upgrade-snapshot-kept-";

/// How long clearing a failure waits for another setup or upgrade to end.
const CLEAR_LOCK_WAIT: Duration = Duration::from_secs(5);

/// Takes the exclusive store lock. The guard releases it when dropped.
pub trait StoreLocker {
    fn lock(&self, database: &Path) -> anyhow::Result<Box<dyn Send>>;
}

pub trait DiskSpace {
    /// Bytes free on the volume that holds `path`.
    fn available(&self, path: &Path) -> anyhow::Result<u64>;
}

pub trait Confirm {
    /// Asks `question` and returns whether the answer was a yes.
    fn confirm(&self, question: &str) -> bool;
}

/// Finishes or undoes an upgrade a crash interrupted. `liam setup` runs it
/// with the setup lock held, before it changes anything.
pub trait InterruptedUpgrade {
    fn recover(&self, home: &Path) -> anyhow::Result<()>;
}

/// Finds and downloads releases.
pub trait Releases {
    /// The newest published version, such as `0.2.0`.
    fn latest_version(&self) -> anyhow::Result<String>;
    /// Downloads and verifies the release `tag` (such as `v0.2.0`) into a
    /// staging folder inside `dest_dir`.
    fn download(&self, tag: &str, dest_dir: &Path) -> anyhow::Result<Staged>;
}

impl Releases for ReleaseSource {
    fn latest_version(&self) -> anyhow::Result<String> {
        ReleaseSource::latest_version(self)
    }

    fn download(&self, tag: &str, dest_dir: &Path) -> anyhow::Result<Staged> {
        ReleaseSource::download(self, tag, dest_dir)
    }
}

/// The store as an upgrade sees it: where it is, a copy of it to go back to.
pub trait Store {
    fn database_path(&self) -> anyhow::Result<PathBuf>;
    /// Writes a verified snapshot of the store into `dir`.
    fn snapshot(&self, dir: &Path) -> anyhow::Result<()>;
    /// Fails, changing nothing, when the snapshot in `dir` cannot go back over this store.
    fn check_restorable(&self, dir: &Path) -> anyhow::Result<()>;
    /// Puts the snapshot in `dir` back in place of the store.
    fn restore(&self, dir: &Path) -> anyhow::Result<()>;
    /// Fails, changing nothing, when the snapshot in `dir` is damaged, has no store
    /// or no event log in it, or belongs to another database.
    fn check_rollback(&self, dir: &Path) -> anyhow::Result<()>;
    /// Copies the closed store as it is, with its event log and key registry, to `dir`.
    fn save_current(&self, dir: &Path) -> anyhow::Result<()>;
    /// Puts back only the database of the snapshot in `dir`. The event log stays, and
    /// the next open replays what the database lacks.
    fn restore_database(&self, dir: &Path) -> anyhow::Result<()>;
    /// The delete jobs that the event log of the snapshot in `dir` undoes, or may
    /// undo. Changes nothing.
    /// The ids of the delete jobs that are not done or cancelled.
    fn open_deletes(&self) -> anyhow::Result<Vec<String>>;
    fn undone_deletes(&self, dir: &Path) -> anyhow::Result<UndoneJobs>;
    /// Puts those jobs back to where they were at the snapshot. The next daemon runs
    /// the reopened ones before it serves. Safe to run again.
    fn reopen_deletes(&self, dir: &Path) -> anyhow::Result<()>;
    /// How many logged events a replay refused at or after `since`, in Unix
    /// milliseconds.
    fn refused_since(&self, since: i64) -> anyhow::Result<u64>;
}

/// Brings the store's schema up to what the installed binaries expect. It must
/// run the installed `liam`, not the running one, which still holds the old code.
pub trait Migrator {
    fn migrate(&self) -> anyhow::Result<()>;
}

/// Everything an upgrade touches, so a test can replace each of them.
pub struct UpgradeEnv<'a> {
    pub home: &'a Path,
    /// The canonical path of the running `liam` binary.
    pub exe: &'a Path,
    /// The version of the running binary.
    pub version: &'a str,
    pub releases: &'a dyn Releases,
    pub confirm: &'a dyn Confirm,
    pub stdin_is_terminal: bool,
    pub service: &'a dyn ServiceManager,
    pub store: &'a dyn Store,
    pub migrator: &'a dyn Migrator,
    pub readiness: &'a dyn Readiness,
    pub locker: &'a dyn StoreLocker,
    pub disk: &'a dyn DiskSpace,
    pub out: &'a Mutex<dyn Write + Send>,
    /// The longest an upgrade waits for the setup lock.
    pub lock_wait: Duration,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct UpgradeOptions {
    /// Do not ask before downloading.
    pub yes: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Outcome {
    UpToDate {
        version: String,
    },
    /// The owner answered no.
    Declined,
    Upgraded {
        from: String,
        to: String,
    },
    /// A Homebrew or unmanaged install: the store was migrated and the
    /// binaries were left alone.
    Migrated,
}

/// Upgrades liam. Holds the setup lock for the whole run.
pub fn upgrade(env: &UpgradeEnv<'_>, options: UpgradeOptions) -> anyhow::Result<Outcome> {
    let _lock = SetupLock::acquire(env.home, env.lock_wait)?;
    tracing::info!("upgrade step: recover an interrupted upgrade");
    recover_interrupted_upgrade(env)?;
    let read = receipt::read(env.home)?;
    if let Some(warning) = &read.warning {
        say(env, warning);
    }
    let outcome = match (detect_method(env.exe, read.receipt.as_ref()), read.receipt) {
        (Some(InstallMethod::Script), Some(receipt)) => upgrade_script(env, options, &receipt),
        (Some(InstallMethod::Homebrew), _) => migrate_homebrew(env),
        _ => migrate_unmanaged(env),
    }?;
    if matches!(outcome, Outcome::Upgraded { .. } | Outcome::Migrated) {
        settle_failure(env);
    }
    Ok(outcome)
}

/// Forgets the failure of an earlier upgrade once one has worked, unless only the
/// owner can say that it is resolved.
fn settle_failure(env: &UpgradeEnv<'_>) {
    match failure::settle_after_success(env.home) {
        Ok(false) => {}
        Ok(true) => say(
            env,
            "an earlier failed upgrade is not resolved, see `liam doctor`",
        ),
        Err(error) => say(env, &format!("{error:#}")),
    }
}

/// Forgets a failed upgrade that the owner has resolved. The saved copy stays.
///
/// # Errors
///
/// Fails while a rollback is unfinished, which the record is needed to finish.
pub fn clear_failure(home: &Path) -> anyhow::Result<String> {
    let _lock = SetupLock::acquire(home, CLEAR_LOCK_WAIT)?;
    if let Some(Entry::RollingBack(step)) = journal::read(home)? {
        anyhow::ensure!(
            rollback::is_outdated(home, &step),
            "the rollback is not finished, run `liam upgrade` first"
        );
        journal::clear(home)?;
    }
    let saved = match failure::read(home) {
        Ok(None) => return Ok("there is no failed upgrade to clear".to_owned()),
        Ok(Some(failure)) => failure
            .saved
            .into_iter()
            .chain(failure.earlier_saved)
            .collect(),
        Err(_) => Vec::new(),
    };
    failure::clear(home)?;
    let mut message = "the failed upgrade is cleared".to_owned();
    for folder in saved {
        message.push_str(&format!(
            "\nthe saved copy in {folder} stays, delete it once you do not need it"
        ));
    }
    Ok(message)
}

/// How far a script upgrade got, which decides what a failure undoes.
#[derive(Default)]
struct Progress {
    stopped: bool,
    swapped: bool,
    /// The job was asked to start, so the new daemon may have taken writes, and
    /// going back must keep them.
    started: bool,
    ready: bool,
}

fn upgrade_script(
    env: &UpgradeEnv<'_>,
    options: UpgradeOptions,
    receipt: &Receipt,
) -> anyhow::Result<Outcome> {
    tracing::info!("upgrade step: look up the latest version");
    let latest = env.releases.latest_version()?;
    if !release::is_newer(&latest, env.version)? {
        // Re-running install.sh swaps in a new binary and runs `liam setup`, so
        // an install that reads as current can still need its provider pinned.
        pin_local_provider(
            &env.home.join(LIAM_DIR).join(DEFAULT_CONFIG),
            &env.store.database_path()?,
        )?;
        say(env, &format!("liam is up to date ({})", env.version));
        return Ok(Outcome::UpToDate {
            version: env.version.to_owned(),
        });
    }
    if !options.yes {
        anyhow::ensure!(
            env.stdin_is_terminal,
            "liam {latest} is available but there is no terminal to ask; rerun with --yes"
        );
        let question = format!("Upgrade liam {} to {latest}?", env.version);
        if !env.confirm.confirm(&question) {
            say(env, "nothing was changed");
            return Ok(Outcome::Declined);
        }
    }
    tracing::info!("upgrade step: download");
    let staged = env
        .releases
        .download(&format!("v{latest}"), &receipt.bin_dir)?;
    let mut progress = Progress::default();
    match replace_binaries(env, receipt, &staged, &latest, &mut progress) {
        Ok(()) => {
            clean_up(env, &receipt.bin_dir, &staged);
            say(env, &format!("upgraded liam to {latest}"));
            Ok(Outcome::Upgraded {
                from: env.version.to_owned(),
                to: latest,
            })
        }
        Err(error) if progress.ready => Err(error.context(
            "the new version is running but the upgrade is not recorded; rerun `liam upgrade` \
             to finish it",
        )),
        Err(error) if progress.started => {
            let failed = rollback::after_failed_readiness(env, Some(receipt), &latest, &error);
            remove_download(env, &staged);
            Err(failed)
        }
        Err(error) => Err(undo(env, &receipt.bin_dir, &staged, &progress, error)),
    }
}

/// Everything from the disk check to the receipt. The receipt is last, so a
/// run that stops earlier still reads as unfinished.
fn replace_binaries(
    env: &UpgradeEnv<'_>,
    receipt: &Receipt,
    staged: &Staged,
    latest: &str,
    progress: &mut Progress,
) -> anyhow::Result<()> {
    let database = env.store.database_path()?;
    check_space(env, &database)?;
    tracing::info!("upgrade step: stop the job");
    progress.stopped = true;
    env.service.stop()?;
    {
        // Held until the new binaries have migrated, so nothing opens the
        // store in between, and released before the daemon starts.
        let _lock = env.locker.lock(&database)?;
        take_snapshot(env)?;
        journal::write(env.home, &Entry::Swapping)?;
        tracing::info!("upgrade step: swap the binaries");
        progress.swapped = true;
        swap::swap_in(&receipt.bin_dir, staged)?;
        tracing::info!("upgrade step: migrate the store");
        env.migrator.migrate()?;
    }
    // Recorded before the start, so that a run killed from here on never
    // restores over writes the new daemon took.
    journal::write(env.home, &Entry::Serving(latest.to_owned()))?;
    progress.started = true;
    start_and_wait(env)?;
    progress.ready = true;
    tracing::info!("upgrade step: update the receipt");
    receipt::write(
        env.home,
        &Receipt {
            version: latest.to_owned(),
            ..receipt.clone()
        },
    )
}

fn start_and_wait(env: &UpgradeEnv<'_>) -> anyhow::Result<()> {
    tracing::info!("upgrade step: start the job");
    env.service.start()?;
    wait_ready(env, READY_TIMEOUT)
}

fn wait_ready(env: &UpgradeEnv<'_>, timeout: Duration) -> anyhow::Result<()> {
    tracing::info!("upgrade step: wait for ready");
    let socket = env.home.join(LIAM_DIR).join(SOCKET_FILE);
    env.readiness.wait_ready(&socket, timeout).with_context(|| {
        format!(
            "the daemon did not answer within {} seconds",
            timeout.as_secs()
        )
    })
}

fn remove_download(env: &UpgradeEnv<'_>, staged: &Staged) {
    if let Err(problem) = swap::remove_staging(std::slice::from_ref(&staged.dir)) {
        say(
            env,
            &format!("could not remove the download folder: {problem:#}"),
        );
    }
}

/// The snapshot and the swapped binaries need twice the store's size.
fn check_space(env: &UpgradeEnv<'_>, database: &Path) -> anyhow::Result<()> {
    let needed = 2 * std::fs::metadata(database).map_or(0, |meta| meta.len());
    let available = env.disk.available(database)?;
    anyhow::ensure!(
        available >= needed,
        "not enough free space to upgrade safely: {needed} bytes are needed (twice the store \
         size) and {available} are free. Nothing was changed"
    );
    Ok(())
}

/// Undoes a failed upgrade and returns `error`, with a note on how the undo went.
fn undo(
    env: &UpgradeEnv<'_>,
    bin_dir: &Path,
    staged: &Staged,
    progress: &Progress,
    error: anyhow::Error,
) -> anyhow::Error {
    tracing::warn!(error = %format!("{error:#}"), "upgrade failed, undoing it");
    let undone = if progress.swapped {
        roll_back(env, Some(bin_dir))
    } else {
        abort_before_swap(env, progress)
    };
    remove_download(env, staged);
    match undone {
        Ok(()) => error.context("the upgrade failed and the previous version is back"),
        Err(problem) => error.context(format!(
            "the upgrade failed and going back also failed ({problem:#}); old binaries that were \
             not put back are the .prev files in {} and the store snapshot is in {}. See \
             {MANUAL_RECOVERY}",
            bin_dir.display(),
            snapshot_dir(env.home).display()
        )),
    }
}

/// Nothing was swapped, so the binaries and store are as they were; the job
/// only has to come back.
fn abort_before_swap(env: &UpgradeEnv<'_>, progress: &Progress) -> anyhow::Result<()> {
    // A journal entry here belongs to an earlier run that still needs its snapshot.
    if journal::read(env.home)?.is_none() {
        remove_dir_if_present(&snapshot_dir(env.home))?;
    }
    if progress.stopped {
        env.service.start()?;
    }
    Ok(())
}

/// Stops the job, puts the `.prev` binaries in `bin_dir` and the snapshot back
/// and starts the job, waiting until it is ready.
fn roll_back(env: &UpgradeEnv<'_>, bin_dir: Option<&Path>) -> anyhow::Result<()> {
    env.store.check_restorable(&snapshot_dir(env.home))?;
    tracing::info!("rollback: stop, restore the binaries and the store, start");
    env.service.stop()?;
    let problems = {
        let _lock = env.locker.lock(&env.store.database_path()?)?;
        restore(env, bin_dir)?
    };
    start_restored(env, problems)
}

/// Puts the binaries and the store back. Both are tried even when the first
/// fails, and the problems are returned. The caller holds the store lock.
///
/// An error means that the job must not start: the entry on disk still allows
/// another restore, which would lose what a daemon writes from here on.
fn restore(env: &UpgradeEnv<'_>, bin_dir: Option<&Path>) -> anyhow::Result<Vec<String>> {
    // Read again under the lock, since a daemon may have served before it.
    anyhow::ensure!(
        !matches!(journal::read(env.home)?, Some(Entry::Serving(_))),
        "a daemon used the store meanwhile, so it was not put back; rerun `liam upgrade`"
    );
    let not_started = "the job was not started, so nothing is lost; rerun `liam upgrade`";
    journal::write(env.home, &Entry::Restoring).context(not_started)?;
    let mut problems = Vec::new();
    if let Some(Err(error)) = bin_dir.map(swap::restore_prev) {
        problems.push(format!("restore the binaries: {error:#}"));
    }
    let snapshot = snapshot_dir(env.home);
    if snapshot.exists() {
        if let Err(error) = env.store.restore(&snapshot) {
            problems.push(format!("restore the store: {error:#}"));
        }
    }
    let reason = if problems.is_empty() {
        HeldReason::Restored
    } else {
        HeldReason::RestoreFailed
    };
    journal::write(env.home, &Entry::Held(reason)).context(not_started)?;
    Ok(problems)
}

/// Starts the job after `restore`. The snapshot stays unless everything worked.
fn start_restored(env: &UpgradeEnv<'_>, mut problems: Vec<String>) -> anyhow::Result<()> {
    if let Err(error) = start_and_wait(env) {
        problems.push(format!("start the job: {error:#}"));
    }
    anyhow::ensure!(problems.is_empty(), "{}", problems.join("; "));
    discard_snapshot(env)
}

/// Removes what a finished upgrade no longer needs. A failure only warns: the
/// upgrade worked, and the next run removes the leftovers.
fn clean_up(env: &UpgradeEnv<'_>, bin_dir: &Path, staged: &Staged) {
    tracing::info!("upgrade step: clean up");
    let results = [
        swap::remove_prev(bin_dir),
        discard_snapshot(env),
        swap::remove_staging(std::slice::from_ref(&staged.dir)),
    ];
    for problem in results.into_iter().filter_map(Result::err) {
        say(
            env,
            &format!("could not clean up after the upgrade: {problem:#}"),
        );
    }
}

/// A Homebrew install: the binaries are Homebrew's, so the store is migrated
/// and the job restarted around them.
fn migrate_homebrew(env: &UpgradeEnv<'_>) -> anyhow::Result<Outcome> {
    say(
        env,
        "liam is installed with Homebrew: run `brew upgrade liam` to update its binaries",
    );
    migrate_with_job_stopped(env)
}

/// No receipt and no Cellar path: liam does not know who owns the binaries, so
/// it migrates the store and leaves them alone. `liam setup` installs the job
/// for every install method, so it is stopped here too.
fn migrate_unmanaged(env: &UpgradeEnv<'_>) -> anyhow::Result<Outcome> {
    say(
        env,
        "liam was not installed by install.sh or Homebrew, so its binaries are left alone",
    );
    migrate_with_job_stopped(env)
}

fn migrate_with_job_stopped(env: &UpgradeEnv<'_>) -> anyhow::Result<Outcome> {
    let database = env.store.database_path()?;
    tracing::info!("upgrade step: stop the job");
    env.service.stop()?;
    let prepared = env
        .locker
        .lock(&database)
        .and_then(|lock| take_snapshot(env).map(|()| lock));
    let lock = match prepared {
        Ok(lock) => lock,
        // The store was not changed, so the job only has to come back.
        Err(error) => {
            return Err(match start_and_wait(env) {
                Ok(()) => error,
                Err(problem) => error.context(format!("the job did not come back: {problem:#}")),
            })
        }
    };
    tracing::info!("upgrade step: migrate the store");
    let Err(error) = env.migrator.migrate() else {
        drop(lock);
        if let Err(error) = start_and_wait(env) {
            return Err(keep_unowned_binaries(env, &error));
        }
        discard_snapshot(env)?;
        return Ok(Outcome::Migrated);
    };
    tracing::warn!(error = %format!("{error:#}"), "migration failed, restoring the store");
    // The lock is kept until the restore is recorded, so no daemon writes in between.
    let restored = restore(env, None);
    drop(lock);
    Err(
        match restored.and_then(|problems| start_restored(env, problems)) {
            Ok(()) => error.context("the migration failed and the store was restored"),
            Err(problem) => error.context(format!(
                "the migration failed and going back also failed ({problem:#}); the store \
                 snapshot is in {}. See {MANUAL_RECOVERY}",
                snapshot_dir(env.home).display()
            )),
        },
    )
}

/// Reports a daemon that did not get ready on binaries that liam may not replace,
/// and holds the snapshot, which a later run would take for a leftover.
fn keep_unowned_binaries(env: &UpgradeEnv<'_>, error: &anyhow::Error) -> anyhow::Error {
    if let Err(problem) = journal::write(env.home, &Entry::Held(HeldReason::NewerWrites)) {
        say(env, &format!("{problem:#}"));
    }
    let failure = Failure::new("the old version", env.version, format!("{error:#}"));
    let why = anyhow::anyhow!(
        "liam did not install these binaries, so it cannot replace them. Go back with the tool \
         that did, such as Homebrew"
    );
    rollback::keep_new_version(env, failure, &why)
}

/// Replaces a disposable older snapshot with a fresh one, and sets aside one
/// that is still needed. The older one stays until the new one is whole. The
/// caller holds the store lock.
fn take_snapshot(env: &UpgradeEnv<'_>) -> anyhow::Result<()> {
    tracing::info!("upgrade step: snapshot the store");
    let snapshot = snapshot_dir(env.home);
    let partial = partial_snapshot_dir(env.home);
    // The new daemon resumes open jobs as it starts, and a delete removes this snapshot.
    let open = env.store.open_deletes()?;
    anyhow::ensure!(
        open.is_empty(),
        "these delete jobs are not finished: {}. Run `liamd delete --resume <id>` or \
         `liamd delete --cancel <id>` for each, then `liam upgrade` again",
        open.join(", ")
    );
    remove_dir_if_present(&partial)?;
    if let Err(error) = env.store.snapshot(&partial) {
        return Err(match remove_dir_if_present(&partial) {
            Ok(()) => error,
            Err(problem) => error.context(format!("{problem:#}")),
        });
    }
    if let Some(entry) = journal::read(env.home)? {
        set_snapshot_aside(env, &snapshot, &entry)?;
        journal::clear(env.home)?;
    }
    remove_dir_if_present(&snapshot)?;
    std::fs::rename(&partial, &snapshot)
        .and_then(|()| sync_dir(&env.home.join(LIAM_DIR)))
        .with_context(|| format!("could not move the snapshot to {}", snapshot.display()))
}

fn set_snapshot_aside(env: &UpgradeEnv<'_>, snapshot: &Path, entry: &Entry) -> anyhow::Result<()> {
    if !snapshot.exists() {
        return Ok(());
    }
    let stamp = SystemTime::now().duration_since(UNIX_EPOCH)?.as_millis();
    let kept = snapshot.with_file_name(format!("{SNAPSHOT_KEPT_PREFIX}{stamp}"));
    std::fs::rename(snapshot, &kept)
        .with_context(|| format!("could not set aside {}", snapshot.display()))?;
    let reason = match entry {
        Entry::Held(reason) => *reason,
        _ => HeldReason::Unknown,
    };
    say(env, &held_message(&kept, reason));
    Ok(())
}

/// Removes a snapshot that nothing needs any more, and its journal entry. It
/// loses its name first, so a kill never leaves part of it looking whole.
fn discard_snapshot(env: &UpgradeEnv<'_>) -> anyhow::Result<()> {
    let snapshot = snapshot_dir(env.home);
    let discarded = partial_snapshot_dir(env.home);
    if snapshot.exists() {
        std::fs::rename(&snapshot, &discarded)
            .with_context(|| format!("could not remove {}", snapshot.display()))?;
    }
    journal::clear(env.home)?;
    remove_dir_if_present(&discarded)
}

fn snapshot_dir(home: &Path) -> PathBuf {
    home.join(LIAM_DIR).join(SNAPSHOT_DIR)
}

fn partial_snapshot_dir(home: &Path) -> PathBuf {
    home.join(LIAM_DIR).join(SNAPSHOT_PARTIAL_DIR)
}

/// Makes the names created or removed in `dir` survive a power loss.
fn sync_dir(dir: &Path) -> std::io::Result<()> {
    std::fs::File::open(dir)?.sync_all()
}

fn remove_dir_if_present(dir: &Path) -> anyhow::Result<()> {
    match std::fs::remove_dir_all(dir) {
        Err(error) if error.kind() != std::io::ErrorKind::NotFound => {
            Err(error).with_context(|| format!("could not remove {}", dir.display()))
        }
        _ => Ok(()),
    }
}

fn say(env: &UpgradeEnv<'_>, line: &str) {
    let mut out = env.out.lock().unwrap_or_else(PoisonError::into_inner);
    let _ = writeln!(out, "{line}");
}

#[cfg(test)]
mod rollback_tests;
#[cfg(test)]
mod tests;
