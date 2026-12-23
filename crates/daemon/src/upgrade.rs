// SPDX-License-Identifier: Apache-2.0
//! The outside effects `liam upgrade` needs, each behind a trait so tests run
//! none of them for real: the store lock, free disk space and the prompt. The
//! daemon is stopped and started through `ServiceManager`.

pub(crate) mod config_pin;
mod journal;
pub mod release;
pub mod swap;
mod system;

use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, PoisonError};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use anyhow::Context;

use crate::config::{DEFAULT_CONFIG, LIAM_DIR};
use crate::receipt::{self, detect_method, InstallMethod, Receipt};
use crate::service::ServiceManager;
use crate::setup::{Readiness, SetupLock, READY_TIMEOUT, SOCKET_FILE};
use config_pin::pin_local_provider;
use journal::Entry;
use release::{ReleaseSource, Staged};
use swap::Leftovers;

pub use system::{
    migrate_store, run_upgrade, LiveStore, ProcessMigrator, SystemDisk, SystemLocker,
    SystemRecovery,
};

/// Where the pre-upgrade store snapshot lives, under `~/.liam`.
const SNAPSHOT_DIR: &str = "upgrade-snapshot";
/// Where a snapshot is written before it is renamed into `SNAPSHOT_DIR`.
const SNAPSHOT_PARTIAL_DIR: &str = "upgrade-snapshot.partial";
/// Starts the name of a snapshot set aside so that a newer one cannot replace it.
const SNAPSHOT_KEPT_PREFIX: &str = "upgrade-snapshot-kept-";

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
    /// Puts the snapshot in `dir` back in place of the store.
    fn restore(&self, dir: &Path) -> anyhow::Result<()>;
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

/// What `recover_interrupted_upgrade` found.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Recovery {
    Nothing,
    /// The new binaries never reached ready, so the old binaries and store are back.
    RolledBack,
    /// The upgrade had finished; its leftovers are removed.
    CleanedUp,
    /// The new daemon may have served, so the upgrade was completed and the
    /// snapshot kept.
    Finished,
    /// A restore failed earlier, so the snapshot is left for the owner.
    Kept,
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
    match (detect_method(env.exe, read.receipt.as_ref()), read.receipt) {
        (Some(InstallMethod::Script), Some(receipt)) => upgrade_script(env, options, &receipt),
        (Some(InstallMethod::Homebrew), _) => migrate_homebrew(env),
        _ => migrate_unmanaged(env),
    }
}

/// Finds what a killed upgrade left behind. Rolls back only while the new
/// daemon cannot have served, never drops a snapshot that a restore still
/// needs, and otherwise removes the leftovers. The caller holds the setup lock.
pub fn recover_interrupted_upgrade(env: &UpgradeEnv<'_>) -> anyhow::Result<Recovery> {
    let Some(receipt) = receipt::read(env.home)?
        .receipt
        .filter(|receipt| receipt.method == InstallMethod::Script)
    else {
        return Ok(Recovery::Nothing);
    };
    let bin_dir = &receipt.bin_dir;
    let found = if bin_dir.is_dir() {
        swap::leftovers(bin_dir)?
    } else {
        Leftovers::default()
    };
    let snapshot = snapshot_dir(env.home);
    if found.is_empty() && !snapshot.exists() {
        return Ok(Recovery::Nothing);
    }
    let interrupted_restore = match journal::read(env.home)? {
        Some(Entry::Serving(version)) => {
            finish_upgrade(env, &receipt, version, &found)?;
            return Ok(Recovery::Finished);
        }
        Some(Entry::Held) => {
            tracing::warn!("recovery: keeping the snapshot of an earlier upgrade");
            say_snapshot_kept(env);
            swap::remove_staging(&found.staging)?;
            return Ok(Recovery::Kept);
        }
        Some(Entry::Restoring) => true,
        None => false,
    };
    // With no journal entry the daemon was never started, and the receipt is
    // written last, so another version there means the swap did not finish.
    if interrupted_restore || (found.prev && receipt.version != env.version) {
        tracing::warn!("recovery: the upgrade did not finish, rolling back");
        say(
            env,
            "a previous upgrade did not finish, restoring the old version",
        );
        roll_back(env, bin_dir)?;
        swap::remove_staging(&found.staging)?;
        return Ok(Recovery::RolledBack);
    }
    tracing::info!("recovery: removing the leftovers of an earlier upgrade");
    swap::remove_prev(bin_dir)?;
    remove_dir_if_present(&snapshot)?;
    swap::remove_staging(&found.staging)?;
    Ok(Recovery::CleanedUp)
}

/// Completes an upgrade whose new daemon may already have taken writes. The
/// snapshot is held, because going back to it would lose them.
fn finish_upgrade(
    env: &UpgradeEnv<'_>,
    receipt: &Receipt,
    version: String,
    found: &Leftovers,
) -> anyhow::Result<()> {
    tracing::warn!("recovery: the new daemon was started, finishing the upgrade");
    say(
        env,
        "a previous upgrade stopped after the new daemon started, finishing it",
    );
    // A loaded job cannot be started again, so it is stopped first.
    if let Err(error) = env.service.stop().and_then(|()| start_and_wait(env)) {
        say(
            env,
            &format!("the daemon is not ready, run `liam doctor`: {error:#}"),
        );
    }
    tracing::info!("recovery: update the receipt");
    receipt::write(
        env.home,
        &Receipt {
            version,
            ..receipt.clone()
        },
    )?;
    journal::write(env.home, &Entry::Held)?;
    swap::remove_prev(&receipt.bin_dir)?;
    swap::remove_staging(&found.staging)?;
    say_snapshot_kept(env);
    Ok(())
}

fn say_snapshot_kept(env: &UpgradeEnv<'_>) {
    let snapshot = snapshot_dir(env.home);
    if snapshot.exists() {
        say(
            env,
            &format!(
                "the store snapshot taken before an upgrade is kept in {}; delete it once you \
                 no longer need it",
                snapshot.display()
            ),
        );
    }
}

/// How far a script upgrade got, which decides what a failure undoes.
#[derive(Default)]
struct Progress {
    stopped: bool,
    swapped: bool,
    /// The new daemon answered, so nothing may be undone.
    served: bool,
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
        Err(error) if progress.served => Err(error.context(
            "the new version is running but the upgrade is not recorded; rerun `liam upgrade` \
             to finish it",
        )),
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
        tracing::info!("upgrade step: swap the binaries");
        progress.swapped = true;
        swap::swap_in(&receipt.bin_dir, staged)?;
        tracing::info!("upgrade step: migrate the store");
        env.migrator.migrate()?;
    }
    // Recorded before the start, so that a run killed from here on never
    // restores over writes the new daemon took.
    journal::write(env.home, &Entry::Serving(latest.to_owned()))?;
    start_and_wait(env)?;
    progress.served = true;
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
    tracing::info!("upgrade step: wait for ready");
    let socket = env.home.join(LIAM_DIR).join(SOCKET_FILE);
    env.readiness
        .wait_ready(&socket, READY_TIMEOUT)
        .with_context(|| {
            format!(
                "the daemon did not answer within {} seconds",
                READY_TIMEOUT.as_secs()
            )
        })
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
        roll_back(env, bin_dir)
    } else {
        abort_before_swap(env, progress)
    };
    if let Err(problem) = swap::remove_staging(std::slice::from_ref(&staged.dir)) {
        say(
            env,
            &format!("could not remove the download folder: {problem:#}"),
        );
    }
    match undone {
        Ok(()) => error.context("the upgrade failed and the previous version is back"),
        Err(problem) => error.context(format!(
            "the upgrade failed and going back also failed ({problem:#}); the old binaries \
             are the .prev files in {} and the store snapshot is in {}",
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

/// Stops the job, puts the `.prev` binaries and the snapshot back and starts
/// the job, waiting until it is ready. Every part is tried even when an earlier
/// one fails; the snapshot is held unless all of them worked.
fn roll_back(env: &UpgradeEnv<'_>, bin_dir: &Path) -> anyhow::Result<()> {
    tracing::info!("rollback: stop, restore the binaries and the store, start");
    let snapshot = snapshot_dir(env.home);
    let mut problems = Vec::new();
    let mut attempt = |what: &str, result: anyhow::Result<()>| {
        if let Err(error) = result {
            problems.push(format!("{what}: {error:#}"));
        }
    };
    attempt(
        "record the restore",
        journal::write(env.home, &Entry::Restoring),
    );
    attempt("stop the job", env.service.stop());
    attempt(
        "restore the binaries",
        swap::restore_prev(bin_dir).map(|_| ()),
    );
    attempt("restore the store", restore_store(env, &snapshot));
    // Once a daemon is started again, a second restore could lose its writes.
    attempt("hold the snapshot", journal::write(env.home, &Entry::Held));
    attempt("start the job", start_and_wait(env));
    anyhow::ensure!(problems.is_empty(), "{}", problems.join("; "));
    discard_snapshot(env)
}

fn restore_store(env: &UpgradeEnv<'_>, snapshot: &Path) -> anyhow::Result<()> {
    if !snapshot.exists() {
        return Ok(());
    }
    let database = env.store.database_path()?;
    let _lock = env.locker.lock(&database)?;
    env.store.restore(snapshot)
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
    let migrated = migrate_or_restore(env, &database);
    // The job comes back even when the migration failed.
    let started = start_and_wait(env);
    migrated?;
    started?;
    Ok(Outcome::Migrated)
}

/// Migrates the store with a snapshot taken first, and puts the snapshot back
/// when the migration fails.
fn migrate_or_restore(env: &UpgradeEnv<'_>, database: &Path) -> anyhow::Result<()> {
    let snapshot = snapshot_dir(env.home);
    let migrated = {
        let _lock = env.locker.lock(database)?;
        take_snapshot(env)?;
        tracing::info!("upgrade step: migrate the store");
        env.migrator.migrate()
    };
    let Err(error) = migrated else {
        return discard_snapshot(env);
    };
    tracing::warn!(error = %format!("{error:#}"), "migration failed, restoring the store");
    let restored = journal::write(env.home, &Entry::Restoring)
        .and_then(|()| restore_store(env, &snapshot))
        .and_then(|()| discard_snapshot(env));
    let restored = restored.map_err(|problem| match journal::write(env.home, &Entry::Held) {
        Ok(()) => problem,
        Err(unrecorded) => problem.context(format!("{unrecorded:#}")),
    });
    Err(match restored {
        Ok(()) => error.context("the migration failed and the store was restored"),
        Err(problem) => error.context(format!(
            "the migration failed and restoring the store also failed ({problem:#}); the store \
             snapshot is in {}",
            snapshot.display()
        )),
    })
}

/// Replaces a disposable older snapshot with a fresh one, and sets aside one
/// that is still needed. The older one stays until the new one is whole. The
/// caller holds the store lock.
fn take_snapshot(env: &UpgradeEnv<'_>) -> anyhow::Result<()> {
    tracing::info!("upgrade step: snapshot the store");
    let snapshot = snapshot_dir(env.home);
    let partial = env.home.join(LIAM_DIR).join(SNAPSHOT_PARTIAL_DIR);
    remove_dir_if_present(&partial)?;
    env.store.snapshot(&partial)?;
    if journal::read(env.home)?.is_some() {
        set_snapshot_aside(env, &snapshot)?;
        journal::clear(env.home)?;
    }
    remove_dir_if_present(&snapshot)?;
    std::fs::rename(&partial, &snapshot)
        .with_context(|| format!("could not move the snapshot to {}", snapshot.display()))
}

fn set_snapshot_aside(env: &UpgradeEnv<'_>, snapshot: &Path) -> anyhow::Result<()> {
    if !snapshot.exists() {
        return Ok(());
    }
    let stamp = SystemTime::now().duration_since(UNIX_EPOCH)?.as_millis();
    let kept = snapshot.with_file_name(format!("{SNAPSHOT_KEPT_PREFIX}{stamp}"));
    std::fs::rename(snapshot, &kept)
        .with_context(|| format!("could not set aside {}", snapshot.display()))?;
    say(
        env,
        &format!("an earlier store snapshot is kept in {}", kept.display()),
    );
    Ok(())
}

/// Removes a snapshot that nothing needs any more, and its journal entry.
fn discard_snapshot(env: &UpgradeEnv<'_>) -> anyhow::Result<()> {
    remove_dir_if_present(&snapshot_dir(env.home))?;
    journal::clear(env.home)
}

fn snapshot_dir(home: &Path) -> PathBuf {
    home.join(LIAM_DIR).join(SNAPSHOT_DIR)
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
mod tests;
