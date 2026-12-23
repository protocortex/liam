// SPDX-License-Identifier: Apache-2.0
//! Going back to the old version after the new daemon failed its readiness check.
//!
//! The new daemon may have taken writes, so the event log, which holds every one,
//! stays in place: only the database goes back, and the old daemon replays the
//! newer events into it. The log itself goes back only when the old daemon does
//! not start on it, and only after a copy of it was saved.
//!
//! The database goes back before the binaries. The new binaries know the journal
//! and the old ones may not, so none that ignores it runs before the database fits.

use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use anyhow::Context;

use super::failure::{self, Ending, Failure, UpgradeFailed};
use super::journal::{self, Entry, RollbackStep};
use super::swap;
use super::{remove_dir_if_present, snapshot_dir, sync_dir, wait_ready, UpgradeEnv, SNAPSHOT_DIR};
use crate::config::LIAM_DIR;
use crate::receipt::{self, InstallMethod, Receipt};

/// Starts the name of a folder that holds the store as a failed upgrade left it.
/// The time of the rollback, in milliseconds, follows.
const SAVED_PREFIX: &str = "upgrade-failed-";
/// Where a copy of the store is written before it is renamed to its kept name.
const SAVED_PARTIAL_DIR: &str = "upgrade-failed.partial";
/// Starts the name of the copy, inside a saved folder, that is taken right before
/// the event log goes back.
const BEFORE_OLD_LOG_PREFIX: &str = "before-old-log-";

/// How long the old daemon gets, which is longer than a normal start because it
/// replays the newer events, or runs reopened delete jobs, before it answers.
const OLD_DAEMON_READY_TIMEOUT: Duration = Duration::from_secs(120);

/// Rolls back to the old version, or keeps the new one where that is not safe,
/// and returns the report. `to` is the version whose daemon did not get ready.
pub(super) fn after_failed_readiness(
    env: &UpgradeEnv<'_>,
    receipt: Option<&Receipt>,
    to: &str,
    cause: &anyhow::Error,
) -> anyhow::Error {
    let from = receipt.map_or("the old version", |receipt| &receipt.version);
    let mut failure = Failure::new(from, to, format!("{cause:#}"));
    tracing::error!(cause = %failure.cause, "the new daemon did not become ready");
    let started = replaceable_binaries(receipt, to)
        .and_then(|bin_dir| save_current_store(env, &mut failure).map(|saved| (bin_dir, saved)));
    match started {
        Ok((bin_dir, saved)) => {
            let step = RollbackStep::RestoringDatabase(saved);
            run(env, bin_dir, failure, step)
        }
        Err(error) => keep_new_version(env, failure, &error),
    }
}

/// Continues a rollback that was killed at `step`.
pub(super) fn resume(
    env: &UpgradeEnv<'_>,
    receipt: Option<&Receipt>,
    step: RollbackStep,
) -> anyhow::Error {
    let recorded = failure::read(env.home).ok().flatten();
    let failure = recorded.unwrap_or_else(|| {
        let from = receipt.map_or("the old version", |receipt| &receipt.version);
        let mut failure = Failure::new(from, env.version, "not recorded".to_owned());
        failure.saved = Some(saved_dir(env.home, step.saved()).display().to_string());
        failure
    });
    match receipt {
        Some(receipt) => run(env, &receipt.bin_dir, failure, step),
        None => {
            let missing = anyhow::anyhow!(
                "the install receipt is missing, so the old binaries \
                 cannot be found; reinstall liam, then rerun `liam upgrade`"
            );
            report(env, failure, Some(missing))
        }
    }
}

/// Whether `step` was left by a rollback that a release without a journal has
/// since moved past with an upgrade of its own. Such a release takes its own
/// snapshot, while the one of the rollback lies in the saved folder.
pub(super) fn is_outdated(home: &Path, step: &RollbackStep) -> bool {
    let took_a_snapshot =
        saved_dir(home, step.saved()).join(SNAPSHOT_DIR).exists() && snapshot_dir(home).exists();
    let installed = receipt::read(home).ok().and_then(|read| read.receipt);
    let recorded = failure::read(home).ok().flatten();
    let finished_an_upgrade = matches!(
        (installed, recorded),
        (Some(receipt), Some(failure)) if receipt.version != failure.from
    );
    took_a_snapshot || finished_an_upgrade
}

/// Removes a copy that was not finished.
pub(super) fn remove_partial_copy(home: &Path) -> anyhow::Result<()> {
    remove_dir_if_present(&home.join(LIAM_DIR).join(SAVED_PARTIAL_DIR))
}

/// Leaves the new version in place and says why.
pub(super) fn keep_new_version(
    env: &UpgradeEnv<'_>,
    mut failure: Failure,
    why: &anyhow::Error,
) -> anyhow::Error {
    tracing::error!("not rolled back: {why:#}");
    failure.ending = Ending::NewVersionKept;
    let snapshot = snapshot_dir(env.home);
    failure.detail = Some(format!(
        "not rolled back, because {why:#}. The store from before the upgrade is in {}",
        snapshot.display()
    ));
    report(env, failure, None)
}

/// The folder of the old binaries, when liam may put them back.
fn replaceable_binaries<'a>(receipt: Option<&'a Receipt>, to: &str) -> anyhow::Result<&'a Path> {
    let receipt = receipt
        .filter(|receipt| receipt.method == InstallMethod::Script)
        .context("liam did not install these binaries, so it cannot replace them")?;
    anyhow::ensure!(
        receipt.version != to,
        "the daemon of {to} was ready once, so that upgrade had finished"
    );
    anyhow::ensure!(
        swap::holds_whole_prev(&receipt.bin_dir)?,
        "the old binaries are no longer both in {}",
        receipt.bin_dir.display()
    );
    Ok(&receipt.bin_dir)
}

/// Stops the job and saves the store as it is now. Returns the name of the saved
/// folder. Nothing was put back yet when this fails, so the job starts again.
fn save_current_store(env: &UpgradeEnv<'_>, failure: &mut Failure) -> anyhow::Result<String> {
    env.store.check_rollback(&snapshot_dir(env.home))?;
    let saved = stop_and_save(env, failure);
    if saved.is_err() {
        start_again(env);
    }
    saved
}

fn stop_and_save(env: &UpgradeEnv<'_>, failure: &mut Failure) -> anyhow::Result<String> {
    tracing::info!("rollback step: save a copy of the current store");
    env.service.stop()?;
    let _lock = env.locker.lock(&env.store.database_path()?)?;
    let name = format!("{SAVED_PREFIX}{}", now_millis()?);
    let saved = saved_dir(env.home, &name);
    save_to(env, &saved)?;
    failure.saved = Some(saved.display().to_string());
    // The record comes first, so a run killed in between still reads as failed.
    failure::write(env.home, failure)?;
    let step = RollbackStep::RestoringDatabase(name.clone());
    journal::write(env.home, &Entry::RollingBack(step))?;
    Ok(name)
}

/// Copies the store to `target`, which gets its name only once the copy is whole.
fn save_to(env: &UpgradeEnv<'_>, target: &Path) -> anyhow::Result<()> {
    remove_partial_copy(env.home)?;
    let partial = env.home.join(LIAM_DIR).join(SAVED_PARTIAL_DIR);
    let saved = env.store.save_current(&partial).and_then(|()| {
        std::fs::rename(&partial, target)
            .and_then(|()| sync_dir(target.parent().unwrap_or(env.home)))
            .with_context(|| format!("could not move the copy to {}", target.display()))
    });
    if saved.is_err() {
        if let Err(problem) = remove_partial_copy(env.home) {
            tracing::warn!("{problem:#}");
        }
    }
    saved.context("could not save a copy of the current store")
}

/// Runs every step from `step` on. An error leaves the journal at the step that
/// failed, so the next `liam upgrade` runs it again.
fn run(
    env: &UpgradeEnv<'_>,
    bin_dir: &Path,
    mut failure: Failure,
    step: RollbackStep,
) -> anyhow::Error {
    let mut next = Some(step);
    while let Some(step) = next {
        tracing::info!(?step, "rollback step");
        let done = match step {
            RollbackStep::RestoringDatabase(saved) => restore_database(env, saved).map(Some),
            RollbackStep::TryingNewerLog(saved) => try_newer_log(env, bin_dir, saved, &mut failure),
            RollbackStep::RestoringLog(saved) => save_newer_log(env, saved).map(Some),
            RollbackStep::ReplacingLog(saved) => {
                restore_old_log(env, saved, &mut failure).map(Some)
            }
            RollbackStep::TryingOldLog(_) => try_old_log(env, &mut failure).map(|()| None),
        };
        next = match done {
            Ok(next) => next,
            Err(error) => return report(env, failure, Some(error)),
        };
    }
    report(env, failure, None)
}

/// Puts the database back and leaves the event log alone, then moves the snapshot
/// into the saved folder, where an old release that knows no journal cannot take it
/// for a leftover.
fn restore_database(env: &UpgradeEnv<'_>, saved: String) -> anyhow::Result<RollbackStep> {
    env.service.stop()?;
    let _lock = env.locker.lock(&env.store.database_path()?)?;
    let folder = saved_dir(env.home, &saved);
    let kept = folder.join(SNAPSHOT_DIR);
    let snapshot = snapshot_dir(env.home);
    if !kept.exists() {
        env.store.restore_database(&snapshot)?;
        std::fs::rename(&snapshot, &kept)
            .and_then(|()| sync_dir(&folder))
            .and_then(|()| sync_dir(&env.home.join(LIAM_DIR)))
            .with_context(|| format!("could not move the snapshot to {}", kept.display()))?;
    }
    advance(env, RollbackStep::TryingNewerLog(saved))
}

/// Puts the old binaries back and starts the old daemon on the newer event log.
/// Returns the next step when it does not get ready there.
fn try_newer_log(
    env: &UpgradeEnv<'_>,
    bin_dir: &Path,
    saved: String,
    failure: &mut Failure,
) -> anyhow::Result<Option<RollbackStep>> {
    env.service.stop()?;
    swap::restore_prev(bin_dir)?;
    // A job that cannot even start says nothing about the log.
    env.service.start()?;
    let Err(error) = wait_ready(env, OLD_DAEMON_READY_TIMEOUT) else {
        failure.ending = Ending::RolledBack;
        failure.detail = None;
        failure.refused = count_refused(env, &saved);
        return Ok(None);
    };
    tracing::error!("the old daemon did not become ready on the newer event log: {error:#}");
    failure.detail = Some(format!(
        "{} did not become ready on the newer event log: {error:#}",
        failure.from
    ));
    failure::write(env.home, failure)?;
    advance(env, RollbackStep::RestoringLog(saved)).map(Some)
}

/// Saves the log again before it is replaced, since the old daemon may have added
/// to it. Nothing is replaced here, so a failure can go back to the newer log.
fn save_newer_log(env: &UpgradeEnv<'_>, saved: String) -> anyhow::Result<RollbackStep> {
    env.service.stop()?;
    let lock = env.locker.lock(&env.store.database_path()?)?;
    let folder = saved_dir(env.home, &saved);
    let copy = folder.join(format!("{BEFORE_OLD_LOG_PREFIX}{}", now_millis()?));
    let ready = env
        .store
        .check_rollback(&folder.join(SNAPSHOT_DIR))
        .and_then(|()| save_to(env, &copy));
    if let Err(error) = ready {
        // Nothing was replaced, and the daemon refuses to start on this step.
        advance(env, RollbackStep::TryingNewerLog(saved))?;
        drop(lock);
        start_again(env);
        return Err(error);
    }
    advance(env, RollbackStep::ReplacingLog(saved))
}

/// Puts the database and the event log back as the snapshot holds them. The old log
/// may be in place once this began, so a failure stays at this step.
fn restore_old_log(
    env: &UpgradeEnv<'_>,
    saved: String,
    failure: &mut Failure,
) -> anyhow::Result<RollbackStep> {
    env.service.stop()?;
    let _lock = env.locker.lock(&env.store.database_path()?)?;
    let snapshot = saved_dir(env.home, &saved).join(SNAPSHOT_DIR);
    // Before the log, so no failure in between leaves deleted data back unnoticed.
    let undone = env
        .store
        .undone_deletes(&snapshot)
        .context("could not find the delete jobs that the old event log undoes")?;
    tracing::info!(?undone, "delete jobs undone by the old event log");
    // Named before they move, since a job that moved may not be found again.
    failure.add_undone(undone);
    failure::write(env.home, failure)?;
    env.store
        .reopen_deletes(&snapshot)
        .context("could not reopen the delete jobs that the old event log undoes")?;
    env.store.restore(&snapshot)?;
    advance(env, RollbackStep::TryingOldLog(saved))
}

fn try_old_log(env: &UpgradeEnv<'_>, failure: &mut Failure) -> anyhow::Result<()> {
    env.service.stop()?;
    failure.ending = match start_on_old_log(env) {
        Ok(()) => Ending::RolledBackToOldLog,
        Err(error) => {
            failure.detail = Some(format!(
                "{} did not become ready on either event log: {error:#}",
                failure.from
            ));
            Ending::OldDaemonNotReady
        }
    };
    Ok(())
}

fn start_on_old_log(env: &UpgradeEnv<'_>) -> anyhow::Result<()> {
    env.service.start()?;
    wait_ready(env, OLD_DAEMON_READY_TIMEOUT)
}

fn advance(env: &UpgradeEnv<'_>, step: RollbackStep) -> anyhow::Result<RollbackStep> {
    journal::write(env.home, &Entry::RollingBack(step.clone()))?;
    Ok(step)
}

/// Records how it ended and returns the report. The journal entry goes only after
/// the record, and only when the rollback ended. `stopped_by` ends it part way.
fn report(
    env: &UpgradeEnv<'_>,
    mut failure: Failure,
    stopped_by: Option<anyhow::Error>,
) -> anyhow::Error {
    if let Some(error) = &stopped_by {
        failure.ending = Ending::Unfinished;
        failure.detail = Some(format!("stopped, because {error:#}"));
    }
    let rolled_back = !matches!(failure.ending, Ending::Unfinished | Ending::NewVersionKept);
    let recorded = failure::write(env.home, &mut failure).and_then(|()| {
        if rolled_back {
            journal::clear(env.home)?;
        }
        Ok(())
    });
    if let Err(error) = recorded {
        tracing::error!("the end of the failed upgrade could not be recorded: {error:#}");
    }
    tracing::error!("{}", failure.summary());
    UpgradeFailed::new(&failure).into()
}

/// The events the old daemon refused since the rollback began.
fn count_refused(env: &UpgradeEnv<'_>, saved: &str) -> Option<u64> {
    let since = saved.strip_prefix(SAVED_PREFIX)?.parse().ok()?;
    match env.store.refused_since(since) {
        Ok(refused) => Some(refused),
        Err(error) => {
            tracing::warn!("could not count the events the old daemon refused: {error:#}");
            None
        }
    }
}

fn start_again(env: &UpgradeEnv<'_>) {
    if let Err(error) = env.service.start() {
        tracing::error!("could not start the job again: {error:#}");
    }
}

fn saved_dir(home: &Path, name: &str) -> PathBuf {
    home.join(LIAM_DIR).join(name)
}

fn now_millis() -> anyhow::Result<i64> {
    let now = SystemTime::now().duration_since(UNIX_EPOCH)?.as_millis();
    i64::try_from(now).context("the clock is out of range")
}
