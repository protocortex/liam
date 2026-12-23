// SPDX-License-Identifier: Apache-2.0
//! What happens to an upgrade that did not end: the next `liam upgrade` or
//! `liam setup` recovers it, and a daemon that starts first records that it did.

use std::path::Path;

use super::journal::{self, Entry, HeldReason, RollbackStep};
use super::rollback;
use super::swap::{self, Leftovers};
use super::{
    discard_snapshot, partial_snapshot_dir, remove_dir_if_present, roll_back, say, settle_failure,
    snapshot_dir, start_and_wait, UpgradeEnv,
};
use crate::receipt::{self, InstallMethod, Receipt};

/// Where the owner finds the steps to go back by hand.
pub(super) const MANUAL_RECOVERY: &str =
    "\"Go back by hand\" in https://github.com/protocortex/liam/blob/main/docs/operations/upgrading.md";

/// Where the owner finds how to use the copy that a rollback saved.
pub(super) const SAVED_COPY_RECOVERY: &str = "\"The saved copy of a failed upgrade\" in \
    https://github.com/protocortex/liam/blob/main/docs/operations/upgrading.md";

/// Where the owner finds how to cancel a delete job a second time.
pub(super) const CANCELLED_DELETE_RECOVERY: &str = "\"A cancelled delete after a rollback\" in \
    https://github.com/protocortex/liam/blob/main/docs/operations/upgrading.md";

/// What `recover_interrupted_upgrade` found.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Recovery {
    Nothing,
    /// No daemon ran after the snapshot, so the old binaries and store are back.
    RolledBack,
    /// The upgrade had finished; its leftovers are removed.
    CleanedUp,
    /// A daemon may have served, so the store was kept and the snapshot held.
    Finished,
    /// The snapshot is left for the owner.
    Kept,
}

/// Finds what a killed or failed upgrade left behind. Restores the snapshot with
/// its event log only while no daemon can have written since it was taken. The
/// caller holds the setup lock.
///
/// # Errors
///
/// Also fails, with [`super::UpgradeFailed`], when it finished a rollback or when
/// the new daemon is not ready.
pub fn recover_interrupted_upgrade(env: &UpgradeEnv<'_>) -> anyhow::Result<Recovery> {
    // Only ever a copy that was not finished or is no longer needed.
    remove_dir_if_present(&partial_snapshot_dir(env.home))?;
    rollback::remove_partial_copy(env.home)?;
    let receipt = receipt::read(env.home)?
        .receipt
        .filter(|receipt| receipt.method == InstallMethod::Script);
    let found = match &receipt {
        Some(receipt) if receipt.bin_dir.is_dir() => swap::leftovers(&receipt.bin_dir)?,
        _ => Leftovers::default(),
    };
    let recovery = recover(env, receipt.as_ref(), &found);
    // Only ever downloads that no later run uses, however the recovery went.
    let removed = swap::remove_staging(&found.staging);
    let recovery = recovery?;
    removed?;
    Ok(recovery)
}

fn recover(
    env: &UpgradeEnv<'_>,
    receipt: Option<&Receipt>,
    found: &Leftovers,
) -> anyhow::Result<Recovery> {
    Ok(match (current_entry(env.home)?, receipt) {
        (Some(Entry::RollingBack(step)), _) => {
            tracing::warn!(
                ?step,
                "recovery: the rollback did not finish, continuing it"
            );
            say(env, "a previous rollback did not finish, continuing it");
            return Err(rollback::resume(env, receipt, step));
        }
        (Some(Entry::Swapping | Entry::Restoring), _) => {
            tracing::warn!("recovery: the upgrade did not finish, rolling back");
            say(
                env,
                "a previous upgrade did not finish, restoring the old version",
            );
            roll_back(env, receipt.map(|receipt| &*receipt.bin_dir))?;
            Recovery::RolledBack
        }
        (Some(Entry::Serving(version)), _) => {
            finish_upgrade(env, receipt, version)?;
            Recovery::Finished
        }
        (Some(Entry::Held(reason)), _) => {
            keep_held_snapshot(env, receipt, reason)?;
            Recovery::Kept
        }
        // The receipt is written last, so another version there means the
        // upgrade did not end. Releases up to 0.2.0 kept no entry, so this may be
        // one of theirs whose daemon already served.
        (None, Some(receipt)) if found.prev && receipt.version != env.version => {
            finish_upgrade(env, Some(receipt), env.version.to_owned())?;
            Recovery::Finished
        }
        (None, Some(receipt)) if !found.is_empty() || snapshot_dir(env.home).exists() => {
            tracing::info!("recovery: removing the leftovers of an earlier upgrade");
            swap::remove_prev(&receipt.bin_dir)?;
            discard_snapshot(env)?;
            Recovery::CleanedUp
        }
        (None, _) => Recovery::Nothing,
    })
}

/// The journal entry, without one of a rollback that an old release moved past.
fn current_entry(home: &Path) -> anyhow::Result<Option<Entry>> {
    match journal::read(home)? {
        Some(Entry::RollingBack(step)) if rollback::is_outdated(home, &step) => {
            tracing::warn!(
                ?step,
                "an upgrade ran since this rollback, so it is dropped"
            );
            journal::clear(home)?;
            Ok(None)
        }
        entry => Ok(entry),
    }
}

/// Completes an upgrade whose daemon may already have taken writes. The store is
/// put back only when the daemon fails its readiness check, with its writes kept.
fn finish_upgrade(
    env: &UpgradeEnv<'_>,
    receipt: Option<&Receipt>,
    version: String,
) -> anyhow::Result<()> {
    tracing::warn!("recovery: a daemon may have served, finishing the upgrade");
    say(
        env,
        "a previous upgrade stopped after the daemon may have started, finishing it",
    );
    let half_swapped = match receipt {
        Some(receipt) => swap::is_half_done(&receipt.bin_dir)?,
        None => false,
    };
    let version = match receipt {
        Some(receipt) if half_swapped => receipt.version.clone(),
        _ => version,
    };
    journal::write(env.home, &Entry::Serving(version.clone()))?;
    // A loaded job cannot be started again, so it is stopped first.
    env.service.stop()?;
    if let Some(receipt) = receipt.filter(|_| half_swapped) {
        tracing::warn!("recovery: only one binary was swapped, putting the old one back");
        swap::restore_prev(&receipt.bin_dir)?;
    }
    if let Err(error) = start_and_wait(env) {
        return Err(rollback::after_failed_readiness(
            env, receipt, &version, &error,
        ));
    }
    if let Some(receipt) = receipt {
        tracing::info!("recovery: update the receipt");
        receipt::write(
            env.home,
            &Receipt {
                version,
                ..receipt.clone()
            },
        )?;
    }
    journal::write(env.home, &Entry::Held(HeldReason::NewerWrites))?;
    if let Some(receipt) = receipt {
        swap::remove_prev(&receipt.bin_dir)?;
    }
    say_snapshot_held(env, HeldReason::NewerWrites);
    settle_failure(env);
    Ok(())
}

/// Leaves the snapshot alone and says why it is there. The entry goes once the
/// owner has deleted the snapshot.
fn keep_held_snapshot(
    env: &UpgradeEnv<'_>,
    receipt: Option<&Receipt>,
    reason: HeldReason,
) -> anyhow::Result<()> {
    if let Some(receipt) = receipt.filter(|_| reason == HeldReason::NewerWrites) {
        swap::remove_prev(&receipt.bin_dir)?;
    }
    if !snapshot_dir(env.home).exists() {
        return journal::clear(env.home);
    }
    tracing::warn!(
        ?reason,
        "recovery: keeping the snapshot of an earlier upgrade"
    );
    say_snapshot_held(env, reason);
    Ok(())
}

fn say_snapshot_held(env: &UpgradeEnv<'_>, reason: HeldReason) {
    let snapshot = snapshot_dir(env.home);
    if snapshot.exists() {
        say(env, &held_message(&snapshot, reason));
    }
}

pub(super) fn held_message(snapshot: &Path, reason: HeldReason) -> String {
    let path = snapshot.display();
    match reason {
        HeldReason::NewerWrites => format!(
            "the store snapshot in {path} is from before the upgrade, and the store may hold \
             newer writes, so it was not put back. Delete it once `liam doctor` says the daemon \
             is ready and your memories are there"
        ),
        HeldReason::Restored => format!(
            "the store was put back from the snapshot in {path}, but the old daemon was not seen \
             ready after it. Delete it once `liam doctor` says the daemon is ready and your \
             memories are there"
        ),
        HeldReason::RestoreFailed => format!(
            "an earlier upgrade failed and the old version could not be put back. The snapshot in \
             {path} may be the only good copy of the store, so do not delete it before you have \
             checked the store. See {MANUAL_RECOVERY}"
        ),
        HeldReason::Unknown => format!(
            "the store snapshot in {path} is kept, and this version of liam cannot read why. Check \
             the store before you delete it. See {MANUAL_RECOVERY}"
        ),
    }
}

/// Settles what an unfinished upgrade left, for a process that is about to use
/// the store of the user's `HOME`. The caller holds the store lock.
///
/// # Errors
///
/// Fails when a restore is half finished or the state cannot be read or written.
/// The store must not be opened then.
pub fn before_store_use() -> anyhow::Result<()> {
    match std::env::var_os("HOME") {
        Some(home) => settle_pending_entry(Path::new(&home)),
        None => Ok(()),
    }
}

pub(super) fn settle_pending_entry(home: &Path) -> anyhow::Result<()> {
    match current_entry(home)? {
        Some(Entry::Swapping) => {
            tracing::warn!("an upgrade did not finish; its snapshot will not be put back");
            let version = env!("CARGO_PKG_VERSION").to_owned();
            journal::write(home, &Entry::Serving(version))
        }
        Some(
            Entry::Restoring
            | Entry::RollingBack(
                RollbackStep::RestoringDatabase(_)
                | RollbackStep::RestoringLog(_)
                | RollbackStep::ReplacingLog(_),
            ),
        ) => anyhow::bail!(
            "an upgrade stopped while it was putting the store back, so the store may be \
             incomplete; run `liam upgrade` to finish that first"
        ),
        Some(Entry::Serving(_) | Entry::Held(_) | Entry::RollingBack(_)) | None => Ok(()),
    }
}
