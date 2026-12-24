// SPDX-License-Identifier: Apache-2.0
//! Ending an unfinished run whose snapshot a delete is about to remove. The
//! snapshot holds the deleted rows, so it cannot stay, and without it the run
//! could not be rolled back.

use std::path::Path;

use super::rollback::ROLLBACK_PENDING;
use super::{manifest_path_for, probe_set_path_for, remove_if_present, RunManifest, RunOutcome};

fn unfinished(database_path: &Path) -> anyhow::Result<Option<RunManifest>> {
    Ok(RunManifest::load(&manifest_path_for(database_path))?.filter(|run| run.outcome.is_none()))
}

/// Whether a rollback was begun and not finished. Its log marker may already
/// cancel writes the database still holds, so only the snapshot can make the
/// two agree.
pub fn rollback_is_pending(database_path: &Path) -> anyhow::Result<bool> {
    Ok(unfinished(database_path)?.is_some_and(|run| run.is_complete(ROLLBACK_PENDING)))
}

/// Ends an unfinished run where it stopped and returns its id. The writes of
/// its finished steps stay, as a committed run's do, and the next run starts
/// from a snapshot of its own. The dedup cursor is left alone, so that run
/// looks again at what this one did not finish.
pub fn end_unfinished_run(database_path: &Path) -> anyhow::Result<Option<String>> {
    let Some(mut run) = unfinished(database_path)? else {
        return Ok(None);
    };
    anyhow::ensure!(
        !run.is_complete(ROLLBACK_PENDING),
        "consolidation run {} is being rolled back and cannot be ended early",
        run.run_id
    );
    run.outcome = Some(RunOutcome::Committed);
    run.snapshot_meta_path = None;
    run.snapshot_database_path = None;
    run.save(&manifest_path_for(database_path))?;
    remove_if_present(&probe_set_path_for(database_path));
    Ok(Some(run.run_id))
}
