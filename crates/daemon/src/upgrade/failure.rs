// SPDX-License-Identifier: Apache-2.0
//! The record of an upgrade whose new daemon never got ready. It stays on disk
//! until the owner has dealt with it, so `liam doctor` and `liamd` can report it.

use std::io::ErrorKind;
use std::path::{Path, PathBuf};

use anyhow::Context;
use liam_log::wal::{write_atomically, OsFileOps};
use serde::{Deserialize, Serialize};

use super::recovery::{CANCELLED_DELETE_RECOVERY, MANUAL_RECOVERY, SAVED_COPY_RECOVERY};
use crate::config::LIAM_DIR;
use crate::delete_job::UndoneJobs;

const FAILURE_FILE: &str = "upgrade-failed.toml";
/// Clears the record, run by the owner.
const CLEAR_COMMAND: &str = "liam upgrade --clear-failure";
const HEADLINE: &str = "UPGRADE FAILED: the new daemon did not become ready.";

/// How a failed upgrade ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub(super) enum Ending {
    /// The new version is still installed.
    NewVersionKept,
    /// The rollback stopped part way.
    Unfinished,
    /// The old daemon is ready on the event log that the new one wrote to.
    RolledBack,
    /// The old daemon is ready only on the event log from before the upgrade.
    RolledBackToOldLog,
    /// The old version is back, and its daemon is not ready on either log.
    OldDaemonNotReady,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub(super) struct Failure {
    pub from: String,
    pub to: String,
    pub cause: String,
    pub ending: Ending,
    /// Why the rollback did not go further.
    pub detail: Option<String>,
    /// The folder that holds the store as the new version left it.
    pub saved: Option<String>,
    /// How many events the old daemon refused, or `None` when that is not known.
    pub refused: Option<u64>,
    /// Saved copies of earlier failures that may hold memories found nowhere else.
    #[serde(default)]
    pub earlier_saved: Vec<String>,
    /// The delete jobs whose data the old event log brought back, by id only.
    #[serde(default)]
    pub reopened_deletes: Vec<String>,
    /// The cancelled delete jobs whose cancel the old event log undid.
    #[serde(default)]
    pub cancel_again: Vec<String>,
    /// The cancelled delete jobs whose cancel the old event log may have undone.
    #[serde(default)]
    pub maybe_locked: Vec<String>,
}

impl Failure {
    pub(super) fn new(from: &str, to: &str, cause: String) -> Self {
        Self {
            from: from.to_owned(),
            to: to.to_owned(),
            cause,
            ending: Ending::Unfinished,
            detail: None,
            saved: None,
            refused: None,
            earlier_saved: Vec::new(),
            reopened_deletes: Vec::new(),
            cancel_again: Vec::new(),
            maybe_locked: Vec::new(),
        }
    }

    /// Adds the jobs not named yet. A run killed after it named some keeps those.
    pub(super) fn add_undone(&mut self, undone: UndoneJobs) {
        let lists = [
            (&mut self.reopened_deletes, undone.reopened),
            (&mut self.cancel_again, undone.cancel_again),
            (&mut self.maybe_locked, undone.maybe_locked),
        ];
        for (named, ids) in lists {
            for id in ids {
                if !named.contains(&id) {
                    named.push(id);
                }
            }
        }
    }

    /// Whether the saved copies may hold memories that the store does not.
    fn may_hold_missing_memories(&self) -> bool {
        !self.earlier_saved.is_empty()
            || match self.ending {
                Ending::NewVersionKept | Ending::Unfinished => false,
                Ending::RolledBack => self.refused != Some(0),
                Ending::RolledBackToOldLog | Ending::OldDaemonNotReady => true,
            }
    }

    /// The failure on one line, for a log.
    pub(super) fn summary(&self) -> String {
        format!("{} Cause: {}", self.headline(), one_line(&self.cause))
    }

    fn headline(&self) -> String {
        let Self { from, to, .. } = self;
        let ending = match self.ending {
            Ending::NewVersionKept => format!("liam {to} is still installed."),
            Ending::Unfinished => format!("The rollback to {from} did not finish."),
            Ending::RolledBack => format!("Rolled back to {from}."),
            Ending::RolledBackToOldLog => {
                format!("Rolled back to {from}, without the memories written after the upgrade.")
            }
            Ending::OldDaemonNotReady => {
                format!("Rolled back to {from}, but its daemon did not become ready either.")
            }
        };
        format!("{HEADLINE} {ending}")
    }

    fn newer_memories(&self) -> String {
        let Self { from, to, .. } = self;
        match (self.ending, self.refused) {
            (Ending::NewVersionKept, _) => "untouched, they are in the store.".to_owned(),
            (Ending::Unfinished, _) => {
                "kept in the event log or in the saved copy. Do not delete either.".to_owned()
            }
            (Ending::RolledBack, Some(0)) => {
                format!("kept. {from} replayed what {to} wrote from the event log.")
            }
            (Ending::RolledBack, Some(refused)) => format!(
                "{from} could not apply {refused} of the events that {to} wrote. Those are only \
                 in the saved copy. The rest were replayed from the event log."
            ),
            (Ending::RolledBack, None) => format!(
                "kept in the event log. liam could not check that {from} applied all of them."
            ),
            (Ending::RolledBackToOldLog | Ending::OldDaemonNotReady, _) => format!(
                "NOT in the store. {from} did not start on the newer event log, so the one from \
                 before the upgrade is back. What {to} wrote is only in the saved copy."
            ),
        }
    }

    fn next_steps(&self) -> Vec<String> {
        let mut steps = vec![
            "Run `liam doctor`, and look for the cause in ~/.liam/logs/liamd.log and \
             ~/.liam/logs/liamd.boot.log."
                .to_owned(),
        ];
        match self.ending {
            Ending::NewVersionKept => {
                steps.push("Fix the cause, then rerun `liam upgrade` to finish.".to_owned());
                steps.push(
                    "If the release itself cannot start, install a newer one: rerun install.sh \
                     with the same --prefix, or use Homebrew if that installed liam."
                        .to_owned(),
                );
                steps.push(format!("To go back instead, see {MANUAL_RECOVERY}."));
            }
            Ending::Unfinished => {
                steps.push("Rerun `liam upgrade` to finish the rollback.".to_owned());
            }
            Ending::RolledBack | Ending::RolledBackToOldLog | Ending::OldDaemonNotReady => {
                steps.push(format!(
                    "Do not upgrade to {} again. Wait for a newer release.",
                    self.to
                ));
            }
        }
        if self.may_hold_missing_memories() {
            steps.push(format!(
                "Keep the saved copy. To use it, see {SAVED_COPY_RECOVERY}."
            ));
        }
        if !self.reopened_deletes.is_empty() {
            steps.push(
                "Run `liamd delete --status`, and check that each delete job above is Done, or \
                 that nothing matched its target. For any other, stop the daemon and run its \
                 command."
                    .to_owned(),
            );
        }
        steps.push(format!("Once it is resolved, run `{CLEAR_COMMAND}`."));
        steps
    }

    /// The whole report, one short line for each thing the owner needs.
    pub(super) fn report(&self) -> String {
        let mut lines = vec![self.headline(), format!("Cause: {}", one_line(&self.cause))];
        if let Some(detail) = &self.detail {
            lines.push(format!("Rollback: {}", one_line(detail)));
        }
        lines.push(format!("Newer memories: {}", self.newer_memories()));
        if !self.reopened_deletes.is_empty() {
            lines.push(format!(
                "DELETED DATA: the old event log may hold data that these delete jobs removed. The \
                 daemon of {} runs them again before it serves. To run one by hand:",
                self.from
            ));
            let commands = self.reopened_deletes.iter();
            lines.extend(commands.map(|id| format!("  liamd delete --resume {id}")));
        }
        if !self.cancel_again.is_empty() {
            lines.push(
                "CANCELLED DELETES: the old event log is from before these delete jobs were \
                 cancelled. The daemon does not start until you stop it and cancel each again:"
                    .to_owned(),
            );
            let commands = self.cancel_again.iter();
            lines.extend(commands.map(|id| format!("  liamd delete --cancel {id}")));
        }
        if !self.maybe_locked.is_empty() {
            lines.push(format!(
                "CANCELLED DELETES: the old event log may be from before these delete jobs were \
                 cancelled, which locks their subjects against new memories: {}. If one is \
                 locked, see {CANCELLED_DELETE_RECOVERY}.",
                self.maybe_locked.join(", ")
            ));
        }
        if let Some(saved) = &self.saved {
            lines.push(format!("Saved copy: {saved}"));
        }
        for earlier in &self.earlier_saved {
            lines.push(format!("Saved copy of an earlier failure: {earlier}"));
        }
        lines.push("Next steps:".to_owned());
        lines.extend(self.next_steps().iter().map(|step| format!("  - {step}")));
        lines.join("\n")
    }
}

fn one_line(text: &str) -> String {
    text.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// An upgrade whose new daemon never got ready. Its text is the whole report.
#[derive(Debug)]
pub struct UpgradeFailed {
    report: String,
    /// Whether the binaries may no longer be the ones this process runs from.
    pub binaries_changed: bool,
}

impl UpgradeFailed {
    pub(super) fn new(failure: &Failure) -> Self {
        Self {
            report: failure.report(),
            binaries_changed: failure.ending != Ending::NewVersionKept,
        }
    }

    #[cfg(test)]
    pub(crate) fn for_test(binaries_changed: bool) -> Self {
        Self {
            report: HEADLINE.to_owned(),
            binaries_changed,
        }
    }
}

impl std::fmt::Display for UpgradeFailed {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.report)
    }
}

impl std::error::Error for UpgradeFailed {}

fn path(home: &Path) -> PathBuf {
    home.join(LIAM_DIR).join(FAILURE_FILE)
}

pub(super) fn read(home: &Path) -> anyhow::Result<Option<Failure>> {
    let path = path(home);
    let text = match std::fs::read_to_string(&path) {
        Ok(text) => text,
        Err(error) if error.kind() == ErrorKind::NotFound => return Ok(None),
        Err(error) => {
            return Err(error).with_context(|| format!("could not read {}", path.display()))
        }
    };
    toml::from_str(&text).map(Some).with_context(|| {
        format!(
            "{} says that an upgrade failed, but it cannot be read. Check `liam doctor`, then run \
             `{CLEAR_COMMAND}`",
            path.display()
        )
    })
}

/// Records `failure`, naming the saved copies of an earlier one that still matter.
pub(super) fn write(home: &Path, failure: &mut Failure) -> anyhow::Result<()> {
    if let Ok(Some(earlier)) = read(home) {
        let still_matter = earlier
            .may_hold_missing_memories()
            .then_some(earlier.saved)
            .flatten()
            .into_iter()
            .chain(earlier.earlier_saved);
        for saved in still_matter {
            if failure.saved.as_ref() != Some(&saved) && !failure.earlier_saved.contains(&saved) {
                failure.earlier_saved.push(saved);
            }
        }
    }
    let path = path(home);
    let text = toml::to_string(failure).context("could not serialize the upgrade failure")?;
    write_atomically(&path, text.as_bytes(), &mut OsFileOps)
        .with_context(|| format!("could not write {}", path.display()))
}

pub(super) fn clear(home: &Path) -> anyhow::Result<()> {
    let path = path(home);
    match std::fs::remove_file(&path) {
        Err(error) if error.kind() != ErrorKind::NotFound => {
            Err(error).with_context(|| format!("could not remove {}", path.display()))
        }
        _ => Ok(()),
    }
}

/// Forgets a failure that a finished upgrade has resolved. Returns whether one is
/// left because its saved copy may hold memories that the store does not.
pub(super) fn settle_after_success(home: &Path) -> anyhow::Result<bool> {
    match read(home)? {
        Some(failure) if failure.may_hold_missing_memories() => Ok(true),
        _ => clear(home).map(|()| false),
    }
}

/// The report on an upgrade that failed and is not resolved yet, if any. A record
/// that cannot be read counts as one.
pub fn unresolved_failure(home: &Path) -> Option<String> {
    match read(home) {
        Ok(failure) => failure.map(|failure| failure.report()),
        Err(error) => Some(format!("{error:#}")),
    }
}

/// Logs an error when an upgrade failed and is not resolved yet.
pub fn log_unresolved_failure(home: &Path) {
    match read(home) {
        Ok(None) => {}
        Ok(Some(failure)) => tracing::error!(
            saved_copy = failure.saved.as_deref().unwrap_or("none"),
            "{} Run `liam doctor` for the next steps.",
            failure.summary()
        ),
        Err(error) => tracing::error!("{error:#}"),
    }
}
