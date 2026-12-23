// SPDX-License-Identifier: Apache-2.0
//! What the store snapshot is still needed for, kept beside it so that a run
//! that is killed leaves the answer behind.

use std::fs::File;
use std::io::{ErrorKind, Write};
use std::path::{Path, PathBuf};

use anyhow::Context;

use crate::config::LIAM_DIR;

const JOURNAL_FILE: &str = "upgrade-state";
const JOURNAL_TEMP_FILE: &str = "upgrade-state.tmp";
const SERVING_PREFIX: &str = "serving ";
const SWAPPING: &str = "swapping";
const RESTORING: &str = "restoring";
const HELD_NEWER_WRITES: &str = "held newer-writes";
const HELD_RESTORED: &str = "held restored";
const HELD_RESTORE_FAILED: &str = "held restore-failed";
const HELD_UNKNOWN: &str = "held";
const ROLLBACK_PREFIX: &str = "rollback ";
const RESTORING_DATABASE: &str = "restoring-database";
const TRYING_NEWER_LOG: &str = "trying-newer-log";
const RESTORING_LOG: &str = "restoring-log";
const REPLACING_LOG: &str = "replacing-log";
const TRYING_OLD_LOG: &str = "trying-old-log";

#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) enum Entry {
    /// The binaries are being swapped and the store migrated. No daemon has run
    /// since the snapshot, so it can go back.
    Swapping,
    /// A daemon of this version may have served, so the store must not go back.
    Serving(String),
    /// A restore began and has not finished. No daemon starts on the store
    /// meanwhile, so it is safe to run again.
    Restoring,
    /// The new daemon failed its readiness check and the old version is going back.
    RollingBack(RollbackStep),
    /// The snapshot is kept for the owner and is never restored or deleted here.
    Held(HeldReason),
}

/// The step of a rollback to run next. Each can run again after a kill, and holds
/// the name of the folder under `~/.liam` that has the saved copy of the store.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) enum RollbackStep {
    /// The copy is saved. The database goes back, and the event log stays.
    RestoringDatabase(String),
    /// The database fits the old binaries, which go back and start.
    TryingNewerLog(String),
    /// The old daemon did not start on the newer log, which is saved again before
    /// the old one goes back. Nothing is replaced yet.
    RestoringLog(String),
    /// The log may already be the old one, so it no longer counts as the newer log.
    ReplacingLog(String),
    TryingOldLog(String),
}

impl RollbackStep {
    pub(super) fn saved(&self) -> &str {
        self.parts().1
    }

    fn parts(&self) -> (&'static str, &str) {
        match self {
            Self::RestoringDatabase(saved) => (RESTORING_DATABASE, saved),
            Self::TryingNewerLog(saved) => (TRYING_NEWER_LOG, saved),
            Self::RestoringLog(saved) => (RESTORING_LOG, saved),
            Self::ReplacingLog(saved) => (REPLACING_LOG, saved),
            Self::TryingOldLog(saved) => (TRYING_OLD_LOG, saved),
        }
    }

    fn parse(text: &str) -> Option<Self> {
        let (step, saved) = text.split_once(' ')?;
        // It is joined to a path, so only a plain name will do.
        let plain = !saved.is_empty() && !saved.contains(['/', '.']);
        let saved = plain.then(|| saved.to_owned())?;
        match step {
            RESTORING_DATABASE => Some(Self::RestoringDatabase(saved)),
            TRYING_NEWER_LOG => Some(Self::TryingNewerLog(saved)),
            RESTORING_LOG => Some(Self::RestoringLog(saved)),
            REPLACING_LOG => Some(Self::ReplacingLog(saved)),
            TRYING_OLD_LOG => Some(Self::TryingOldLog(saved)),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum HeldReason {
    /// The store may hold writes that the snapshot does not.
    NewerWrites,
    /// The snapshot went back, and the old daemon has not answered since.
    Restored,
    /// Putting the old version back failed.
    RestoreFailed,
    /// The entry was not understood.
    Unknown,
}

fn path(home: &Path) -> PathBuf {
    home.join(LIAM_DIR).join(JOURNAL_FILE)
}

pub(super) fn read(home: &Path) -> anyhow::Result<Option<Entry>> {
    let path = path(home);
    let text = match std::fs::read(&path) {
        Ok(bytes) => String::from_utf8_lossy(&bytes).into_owned(),
        Err(error) if error.kind() == ErrorKind::NotFound => return Ok(None),
        Err(error) => {
            return Err(error).with_context(|| format!("could not read {}", path.display()))
        }
    };
    if let Some(version) = text.strip_prefix(SERVING_PREFIX) {
        return Ok(Some(Entry::Serving(version.to_owned())));
    }
    if let Some(step) = text
        .strip_prefix(ROLLBACK_PREFIX)
        .and_then(RollbackStep::parse)
    {
        return Ok(Some(Entry::RollingBack(step)));
    }
    Ok(Some(match text.as_str() {
        SWAPPING => Entry::Swapping,
        RESTORING => Entry::Restoring,
        HELD_NEWER_WRITES => Entry::Held(HeldReason::NewerWrites),
        HELD_RESTORED => Entry::Held(HeldReason::Restored),
        HELD_RESTORE_FAILED => Entry::Held(HeldReason::RestoreFailed),
        // Text that is not understood keeps the snapshot.
        _ => Entry::Held(HeldReason::Unknown),
    }))
}

/// Replaces the entry in one step, synced to disk before it returns.
pub(super) fn write(home: &Path, entry: &Entry) -> anyhow::Result<()> {
    let path = path(home);
    let text = match entry {
        Entry::Serving(version) => format!("{SERVING_PREFIX}{version}"),
        Entry::RollingBack(step) => {
            let (name, saved) = step.parts();
            format!("{ROLLBACK_PREFIX}{name} {saved}")
        }
        Entry::Swapping => SWAPPING.to_owned(),
        Entry::Restoring => RESTORING.to_owned(),
        Entry::Held(HeldReason::NewerWrites) => HELD_NEWER_WRITES.to_owned(),
        Entry::Held(HeldReason::Restored) => HELD_RESTORED.to_owned(),
        Entry::Held(HeldReason::RestoreFailed) => HELD_RESTORE_FAILED.to_owned(),
        Entry::Held(HeldReason::Unknown) => HELD_UNKNOWN.to_owned(),
    };
    let dir = home.join(LIAM_DIR);
    let temp = dir.join(JOURNAL_TEMP_FILE);
    std::fs::create_dir_all(&dir)
        .and_then(|()| File::create(&temp))
        .and_then(|mut file| {
            file.write_all(text.as_bytes())?;
            file.sync_all()
        })
        .and_then(|()| std::fs::rename(&temp, &path))
        .and_then(|()| File::open(&dir)?.sync_all())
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_entry_that_is_not_understood_keeps_the_snapshot() {
        // Arrange
        let home = tempfile::tempdir().unwrap();
        std::fs::create_dir(home.path().join(LIAM_DIR)).unwrap();
        std::fs::write(path(home.path()), "something else").unwrap();

        // Act
        let entry = read(home.path()).unwrap();

        // Assert
        assert_eq!(entry, Some(Entry::Held(HeldReason::Unknown)));
    }

    #[test]
    fn an_entry_that_is_not_utf8_keeps_the_snapshot() {
        // Arrange
        let home = tempfile::tempdir().unwrap();
        std::fs::create_dir(home.path().join(LIAM_DIR)).unwrap();
        std::fs::write(path(home.path()), [0xff, 0xfe, 0x00]).unwrap();

        // Act
        let entry = read(home.path()).unwrap();

        // Assert
        assert_eq!(entry, Some(Entry::Held(HeldReason::Unknown)));
    }

    #[test]
    fn a_rollback_entry_whose_folder_is_not_a_plain_name_keeps_the_snapshot() {
        for text in [
            "rollback trying-old-log ../elsewhere",
            "rollback trying-old-log ",
            "rollback trying-old-log",
            "rollback something-newer saved-1",
        ] {
            // Arrange
            let home = tempfile::tempdir().unwrap();
            std::fs::create_dir(home.path().join(LIAM_DIR)).unwrap();
            std::fs::write(path(home.path()), text).unwrap();

            // Act
            let entry = read(home.path()).unwrap();

            // Assert
            assert_eq!(entry, Some(Entry::Held(HeldReason::Unknown)), "{text}");
        }
    }

    #[test]
    fn every_entry_reads_back_as_it_was_written() {
        for entry in [
            Entry::Swapping,
            Entry::Serving("0.3.0".to_owned()),
            Entry::Restoring,
            Entry::RollingBack(RollbackStep::RestoringDatabase("saved-1".to_owned())),
            Entry::RollingBack(RollbackStep::TryingNewerLog("saved-1".to_owned())),
            Entry::RollingBack(RollbackStep::RestoringLog("saved-1".to_owned())),
            Entry::RollingBack(RollbackStep::ReplacingLog("saved-1".to_owned())),
            Entry::RollingBack(RollbackStep::TryingOldLog("saved-1".to_owned())),
            Entry::Held(HeldReason::NewerWrites),
            Entry::Held(HeldReason::Restored),
            Entry::Held(HeldReason::RestoreFailed),
            Entry::Held(HeldReason::Unknown),
        ] {
            // Arrange
            let home = tempfile::tempdir().unwrap();

            // Act
            write(home.path(), &entry).unwrap();

            // Assert
            assert_eq!(read(home.path()).unwrap(), Some(entry));
        }
    }
}
