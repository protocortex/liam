// SPDX-License-Identifier: Apache-2.0
//! What the store snapshot is still needed for, kept beside it so that a run
//! that is killed leaves the answer behind. No entry means the snapshot is a
//! disposable leftover.

use std::fs::File;
use std::io::{ErrorKind, Write};
use std::path::{Path, PathBuf};

use anyhow::Context;

use crate::config::LIAM_DIR;

const JOURNAL_FILE: &str = "upgrade-state";
const JOURNAL_TEMP_FILE: &str = "upgrade-state.tmp";
const SERVING_PREFIX: &str = "serving ";
const RESTORING: &str = "restoring";
const HELD: &str = "held";

#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) enum Entry {
    /// The new daemon of this version may have served, so the store must not go back.
    Serving(String),
    /// A restore began and has not finished, so it is safe to run again.
    Restoring,
    /// The snapshot is kept for the owner and is never restored or deleted here.
    Held,
}

fn path(home: &Path) -> PathBuf {
    home.join(LIAM_DIR).join(JOURNAL_FILE)
}

pub(super) fn read(home: &Path) -> anyhow::Result<Option<Entry>> {
    let path = path(home);
    let text = match std::fs::read_to_string(&path) {
        Ok(text) => text,
        Err(error) if error.kind() == ErrorKind::NotFound => return Ok(None),
        Err(error) => {
            return Err(error).with_context(|| format!("could not read {}", path.display()))
        }
    };
    Ok(Some(match text.strip_prefix(SERVING_PREFIX) {
        Some(version) => Entry::Serving(version.to_owned()),
        None if text == RESTORING => Entry::Restoring,
        // Text that is not understood keeps the snapshot.
        None => Entry::Held,
    }))
}

/// Replaces the entry in one step, synced to disk before it returns.
pub(super) fn write(home: &Path, entry: &Entry) -> anyhow::Result<()> {
    let path = path(home);
    let text = match entry {
        Entry::Serving(version) => format!("{SERVING_PREFIX}{version}"),
        Entry::Restoring => RESTORING.to_owned(),
        Entry::Held => HELD.to_owned(),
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
        assert_eq!(entry, Some(Entry::Held));
    }
}
