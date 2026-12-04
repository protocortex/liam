// SPDX-License-Identifier: Apache-2.0
//! The plaintext backup `liam upgrade` makes before it rewrites anything.
//!
//! It is copied into a partial directory, checked file by file by size and
//! hash, and only then renamed into place, so `backup-v0.1/` either holds a
//! complete verified copy or does not exist.

use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};

use anyhow::Context;
use liam_log::private_fs::create_private_dir_all;
use sha2::{Digest, Sha256};

use super::{DiskSpace, FileCopier};

/// The directory beside the database that holds the v0.1 store.
pub const BACKUP_DIR: &str = "backup-v0.1";
const PARTIAL_SUFFIX: &str = ".partial";
const SQLITE_SIDE_FILES: [&str; 2] = ["-wal", "-shm"];
/// The upgrade writes a backup and a rewritten copy, so it needs this many
/// times the store's size free.
const SPACE_FACTOR: u64 = 2;
const HASH_CHUNK: usize = 64 * 1024;

pub fn backup_dir(database: &Path) -> PathBuf {
    database.with_file_name(BACKUP_DIR)
}

/// The database file and the SQLite files beside it that exist.
fn database_files(database: &Path) -> Vec<PathBuf> {
    let mut files = vec![database.to_path_buf()];
    for suffix in SQLITE_SIDE_FILES {
        let mut name = database.as_os_str().to_owned();
        name.push(suffix);
        files.push(PathBuf::from(name));
    }
    files.retain(|file| file.is_file());
    files
}

/// The bytes the database files and the log directory hold.
pub fn store_bytes(database: &Path, log_dir: &Path) -> anyhow::Result<u64> {
    let mut total = 0;
    for file in database_files(database) {
        total += std::fs::metadata(&file)?.len();
    }
    Ok(total + tree_bytes(log_dir)?)
}

fn tree_bytes(dir: &Path) -> anyhow::Result<u64> {
    let entries = match std::fs::read_dir(dir) {
        Ok(entries) => entries,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(0),
        Err(error) => return Err(error).with_context(|| format!("reading {}", dir.display())),
    };
    let mut total = 0;
    for entry in entries {
        let entry = entry?;
        let kind = entry.file_type()?;
        if kind.is_dir() {
            total += tree_bytes(&entry.path())?;
        } else if kind.is_file() {
            total += entry.metadata()?.len();
        }
    }
    Ok(total)
}

/// Fails unless the volume holding the database has twice the store's size free.
pub fn check_space(disk: &dyn DiskSpace, database: &Path, log_dir: &Path) -> anyhow::Result<()> {
    let needed = SPACE_FACTOR * store_bytes(database, log_dir)?;
    let available = disk.available(database)?;
    anyhow::ensure!(
        available >= needed,
        "not enough free space to upgrade safely: {needed} bytes are needed (twice the store \
         size) and {available} are free. Nothing was changed"
    );
    Ok(())
}

/// Copies the database files and the log into `backup-v0.1/` beside the
/// database, verifying every file, then renames the finished copy into place.
pub fn make(copier: &dyn FileCopier, database: &Path, log_dir: &Path) -> anyhow::Result<PathBuf> {
    let backup = backup_dir(database);
    let mut partial = backup.as_os_str().to_owned();
    partial.push(PARTIAL_SUFFIX);
    let partial = PathBuf::from(partial);
    // A partial directory is only ever this command's own unfinished copy.
    if partial.exists() {
        std::fs::remove_dir_all(&partial)?;
    }
    create_private_dir_all(&partial)?;
    copy_all(copier, database, log_dir, &partial)
        .with_context(|| format!("the backup in {} was not kept", partial.display()))?;
    sync_dir(&partial)?;
    std::fs::rename(&partial, &backup)
        .with_context(|| format!("could not move the backup into {}", backup.display()))?;
    Ok(backup)
}

fn copy_all(
    copier: &dyn FileCopier,
    database: &Path,
    log_dir: &Path,
    into: &Path,
) -> anyhow::Result<()> {
    for file in database_files(database) {
        copy_verified(
            copier,
            &file,
            &into.join(file.file_name().expect("a file name")),
        )?;
    }
    if log_dir.is_dir() {
        copy_tree(
            copier,
            log_dir,
            &into.join(log_dir.file_name().expect("a directory name")),
        )?;
    }
    Ok(())
}

fn copy_tree(copier: &dyn FileCopier, from: &Path, to: &Path) -> anyhow::Result<()> {
    create_private_dir_all(to)?;
    for entry in std::fs::read_dir(from)? {
        let entry = entry?;
        let kind = entry.file_type()?;
        let target = to.join(entry.file_name());
        if kind.is_dir() {
            copy_tree(copier, &entry.path(), &target)?;
        } else if kind.is_file() {
            copy_verified(copier, &entry.path(), &target)?;
        }
    }
    sync_dir(to)
}

/// Copies one file to `to` through a partial name, verified and synced, so `to`
/// is either absent or a complete copy.
pub fn keep_file(copier: &dyn FileCopier, from: &Path, to: &Path) -> anyhow::Result<()> {
    let mut partial = to.as_os_str().to_owned();
    partial.push(PARTIAL_SUFFIX);
    let partial = PathBuf::from(partial);
    copy_verified(copier, from, &partial).inspect_err(|_| {
        let _ = std::fs::remove_file(&partial);
    })?;
    std::fs::rename(&partial, to)
        .with_context(|| format!("could not move the copy to {}", to.display()))
}

fn sync_dir(dir: &Path) -> anyhow::Result<()> {
    File::open(dir)
        .and_then(|handle| handle.sync_all())
        .with_context(|| format!("could not sync {}", dir.display()))
}

fn copy_verified(copier: &dyn FileCopier, from: &Path, to: &Path) -> anyhow::Result<()> {
    copier
        .copy(from, to)
        .with_context(|| format!("could not copy {}", from.display()))?;
    let (original, copy) = (std::fs::metadata(from)?.len(), std::fs::metadata(to)?.len());
    anyhow::ensure!(
        original == copy,
        "{} is {original} bytes but its backup is {copy}",
        from.display()
    );
    anyhow::ensure!(
        sha256(from)? == sha256(to)?,
        "the backup of {} does not match it",
        from.display()
    );
    File::open(to)
        .and_then(|copy| copy.sync_all())
        .with_context(|| format!("could not sync {}", to.display()))?;
    Ok(())
}

fn sha256(path: &Path) -> anyhow::Result<[u8; 32]> {
    let mut file = File::open(path)?;
    let mut hasher = Sha256::new();
    let mut chunk = vec![0; HASH_CHUNK];
    loop {
        let read = file.read(&mut chunk)?;
        if read == 0 {
            return Ok(hasher.finalize().into());
        }
        hasher.update(&chunk[..read]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct PlainCopier;

    impl FileCopier for PlainCopier {
        fn copy(&self, from: &Path, to: &Path) -> std::io::Result<()> {
            std::fs::copy(from, to).map(drop)
        }
    }

    const DATABASE_BYTES: usize = 5;
    const SIDE_FILE_BYTES: usize = 3;
    const SEGMENT_BYTES: usize = 7;
    const NESTED_BYTES: usize = 11;

    /// A database with a `-wal` file, and a log directory with a nested one.
    fn store(dir: &Path) -> (PathBuf, PathBuf) {
        let database = dir.join("liam.db");
        let log_dir = dir.join("liam.log");
        std::fs::create_dir_all(log_dir.join("archive")).unwrap();
        std::fs::write(&database, [1; DATABASE_BYTES]).unwrap();
        std::fs::write(dir.join("liam.db-wal"), [2; SIDE_FILE_BYTES]).unwrap();
        std::fs::write(log_dir.join("0.wal"), [3; SEGMENT_BYTES]).unwrap();
        std::fs::write(log_dir.join("archive").join("1.parquet"), [4; NESTED_BYTES]).unwrap();
        (database, log_dir)
    }

    #[test]
    fn the_store_size_counts_side_files_and_nested_log_directories() {
        // Arrange
        let dir = tempfile::tempdir().unwrap();
        let (database, log_dir) = store(dir.path());

        // Act
        let bytes = store_bytes(&database, &log_dir).unwrap();

        // Assert
        let expected = DATABASE_BYTES + SIDE_FILE_BYTES + SEGMENT_BYTES + NESTED_BYTES;
        assert_eq!(bytes, expected as u64);
    }

    #[test]
    fn a_log_directory_that_does_not_exist_adds_nothing_and_one_that_cannot_be_read_is_an_error() {
        // Arrange
        let dir = tempfile::tempdir().unwrap();
        let (database, _) = store(dir.path());
        let a_file = dir.path().join("not-a-dir");
        std::fs::write(&a_file, b"x").unwrap();

        // Act
        let missing = store_bytes(&database, &dir.path().join("absent")).unwrap();
        let unreadable = store_bytes(&database, &a_file);

        // Assert
        assert_eq!(missing, (DATABASE_BYTES + SIDE_FILE_BYTES) as u64);
        let message = format!("{:#}", unreadable.unwrap_err());
        assert!(message.contains("reading"), "{message}");
    }

    #[test]
    fn a_backup_copies_nested_log_directories_and_replaces_an_unfinished_partial() {
        // Arrange
        let dir = tempfile::tempdir().unwrap();
        let (database, log_dir) = store(dir.path());
        let stale = dir.path().join(format!("{BACKUP_DIR}{PARTIAL_SUFFIX}"));
        std::fs::create_dir(&stale).unwrap();
        std::fs::write(stale.join("left-from-a-killed-run"), b"x").unwrap();

        // Act
        let backup = make(&PlainCopier, &database, &log_dir).unwrap();

        // Assert
        assert_eq!(backup, backup_dir(&database));
        let nested = backup.join("liam.log").join("archive").join("1.parquet");
        assert_eq!(std::fs::read(nested).unwrap(), [4; NESTED_BYTES]);
        assert!(backup.join("liam.db-wal").is_file());
        assert!(!stale.exists());
    }
}
