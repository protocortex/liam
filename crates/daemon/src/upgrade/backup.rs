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
