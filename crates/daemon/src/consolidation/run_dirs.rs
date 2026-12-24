// SPDX-License-Identifier: Apache-2.0
//! The folders consolidation runs keep their snapshots in, and whose they are.
//!
//! The snapshot directory is configurable, so it may hold files of the user's
//! or run folders of another database. Each run folder records the database it
//! was made for. Only a folder proven to be this database's is emptied, and
//! only of files a snapshot writes.

use std::ffi::OsString;
use std::fs;
use std::io::{self, Write};
use std::os::unix::ffi::{OsStrExt, OsStringExt};
use std::path::{Path, PathBuf};

use liam_log::private_fs::{create_private_dir_all, private_file_options};

use crate::config::default_snapshot_dir;

/// The file in a run folder that holds the absolute path of its database, as
/// raw bytes. Folders made by 0.2.0 or earlier have none.
pub const OWNER_RECORD: &str = "database-path";

/// What follows the snapshot id in the name of a file a snapshot writes, or
/// SQLite writes beside one.
const SNAPSHOT_SUFFIXES: [&str; 10] = [
    "db",
    "db-journal",
    "db-shm",
    "db-wal",
    "db.partial",
    "db.partial-journal",
    "db.partial-shm",
    "db.partial-wal",
    "json",
    "json.tmp",
];

/// Whose run folder a directory is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Owner {
    ThisDatabase,
    /// Another database, which is still there.
    AnotherDatabase,
    Unknown,
}

/// The run folders under one snapshot directory, as seen by one database.
pub struct RunDirs {
    snapshot_dir: PathBuf,
    database: PathBuf,
    /// The run the database's manifest names, whose folder is its own.
    manifest_run: Option<String>,
}

impl RunDirs {
    pub fn new(snapshot_dir: &Path, database: &Path, manifest_run: Option<String>) -> Self {
        Self {
            snapshot_dir: snapshot_dir.to_path_buf(),
            database: database.to_path_buf(),
            manifest_run,
        }
    }

    /// The run folders of `owner`, sorted. A directory that is not a run folder
    /// belongs to no one here and is never returned, nor is a link.
    ///
    /// # Errors
    ///
    /// Fails when the directory exists and cannot be read.
    pub fn owned_by(&self, owner: Owner) -> io::Result<Vec<PathBuf>> {
        let entries = match fs::read_dir(&self.snapshot_dir) {
            Ok(entries) => entries,
            Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(Vec::new()),
            Err(error) => return Err(error),
        };
        let mut found = Vec::new();
        for entry in entries {
            let entry = entry?;
            if entry.file_type()?.is_dir() && self.owner_of(&entry.path())? == Some(owner) {
                found.push(entry.path());
            }
        }
        found.sort();
        Ok(found)
    }

    /// `None` for a directory that is not a run folder.
    fn owner_of(&self, dir: &Path) -> io::Result<Option<Owner>> {
        match fs::read(dir.join(OWNER_RECORD)) {
            Ok(bytes) => Ok(Some(
                self.owner_recorded(&PathBuf::from(OsString::from_vec(bytes))),
            )),
            Err(error) if error.kind() == io::ErrorKind::NotFound => self.owner_unrecorded(dir),
            // A folder whose record cannot be read is left to whoever made it.
            Err(_) => Ok(Some(Owner::Unknown)),
        }
    }

    fn owner_recorded(&self, recorded: &Path) -> Owner {
        // A relative path names a different file from each working directory.
        if recorded.is_relative() {
            Owner::Unknown
        } else if same_file(recorded, &self.database) {
            Owner::ThisDatabase
        } else if recorded.exists() {
            Owner::AnotherDatabase
        } else {
            // The database may have been moved here since the folder was made.
            Owner::Unknown
        }
    }

    fn owner_unrecorded(&self, dir: &Path) -> io::Result<Option<Owner>> {
        let Some(name) = dir.file_name().and_then(|name| name.to_str()) else {
            return Ok(None);
        };
        if self.manifest_run.as_deref() == Some(name) {
            return Ok(Some(Owner::ThisDatabase));
        }
        // An earlier version's run folder is named by a run id and holds a
        // snapshot. Only the directory beside the database says it is ours.
        if ulid::Ulid::from_string(name).is_err() || snapshot_files(dir)?.is_empty() {
            return Ok(None);
        }
        let default = default_snapshot_dir(&self.database);
        Ok(Some(if same_file(&self.snapshot_dir, &default) {
            Owner::ThisDatabase
        } else {
            Owner::Unknown
        }))
    }
}

/// Whether both paths lead to one file, however each is spelled.
pub fn same_file(a: &Path, b: &Path) -> bool {
    let absolute = |path: &Path| std::path::absolute(path).unwrap_or_else(|_| path.to_path_buf());
    absolute(a) == absolute(b)
        || matches!((a.canonicalize(), b.canonicalize()), (Ok(a), Ok(b)) if a == b)
}

/// Creates the run folder `dir`, if need be, and records that it is for
/// `database`.
///
/// # Errors
///
/// Fails when the folder or the record cannot be written.
pub fn claim(dir: &Path, database: &Path) -> io::Result<()> {
    create_private_dir_all(dir)?;
    let database = std::path::absolute(database)?;
    let mut record = private_file_options()
        .write(true)
        .create(true)
        .truncate(true)
        .open(dir.join(OWNER_RECORD))?;
    record.write_all(database.as_os_str().as_bytes())?;
    record.sync_all()
}

/// The files directly in the run folder `dir` that a snapshot wrote, sorted. A
/// link is never one of them.
///
/// # Errors
///
/// Fails when the folder exists and cannot be read.
pub fn snapshot_files(dir: &Path) -> io::Result<Vec<PathBuf>> {
    let entries = match fs::read_dir(dir) {
        Ok(entries) => entries,
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(error) => return Err(error),
    };
    let mut found = Vec::new();
    for entry in entries {
        let entry = entry?;
        let written = entry.file_name().to_str().is_some_and(|name| {
            name.split_once('.').is_some_and(|(id, suffix)| {
                ulid::Ulid::from_string(id).is_ok() && SNAPSHOT_SUFFIXES.contains(&suffix)
            })
        });
        if written && entry.file_type()?.is_file() {
            found.push(entry.path());
        }
    }
    found.sort();
    Ok(found)
}

/// Removes the record and then the folder, once no snapshot file is left in it.
/// A folder that holds anything else stays.
///
/// # Errors
///
/// Fails when the folder cannot be read or the record cannot be removed.
pub fn release(dir: &Path) -> io::Result<()> {
    if !snapshot_files(dir)?.is_empty() {
        return Ok(());
    }
    match fs::remove_file(dir.join(OWNER_RECORD)) {
        Ok(()) => {}
        Err(error) if error.kind() == io::ErrorKind::NotFound => {}
        Err(error) => return Err(error),
    }
    match fs::remove_dir(dir) {
        Ok(()) => Ok(()),
        Err(error)
            if matches!(
                error.kind(),
                io::ErrorKind::NotFound | io::ErrorKind::DirectoryNotEmpty
            ) =>
        {
            Ok(())
        }
        Err(error) => Err(error),
    }
}

/// Removes the snapshot in the run folder `dir`, and the folder with it unless
/// it holds other files.
///
/// # Errors
///
/// Fails when a file cannot be removed. The record then stays.
pub fn remove(dir: &Path) -> io::Result<()> {
    for file in snapshot_files(dir)? {
        fs::remove_file(file)?;
    }
    release(dir)
}
