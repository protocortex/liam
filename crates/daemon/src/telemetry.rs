// SPDX-License-Identifier: Apache-2.0
//! Structured logging to stderr or to a self-rotating file. Never stdout: the
//! MCP stdio transport carries JSON-RPC there, and any stray write corrupts the
//! protocol.

use std::fs::{self, File, OpenOptions};
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use tracing_subscriber::util::SubscriberInitExt;
use tracing_subscriber::{fmt, EnvFilter};

fn env_filter(default_filter: &str) -> EnvFilter {
    EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new(default_filter))
}

pub fn init(default_filter: &str) {
    fmt()
        .with_env_filter(env_filter(default_filter))
        .with_writer(std::io::stderr)
        .with_target(true)
        .compact()
        .init();
}

/// Logs to a self-rotating file instead of stderr, creating its directory on
/// first use. Fails when the file cannot be opened, so the caller can fall back
/// to [`init`].
pub fn init_rotating(
    default_filter: &str,
    path: PathBuf,
    max_bytes: u64,
    keep_files: usize,
) -> io::Result<()> {
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir)?;
    }
    let writer = RotatingWriter::open(path, max_bytes, keep_files)?;
    rotating_subscriber(env_filter(default_filter), writer).init();
    Ok(())
}

fn rotating_subscriber(
    filter: EnvFilter,
    writer: RotatingWriter,
) -> impl tracing::Subscriber + Send + Sync {
    fmt()
        .with_env_filter(filter)
        .with_writer(Mutex::new(writer))
        .with_ansi(false)
        .with_target(true)
        .compact()
        .finish()
}

/// Log lines can quote stored memory, so the file is owner-only like the store.
fn open_log(path: &Path) -> io::Result<File> {
    let mut options = OpenOptions::new();
    options.create(true).append(true);
    #[cfg(unix)]
    std::os::unix::fs::OpenOptionsExt::mode(&mut options, LOG_FILE_MODE);
    options.open(path)
}

/// Read and write for the owner only.
#[cfg(unix)]
const LOG_FILE_MODE: u32 = 0o600;

/// A log file that rotates itself: before a write that would take it past
/// `max_bytes`, `log` becomes `log.1`, `log.1` becomes `log.2`, and so on.
/// `keep_files` counts the live file, so the highest suffix is `keep_files - 1`.
pub struct RotatingWriter {
    path: PathBuf,
    max_bytes: u64,
    keep_files: usize,
    file: File,
    size: u64,
}

impl RotatingWriter {
    pub fn open(path: PathBuf, max_bytes: u64, keep_files: usize) -> io::Result<Self> {
        let file = open_log(&path)?;
        let size = file.metadata()?.len();
        Ok(Self {
            path,
            max_bytes,
            keep_files: keep_files.max(1),
            file,
            size,
        })
    }

    fn numbered(&self, index: usize) -> PathBuf {
        let mut name = self.path.clone().into_os_string();
        name.push(format!(".{index}"));
        PathBuf::from(name)
    }

    fn rotate(&mut self) -> io::Result<()> {
        let oldest = self.keep_files - 1;
        if oldest == 0 {
            // Nothing is kept besides the live file, so it is emptied in place.
            self.file = open_log(&self.path)?;
            self.file.set_len(0)?;
            self.size = 0;
            return Ok(());
        }
        match fs::remove_file(self.numbered(oldest)) {
            Err(error) if error.kind() != io::ErrorKind::NotFound => return Err(error),
            _ => {}
        }
        for index in (1..oldest).rev() {
            match fs::rename(self.numbered(index), self.numbered(index + 1)) {
                Err(error) if error.kind() != io::ErrorKind::NotFound => return Err(error),
                _ => {}
            }
        }
        fs::rename(&self.path, self.numbered(1))?;
        self.file = open_log(&self.path)?;
        self.size = 0;
        Ok(())
    }
}

impl Write for RotatingWriter {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        // An empty file is never rotated, so one oversized line cannot loop.
        if self.size > 0 && self.size + buf.len() as u64 > self.max_bytes {
            self.rotate()?;
        }
        let written = self.file.write(buf)?;
        self.size += written as u64;
        Ok(written)
    }

    fn flush(&mut self) -> io::Result<()> {
        self.file.flush()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::{DEFAULT_LOG_KEEP_FILES, DEFAULT_LOG_MAX_BYTES};

    fn file_count(dir: &Path) -> usize {
        fs::read_dir(dir).expect("read temp dir").count()
    }

    #[test]
    fn a_log_under_the_default_threshold_is_not_rotated() {
        // Arrange
        let dir = tempfile::tempdir().expect("temp dir");
        let path = dir.path().join("liamd.log");
        let mut writer = RotatingWriter::open(path, DEFAULT_LOG_MAX_BYTES, DEFAULT_LOG_KEEP_FILES)
            .expect("open writer");

        // Act
        for _ in 0..100 {
            writer.write_all(b"a log line\n").expect("write");
        }

        // Assert
        assert_eq!(file_count(dir.path()), 1);
        assert_eq!(DEFAULT_LOG_MAX_BYTES, 10 * 1024 * 1024);
    }

    #[test]
    fn a_write_past_the_threshold_starts_a_new_file() {
        // Arrange
        let dir = tempfile::tempdir().expect("temp dir");
        let path = dir.path().join("liamd.log");
        let mut writer = RotatingWriter::open(path.clone(), 10, 5).expect("open writer");
        writer.write_all(b"0123456789").expect("fill the file");

        // Act
        writer.write_all(b"next").expect("write past the limit");

        // Assert
        assert_eq!(fs::read_to_string(&path).expect("live"), "next");
        let rotated = dir.path().join("liamd.log.1");
        assert_eq!(fs::read_to_string(rotated).expect("rotated"), "0123456789");
    }

    #[test]
    fn a_writer_that_keeps_only_the_live_file_empties_it_in_place() {
        // Arrange
        let dir = tempfile::tempdir().expect("temp dir");
        let path = dir.path().join("liamd.log");
        let mut writer = RotatingWriter::open(path.clone(), 10, 1).expect("open writer");
        writer.write_all(b"0123456789").expect("fill the file");

        // Act
        writer.write_all(b"next").expect("write past the limit");
        writer.flush().expect("flush");

        // Assert
        assert_eq!(fs::read_to_string(&path).expect("live"), "next");
        assert_eq!(file_count(dir.path()), 1);
    }

    #[test]
    fn the_sixth_rotation_deletes_the_oldest_file() {
        // Arrange
        let dir = tempfile::tempdir().expect("temp dir");
        let path = dir.path().join("liamd.log");
        let mut writer = RotatingWriter::open(path.clone(), 4, 5).expect("open writer");

        // Act
        for generation in 0..7 {
            writer
                .write_all(format!("gen{generation}").as_bytes())
                .expect("write");
        }

        // Assert
        assert_eq!(file_count(dir.path()), 5);
        assert_eq!(fs::read_to_string(&path).expect("live"), "gen6");
        let oldest = dir.path().join("liamd.log.4");
        assert_eq!(fs::read_to_string(oldest).expect("oldest kept"), "gen2");
    }

    #[test]
    fn the_daemon_log_writer_rotates_when_the_file_passes_the_limit() {
        // Arrange
        let dir = tempfile::tempdir().expect("temp dir");
        let path = dir.path().join("liamd.log");
        let writer = RotatingWriter::open(path.clone(), 200, 3).expect("open writer");
        let subscriber = rotating_subscriber(EnvFilter::new("info"), writer);

        // Act
        tracing::subscriber::with_default(subscriber, || {
            for n in 0..20 {
                tracing::info!(n, "a daemon log line");
            }
        });

        // Assert
        assert!(dir.path().join("liamd.log.1").exists());
        assert_eq!(file_count(dir.path()), 3);
    }

    #[cfg(unix)]
    #[test]
    fn the_log_file_is_readable_by_its_owner_only() {
        use std::os::unix::fs::PermissionsExt;

        // Arrange
        let dir = tempfile::tempdir().expect("temp dir");
        let path = dir.path().join("liamd.log");

        // Act
        RotatingWriter::open(path.clone(), 10, 2).expect("open writer");

        // Assert
        let mode = fs::metadata(&path).expect("metadata").permissions().mode();
        assert_eq!(mode & 0o777, 0o600);
    }

    #[test]
    fn the_plist_sends_stderr_to_the_boot_log() {
        // Arrange
        let plist = crate::service::launchd::render(&crate::service::Plist::homebrew(Path::new(
            "/home/user",
        )));
        let after_key = plist
            .split_once("<key>StandardErrorPath</key>")
            .expect("plist sets StandardErrorPath")
            .1;

        // Act
        let value = after_key
            .split_once("<string>")
            .and_then(|(_, rest)| rest.split_once("</string>"))
            .expect("StandardErrorPath has a string")
            .0;

        // Assert
        assert!(value.ends_with("/liamd.boot.log"), "{value}");
    }
}
