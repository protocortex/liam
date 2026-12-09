// SPDX-License-Identifier: Apache-2.0
//! The real daemon control, lock, disk probe and file copy `liam upgrade` uses.

use std::path::Path;
use std::time::{Duration, Instant};

use anyhow::Context;
use sysinfo::Disks;

use super::{DaemonControl, DiskSpace, FileCopier, StoreLocker};
use crate::service::launchd::{self as service, CommandRunner, SystemRunner};
use crate::service::ServiceManager as _;
use crate::storelock::StoreLock;

/// How long a stopping daemon gets to release the lock, which is its drain
/// deadline plus a margin.
const LOCK_WAIT: Duration = Duration::from_secs(25);
const LOCK_POLL: Duration = Duration::from_millis(250);

/// Stops and restarts the daemon through launchd. Without launchctl, or without
/// the job loaded, there is nothing to stop.
pub struct Launchd;

impl Launchd {
    fn service() -> anyhow::Result<service::Launchd<SystemRunner>> {
        let home = std::env::var("HOME").context("HOME is not set")?;
        // SAFETY: getuid has no preconditions and cannot fail.
        let domain = format!("gui/{}", unsafe { libc::getuid() });
        Ok(service::Launchd::new(
            SystemRunner,
            domain,
            Path::new(&home).join("Library/LaunchAgents"),
        ))
    }
}

impl DaemonControl for Launchd {
    fn stop(&self) -> anyhow::Result<bool> {
        stop_job(&Self::service()?)
    }

    fn start(&self) -> anyhow::Result<()> {
        Self::service()?.load()
    }
}

fn stop_job<R: CommandRunner>(service: &service::Launchd<R>) -> anyhow::Result<bool> {
    if !service.is_loaded()? {
        return Ok(false);
    }
    service.unload()?;
    Ok(true)
}

/// For a daemon the owner runs by hand: the store lock still refuses the
/// upgrade while it runs.
pub struct NoDaemonControl;

impl DaemonControl for NoDaemonControl {
    fn stop(&self) -> anyhow::Result<bool> {
        Ok(false)
    }

    fn start(&self) -> anyhow::Result<()> {
        Ok(())
    }
}

/// The store lock, retried while a daemon that was just stopped finishes
/// exiting.
pub struct SystemLocker;

impl StoreLocker for SystemLocker {
    fn lock(&self, database: &Path) -> anyhow::Result<Box<dyn Send>> {
        let started = Instant::now();
        loop {
            match StoreLock::acquire(database) {
                Ok(lock) => return Ok(Box::new(lock)),
                Err(error) if started.elapsed() >= LOCK_WAIT => {
                    return Err(error)
                        .context("liam upgrade needs the store to itself: stop liamd, then rerun")
                }
                Err(_) => std::thread::sleep(LOCK_POLL),
            }
        }
    }
}

/// Free space from the mounted volume that holds the path.
pub struct SystemDisk;

impl DiskSpace for SystemDisk {
    fn available(&self, path: &Path) -> anyhow::Result<u64> {
        let path = std::fs::canonicalize(path.parent().unwrap_or(path))?;
        Disks::new_with_refreshed_list()
            .list()
            .iter()
            .filter(|disk| path.starts_with(disk.mount_point()))
            .max_by_key(|disk| disk.mount_point().as_os_str().len())
            .map(sysinfo::Disk::available_space)
            .with_context(|| format!("could not find the volume that holds {}", path.display()))
    }
}

pub struct StdCopier;

impl FileCopier for StdCopier {
    fn copy(&self, from: &Path, to: &Path) -> std::io::Result<()> {
        std::fs::copy(from, to).map(drop)
    }
}

#[cfg(test)]
mod tests {
    use std::io;

    use super::*;

    /// Answers every launchctl call with the same exit status.
    struct FixedRunner(bool);

    impl CommandRunner for FixedRunner {
        fn run(&self, _program: &str, _args: &[&str], _timeout: Duration) -> io::Result<bool> {
            Ok(self.0)
        }
    }

    fn job(loaded: bool) -> service::Launchd<FixedRunner> {
        service::Launchd::new(
            FixedRunner(loaded),
            "gui/501".to_owned(),
            std::path::PathBuf::from("/nonexistent"),
        )
    }

    #[test]
    fn a_loaded_job_is_stopped_and_one_that_is_not_loaded_is_left_alone() {
        // Arrange / Act
        let stopped = stop_job(&job(true)).unwrap();
        let idle = stop_job(&job(false)).unwrap();

        // Assert
        assert!(stopped);
        assert!(!idle);
    }

    #[test]
    fn without_daemon_control_nothing_is_stopped_and_start_succeeds() {
        // Arrange / Act
        let stopped = NoDaemonControl.stop().unwrap();
        let started = NoDaemonControl.start();

        // Assert
        assert!(!stopped);
        assert!(started.is_ok());
    }

    #[test]
    fn the_locker_retries_until_a_held_lock_is_released() {
        // Arrange
        let dir = tempfile::tempdir().unwrap();
        let database = dir.path().join("liam.db");
        let held = StoreLock::acquire(&database).unwrap();
        let release = std::thread::spawn(move || {
            std::thread::sleep(LOCK_POLL * 2);
            drop(held);
        });

        // Act
        let lock = SystemLocker.lock(&database);

        // Assert
        release.join().unwrap();
        assert!(lock.is_ok());
    }

    #[test]
    fn the_disk_probe_reports_space_for_an_existing_path_and_fails_for_a_missing_one() {
        // Arrange
        let dir = tempfile::tempdir().unwrap();

        // Act
        let present = SystemDisk.available(&dir.path().join("liam.db"));
        let missing = SystemDisk.available(&dir.path().join("absent/liam.db"));

        // Assert
        assert!(present.is_ok());
        assert!(missing.is_err());
    }

    #[test]
    fn the_copier_copies_a_file() {
        // Arrange
        let dir = tempfile::tempdir().unwrap();
        let from = dir.path().join("from");
        let to = dir.path().join("to");
        std::fs::write(&from, "data").unwrap();

        // Act
        StdCopier.copy(&from, &to).unwrap();

        // Assert
        assert_eq!(std::fs::read_to_string(&to).unwrap(), "data");
    }
}
