// SPDX-License-Identifier: Apache-2.0
//! The real daemon control, lock, disk probe and file copy `liam upgrade` uses.

use std::path::Path;
use std::time::{Duration, Instant};

use anyhow::Context;
use sysinfo::Disks;

use super::{DaemonControl, DiskSpace, FileCopier, StoreLocker};
use crate::service::launchd::{self as service, SystemRunner};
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
        let service = Self::service()?;
        if !service.is_loaded()? {
            return Ok(false);
        }
        service.unload()?;
        Ok(true)
    }

    fn start(&self) -> anyhow::Result<()> {
        Self::service()?.load()
    }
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
