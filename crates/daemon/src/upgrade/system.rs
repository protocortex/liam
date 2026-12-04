// SPDX-License-Identifier: Apache-2.0
//! The real daemon control, lock, disk probe and file copy `liam upgrade` uses.

use std::path::Path;
use std::process::Command;
use std::time::{Duration, Instant};

use anyhow::Context;
use sysinfo::Disks;

use super::{DaemonControl, DiskSpace, FileCopier, StoreLocker};
use crate::storelock::StoreLock;

/// The launchd job `packaging/install.sh` registers.
const LAUNCHD_LABEL: &str = "dev.protocortex.liamd";
/// How long a stopping daemon gets to release the lock, which is its drain
/// deadline plus a margin.
const LOCK_WAIT: Duration = Duration::from_secs(25);
const LOCK_POLL: Duration = Duration::from_millis(250);

/// Stops and restarts the daemon through launchd. Without launchctl, or without
/// the job loaded, there is nothing to stop.
pub struct Launchd;

impl Launchd {
    fn domain() -> String {
        // SAFETY: getuid has no preconditions and cannot fail.
        format!("gui/{}", unsafe { libc::getuid() })
    }

    fn launchctl(args: &[&str]) -> anyhow::Result<Option<bool>> {
        match Command::new("launchctl").args(args).output() {
            Ok(output) => Ok(Some(output.status.success())),
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(None),
            Err(error) => Err(error).context("could not run launchctl"),
        }
    }

    fn plist() -> anyhow::Result<String> {
        let home = std::env::var("HOME").context("HOME is not set")?;
        Ok(format!("{home}/Library/LaunchAgents/{LAUNCHD_LABEL}.plist"))
    }
}

impl DaemonControl for Launchd {
    fn stop(&self) -> anyhow::Result<bool> {
        let target = format!("{}/{LAUNCHD_LABEL}", Self::domain());
        if Self::launchctl(&["print", &target])? != Some(true) {
            return Ok(false);
        }
        anyhow::ensure!(
            Self::launchctl(&["bootout", &target])? == Some(true),
            "launchctl could not stop {LAUNCHD_LABEL}; stop liamd, then rerun"
        );
        Ok(true)
    }

    fn start(&self) -> anyhow::Result<()> {
        let plist = Self::plist()?;
        anyhow::ensure!(
            Self::launchctl(&["bootstrap", &Self::domain(), &plist])? == Some(true),
            "launchctl could not start {LAUNCHD_LABEL} again; run `launchctl bootstrap {} {plist}`",
            Self::domain()
        );
        Ok(())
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
