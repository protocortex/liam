// SPDX-License-Identifier: Apache-2.0
//! The outside effects `liam upgrade` needs, each behind a trait so tests run
//! none of them for real: the daemon, the store lock, free disk space and the
//! prompt.

pub mod release;
mod system;

use std::path::Path;

pub use system::{Launchd, SystemDisk, SystemLocker};

/// Stops and restarts the daemon, which holds the store lock while it runs.
pub trait DaemonControl {
    /// Stops the daemon and returns whether one was running.
    fn stop(&self) -> anyhow::Result<bool>;
    fn start(&self) -> anyhow::Result<()>;
}

/// Takes the exclusive store lock. The guard releases it when dropped.
pub trait StoreLocker {
    fn lock(&self, database: &Path) -> anyhow::Result<Box<dyn Send>>;
}

pub trait DiskSpace {
    /// Bytes free on the volume that holds `path`.
    fn available(&self, path: &Path) -> anyhow::Result<u64>;
}

pub trait Confirm {
    /// Asks `question` and returns whether the answer was a yes.
    fn confirm(&self, question: &str) -> bool;
}
