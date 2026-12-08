// SPDX-License-Identifier: Apache-2.0
//! The background job that keeps `liamd` available: install it, remove it,
//! ask whether it is loaded, stop it and start it.

pub mod launchd;

use std::path::PathBuf;

/// What the supervisor needs to run `liamd`, independent of how it is written
/// out. Every path is absolute because launchd expands neither `~` nor
/// environment variables.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Plist {
    /// The `liamd` executable.
    pub program: PathBuf,
    /// Passed to `liamd` as `--config`, so the job never depends on a login
    /// shell's environment.
    pub config: PathBuf,
    /// The job's working directory; launchd would otherwise start it at `/`,
    /// which is read-only.
    pub working_dir: PathBuf,
    /// The socket launchd binds and hands to `liamd`.
    pub socket: PathBuf,
    /// Where launchd sends stderr from before `liamd` opens its own log.
    pub boot_log: PathBuf,
}

/// Installs and controls the background job.
pub trait ServiceManager {
    /// Writes the job definition and loads it, replacing a loaded one.
    fn install(&self, plist: &Plist) -> anyhow::Result<()>;
    /// Unloads the job and deletes its definition. Already gone is success.
    fn remove(&self) -> anyhow::Result<()>;
    /// Whether the supervisor currently has the job loaded.
    fn is_loaded(&self) -> anyhow::Result<bool>;
    /// Unloads the job but keeps its definition. Not loaded is success.
    fn stop(&self) -> anyhow::Result<()>;
    /// Loads the job from its existing definition.
    fn start(&self) -> anyhow::Result<()>;
}
