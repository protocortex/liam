// SPDX-License-Identifier: Apache-2.0
//! `liam upgrade`: moves a v0.1 store to v0.2. It backs the store up, encrypts
//! the log, rebuilds the database and checks the result with `liam doctor`.
//!
//! The steps run in a fixed order so a failure at any point leaves the plaintext
//! store intact: stop the daemon, take the store lock, make sure the key is
//! reachable and the disk has room, back up, write the marker, rewrite the
//! config, seal the log, rebuild, check. Every outside effect (the daemon, the
//! lock, free space, the keychain, the prompt, file copies, the rebuild) comes in
//! through a trait so tests run none of them for real.

mod backup;
mod system;

use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::Context;
use async_trait::async_trait;
use liam_log::crypto::KeychainItems;

use crate::config::{strip_removed_keys, Config};
use crate::doctor::{self, DaemonCheck};
use crate::models::{resolve_config_path, resolve_log_dir};
use crate::{encrypt_log, event_log};

/// Present while an upgrade has started and not yet passed its check, so a
/// rerun resumes instead of starting over.
const MARKER_FILE: &str = "upgrade-v0.2.marker";
const MARKER_TEXT: &str = "liam upgrade is in progress; rerun `liam upgrade` to resume it\n";
/// Added to the marker once the upgrade has stopped the daemon, so a rerun after
/// a crash starts it again.
const MARKER_DAEMON_STOPPED: &str = "the daemon was stopped by liam upgrade\n";
const CONFIG_BACKUP_SUFFIX: &str = ".v0.1.bak";
const NEW_CONFIG_SUFFIX: &str = ".new";

pub use backup::{store_bytes, BACKUP_DIR};
pub use system::{Launchd, NoDaemonControl, StdCopier, SystemDisk, SystemLocker};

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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Question {
    /// Whether to rewrite the store now.
    Upgrade,
    /// Whether to delete the plaintext backup. Asked on its own, after the
    /// check passed.
    DeleteBackup,
}

pub trait Confirm {
    fn confirm(&self, question: Question) -> bool;
}

pub trait FileCopier {
    fn copy(&self, from: &Path, to: &Path) -> std::io::Result<()>;
}

/// Rebuilds the database from the sealed log with the configured embedder, with
/// the store lock already held by the caller.
#[async_trait(?Send)]
pub trait Rebuilder {
    async fn rebuild(&self, config: &Config, config_path: &Path) -> anyhow::Result<()>;
}

/// Everything the upgrade touches outside its own code.
pub struct Env<'a> {
    pub process: &'a dyn DaemonControl,
    pub locker: &'a dyn StoreLocker,
    pub disk: &'a dyn DiskSpace,
    pub keychain: &'a Arc<dyn KeychainItems>,
    pub confirm: &'a dyn Confirm,
    pub copier: &'a dyn FileCopier,
    pub rebuilder: &'a dyn Rebuilder,
}

#[derive(Debug, Clone)]
pub struct Options {
    pub config_path: PathBuf,
    /// Migrate the config only. The store is left as it is.
    pub config_only: bool,
    /// Do not ask before rewriting the store. The backup deletion is still asked.
    pub assume_yes: bool,
}

#[derive(Debug, PartialEq, Eq)]
pub enum Outcome {
    /// Nothing to change: the config is current and the store is encrypted.
    NothingToDo,
    /// Only the config was migrated. Holds the keys removed from it.
    ConfigMigrated(Vec<String>),
    /// The store was upgraded. `backup_deleted` is whether the owner chose to
    /// delete the plaintext backup.
    Upgraded { backup_deleted: bool },
    /// The store was already upgraded and the owner chose to delete the backup
    /// it kept.
    BackupDeleted,
}

/// What the upgrade found before it changed anything.
struct Plan {
    config_path: PathBuf,
    /// The config text with the removed keys taken out.
    migrated: toml::Value,
    stripped: Vec<String>,
    config: Config,
    database: PathBuf,
    log_dir: PathBuf,
    marker: PathBuf,
    /// A marker says an earlier run started and did not finish.
    resume: bool,
    /// The log still holds records that are not sealed.
    plaintext: bool,
    /// The marker says an earlier run stopped the daemon and did not start it.
    daemon_stopped: bool,
}

impl Plan {
    fn read(config_path: &Path) -> anyhow::Result<Self> {
        let text = match std::fs::read_to_string(config_path) {
            Ok(text) => text,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => String::new(),
            Err(error) => {
                return Err(error).with_context(|| format!("reading {}", config_path.display()))
            }
        };
        let mut migrated: toml::Value = toml::from_str(&text)
            .with_context(|| format!("{} is not valid TOML", config_path.display()))?;
        let stripped = strip_removed_keys(&mut migrated);
        let home = std::env::var("HOME").unwrap_or_default();
        let config = Config::from_value(migrated.clone(), &home)
            .with_context(|| format!("{} cannot be migrated", config_path.display()))?;
        let database = resolve_config_path("database_path", &config.database_path)?;
        let log_dir = resolve_log_dir(&config, &database)?;
        let marker = database.with_file_name(MARKER_FILE);
        let plaintext = event_log::holds_unsealed_records(&log_dir)?;
        let daemon_stopped =
            std::fs::read_to_string(&marker).is_ok_and(|text| text.contains(MARKER_DAEMON_STOPPED));
        Ok(Self {
            config_path: config_path.to_path_buf(),
            migrated,
            stripped,
            config,
            resume: marker.exists(),
            database,
            log_dir,
            marker,
            plaintext,
            daemon_stopped,
        })
    }

    fn needs_store_upgrade(&self) -> bool {
        self.resume || self.plaintext
    }

    /// Keeps the old config beside the new one, once, then writes the migrated
    /// text through a temporary file. A config with nothing to remove is left alone.
    fn write_config(&self, copier: &dyn FileCopier, out: &mut dyn Write) -> anyhow::Result<()> {
        if self.stripped.is_empty() {
            return Ok(());
        }
        let backup = sibling(&self.config_path, CONFIG_BACKUP_SUFFIX);
        if !backup.exists() && self.config_path.exists() {
            backup::keep_file(copier, &self.config_path, &backup)
                .with_context(|| format!("could not back up {}", self.config_path.display()))?;
            writeln!(out, "kept your old config as {}", backup.display())?;
        }
        let text = toml::to_string_pretty(&self.migrated)?;
        let temp = sibling(&self.config_path, NEW_CONFIG_SUFFIX);
        let written = std::fs::File::create(&temp).and_then(|mut file| {
            file.write_all(text.as_bytes())
                .and_then(|()| file.sync_all())
        });
        written.with_context(|| format!("could not write {}", temp.display()))?;
        std::fs::rename(&temp, &self.config_path)
            .with_context(|| format!("could not replace {}", self.config_path.display()))?;
        for key in &self.stripped {
            writeln!(out, "removed {key} from {}", self.config_path.display())?;
        }
        Ok(())
    }
}

fn sibling(path: &Path, suffix: &str) -> PathBuf {
    let mut name = path.as_os_str().to_owned();
    name.push(suffix);
    PathBuf::from(name)
}

/// Runs the upgrade. Progress goes to `out`.
pub async fn run(options: &Options, env: &Env<'_>, out: &mut dyn Write) -> anyhow::Result<Outcome> {
    let plan = Plan::read(&options.config_path)?;
    if options.config_only || !plan.needs_store_upgrade() {
        let outcome = migrate_config_only(&plan, env.copier, out)?;
        // A kept backup is offered for deletion by any later run, with its own
        // confirmation.
        if !options.config_only && offer_backup_deletion(&plan, env, out)? {
            return Ok(Outcome::BackupDeleted);
        }
        return Ok(outcome);
    }
    if !options.assume_yes && !env.confirm.confirm(Question::Upgrade) {
        anyhow::bail!("the upgrade was not confirmed; nothing was changed");
    }
    tracing::info!("upgrade: stopping the daemon");
    let stopped = env.process.stop().context("could not stop liamd")?;
    // An earlier run may have stopped it and died before starting it again.
    let was_running = stopped || plan.daemon_stopped;
    let upgraded = rewrite_store(&plan, env, was_running, out).await;
    if was_running {
        tracing::info!("upgrade: restarting the daemon");
        if let Err(error) = env.process.start() {
            writeln!(out, "warning: {error:#}")?;
        }
    }
    upgraded?;
    let backup_deleted = offer_backup_deletion(&plan, env, out)?;
    Ok(Outcome::Upgraded { backup_deleted })
}

/// Asks whether to delete the plaintext backup, when one is there, and deletes
/// it on a yes. Returns whether it was deleted.
fn offer_backup_deletion(plan: &Plan, env: &Env<'_>, out: &mut dyn Write) -> anyhow::Result<bool> {
    let backup = backup::backup_dir(&plan.database);
    if !backup.exists() {
        return Ok(false);
    }
    if !env.confirm.confirm(Question::DeleteBackup) {
        writeln!(out, "the plaintext backup is kept in {}", backup.display())?;
        return Ok(false);
    }
    std::fs::remove_dir_all(&backup)
        .with_context(|| format!("could not delete {}", backup.display()))?;
    writeln!(out, "deleted the plaintext backup {}", backup.display())?;
    Ok(true)
}

fn migrate_config_only(
    plan: &Plan,
    copier: &dyn FileCopier,
    out: &mut dyn Write,
) -> anyhow::Result<Outcome> {
    if plan.stripped.is_empty() {
        writeln!(out, "nothing to upgrade")?;
        return Ok(Outcome::NothingToDo);
    }
    plan.write_config(copier, out)?;
    Ok(Outcome::ConfigMigrated(plan.stripped.clone()))
}

/// Writes the marker, which a rerun reads to resume and to restart a daemon this
/// upgrade stopped.
fn write_marker(plan: &Plan, daemon_stopped: bool) -> anyhow::Result<()> {
    let mut text = MARKER_TEXT.to_owned();
    if daemon_stopped {
        text.push_str(MARKER_DAEMON_STOPPED);
    }
    std::fs::write(&plan.marker, text).context("could not write the upgrade marker")
}

/// Everything that needs the store lock. The lock is released on return.
async fn rewrite_store(
    plan: &Plan,
    env: &Env<'_>,
    daemon_stopped: bool,
    out: &mut dyn Write,
) -> anyhow::Result<()> {
    let _lock = env.locker.lock(&plan.database)?;
    tracing::info!("upgrade: store lock taken");
    // Reading the key first stops a locked keychain before any file changes.
    event_log::ensure_master_key(&plan.log_dir, &plan.config.encryption, env.keychain)?;
    let backup = backup::backup_dir(&plan.database);
    let backup_exists = backup.exists();
    if !backup_exists {
        backup::check_space(env.disk, &plan.database, &plan.log_dir)?;
    }
    // Written before the long backup copy, so a crash from here on still tells
    // the rerun to restart the daemon.
    write_marker(plan, daemon_stopped)?;
    if backup_exists {
        writeln!(out, "keeping the existing backup in {}", backup.display())?;
    } else {
        let made = backup::make(env.copier, &plan.database, &plan.log_dir).inspect_err(|_| {
            if !plan.resume {
                let _ = std::fs::remove_file(&plan.marker);
            }
        })?;
        writeln!(out, "backed up the store to {}", made.display())?;
    }
    plan.write_config(env.copier, out)?;
    tracing::info!("upgrade: sealing the log");
    let sealed =
        encrypt_log::encrypt_log(&plan.config, &plan.database, &plan.log_dir, env.keychain).await?;
    writeln!(out, "sealed {} events", sealed.events_sealed)?;
    event_log::write_sealed_stamp(&plan.log_dir)?;
    tracing::info!("upgrade: rebuilding the database");
    env.rebuilder
        .rebuild(&plan.config, &plan.config_path)
        .await
        .context("the rebuild failed; rerun `liam rebuild --force`, then `liam upgrade`")?;
    let report = doctor::run(&plan.config_path, env.keychain, DaemonCheck::Skip).await;
    write!(out, "{}", report.render())?;
    anyhow::ensure!(
        report.passed(),
        "liam doctor found problems, so the upgrade is not finished and the plaintext backup \
         is kept:\n{}",
        report.render()
    );
    std::fs::remove_file(&plan.marker)?;
    Ok(())
}
