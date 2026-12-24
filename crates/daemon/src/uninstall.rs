// SPDX-License-Identifier: Apache-2.0
//! `liam uninstall`: removes the job, the binaries the install receipt names,
//! and what liam generated under `~/.liam`, and with a purge the data and the
//! master key too.
//!
//! Every dependency arrives through [`UninstallEnv`], so the steps run against
//! a temporary home and fakes in tests.

use std::io::{BufRead, Write};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

use anyhow::Context;
use liam_log::crypto::KeychainItems;

use crate::claude_plugin;
use crate::config::{
    expand_tilde, MasterKeySource, DEFAULT_CONFIG, DEFAULT_DATABASE_PATH, LIAM_DIR,
};
use crate::event_log::{remove_key_copy, KeyLocation, KEYCHAIN_ACCOUNT, KEYCHAIN_SERVICE};
use crate::receipt::{self, InstallMethod, Receipt};
use crate::service::launchd::CommandRunner;
use crate::service::ServiceManager;
use crate::setup::{encryption_of, home_is_real_home, key_file_of, SetupLock};

/// Everything uninstall touches, so a test can replace each of them.
pub struct UninstallEnv<'a> {
    pub home: &'a Path,
    pub service: &'a dyn ServiceManager,
    pub keychain: &'a Arc<dyn KeychainItems>,
    /// Whether stdin is a terminal; the purge question is only asked then.
    pub stdin_is_terminal: bool,
    pub input: &'a Mutex<dyn BufRead + Send>,
    pub out: &'a Mutex<dyn Write + Send>,
    /// Runs the `claude` CLI to remove the plugin.
    pub claude: &'a dyn CommandRunner,
    /// The longest uninstall waits for the setup lock.
    pub lock_wait: Duration,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct UninstallOptions {
    /// Also delete the data, the master key and `~/.liam`, without asking.
    pub purge: bool,
}

const LIAM_FILES: [&str; 3] = ["liamd.sock", "install.toml", "models"];
const LOG_DIR: &str = "logs";
const BINARIES: [&str; 2] = ["liam", "liamd"];

const PURGE_WARNING: &str = "Purging deletes everything stored in liam, including the encryption key, and cannot be undone.";
const PURGE_QUESTION: &str = "Also purge your data? [y/N] ";

/// Refuses a `HOME` that is not the user's own home folder, because uninstall
/// acts on the real launchd job and Keychain item, whatever `HOME` says.
pub fn ensure_real_home(home: &Path, passwd_home: Option<&Path>) -> anyhow::Result<()> {
    match passwd_home {
        Some(real) if home_is_real_home(home, real) => Ok(()),
        Some(real) => anyhow::bail!(
            "HOME is {} but your home folder is {}; uninstall removes the real launchd job and \
             Keychain key, so run it with HOME set to {}",
            home.display(),
            real.display(),
            real.display()
        ),
        None => anyhow::bail!(
            "HOME is {} and your home folder could not be found, so uninstall will not touch \
             the real launchd job and Keychain key",
            home.display()
        ),
    }
}

/// What a purge deletes and what it has to leave alone.
struct Purge {
    key: KeyLocation,
    kept: Vec<String>,
}

/// Runs every removal. Missing items count as done, so a second run succeeds.
pub fn uninstall(env: &UninstallEnv<'_>, options: UninstallOptions) -> anyhow::Result<()> {
    if !env.home.join(LIAM_DIR).exists() {
        return uninstall_leftovers(env, options);
    }
    tracing::info!("uninstall step: lock");
    let lock = SetupLock::acquire(env.home, env.lock_wait)?;
    tracing::info!("uninstall step: receipt");
    let receipt = receipt::read(env.home)?;
    if let Some(warning) = &receipt.warning {
        say(env, &format!("warning: {warning}"));
    }
    tracing::info!("uninstall step: purge decision");
    let purge = options.purge || ask_purge(env);
    let purge = if purge { Some(plan_purge(env)?) } else { None };

    tracing::info!("uninstall step: job");
    env.service
        .remove()
        .context("could not remove the liam job")?;
    tracing::info!("uninstall step: claude plugin");
    claude_plugin::remove(env.claude, env.out);
    tracing::info!("uninstall step: binaries");
    remove_binaries(env, receipt.receipt.as_ref())?;
    tracing::info!("uninstall step: generated files");
    let liam = env.home.join(LIAM_DIR);
    for name in LIAM_FILES.iter().copied().chain([LOG_DIR]) {
        remove_path(&liam.join(name))?;
    }

    let Some(Purge { key, kept }) = purge else {
        say(env, "liam is uninstalled. Your data and key are kept; run `liam uninstall --purge` to delete them.");
        return Ok(());
    };
    tracing::info!("uninstall step: key");
    if !matches!(&key, KeyLocation::File(path) if !path.exists()) {
        remove_key_copy(key, env.keychain)?;
    }
    tracing::info!("uninstall step: purge folder");
    remove_folder_holding(lock, &liam, remove_path)?;
    if kept.is_empty() {
        say(
            env,
            "liam is uninstalled and your data and key are deleted.",
        );
    } else {
        say(env, "liam is uninstalled and the key is deleted.");
        for line in kept {
            say(env, &line);
        }
    }
    Ok(())
}

/// Removes the folder with `remove` and only then releases the setup lock, so
/// a setup that starts meanwhile waits instead of writing into a folder that is
/// being deleted.
fn remove_folder_holding(
    lock: SetupLock,
    liam: &Path,
    remove: impl FnOnce(&Path) -> anyhow::Result<()>,
) -> anyhow::Result<()> {
    let result = remove(liam);
    drop(lock);
    result
}

/// Uninstall when `~/.liam` is gone: the job and the Keychain key can outlive
/// it. Nothing is created, so there is no lock and no receipt.
fn uninstall_leftovers(env: &UninstallEnv<'_>, options: UninstallOptions) -> anyhow::Result<()> {
    tracing::info!("uninstall step: purge decision");
    let purge = options.purge || ask_purge(env);
    tracing::info!("uninstall step: job");
    let job_found = env.service.is_loaded().unwrap_or_else(|error| {
        tracing::warn!(%error, "could not tell whether the liam job is loaded");
        false
    });
    env.service
        .remove()
        .context("could not remove the liam job")?;
    tracing::info!("uninstall step: claude plugin");
    claude_plugin::remove(env.claude, env.out);
    let key_found = purge && keychain_has_key(env);
    if purge {
        tracing::info!("uninstall step: key");
        remove_key_copy(KeyLocation::Keychain, env.keychain)?;
    }
    if !job_found && !key_found {
        say(env, "liam is not installed, nothing to remove.");
        return Ok(());
    }
    if job_found {
        say(env, "removed the liam job.");
    }
    if key_found {
        say(env, "removed the liam key.");
    }
    Ok(())
}

fn keychain_has_key(env: &UninstallEnv<'_>) -> bool {
    match env.keychain.read(KEYCHAIN_SERVICE, KEYCHAIN_ACCOUNT) {
        Ok(key) => key.is_some(),
        Err(error) => {
            tracing::warn!(%error, "could not look for the liam key in the keychain");
            false
        }
    }
}

fn say(env: &UninstallEnv<'_>, line: &str) {
    let mut out = env.out.lock().unwrap_or_else(PoisonError::into_inner);
    if writeln!(out, "{line}").is_err() {
        tracing::debug!("uninstall output could not be written");
    }
}

/// Warns, then asks on a terminal. No terminal, no answer or anything but a
/// yes is a No.
fn ask_purge(env: &UninstallEnv<'_>) -> bool {
    if !env.stdin_is_terminal {
        return false;
    }
    say(env, PURGE_WARNING);
    {
        let mut out = env.out.lock().unwrap_or_else(PoisonError::into_inner);
        if write!(out, "{PURGE_QUESTION}")
            .and_then(|()| out.flush())
            .is_err()
        {
            tracing::debug!("the purge question could not be written");
        }
    }
    let mut answer = String::new();
    let mut input = env.input.lock().unwrap_or_else(PoisonError::into_inner);
    input.read_line(&mut answer).is_ok()
        && matches!(answer.trim().to_lowercase().as_str(), "y" | "yes")
}

/// What a purge removes, from the config's `[encryption]` section and
/// `database_path`. A missing config means the defaults. Read before anything
/// is removed, so a config that cannot be read stops a purge early.
fn plan_purge(env: &UninstallEnv<'_>) -> anyhow::Result<Purge> {
    let liam = env.home.join(LIAM_DIR);
    let path = liam.join(DEFAULT_CONFIG);
    let text = match std::fs::read_to_string(&path) {
        Ok(text) => text,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => String::new(),
        Err(error) => {
            return Err(error).with_context(|| format!("could not read {}", path.display()))
        }
    };
    let home = env.home.to_str().context("the home path is not UTF-8")?;
    let encryption = encryption_of(&text, &path, home)?;
    let key = match encryption.source() {
        MasterKeySource::Keychain => KeyLocation::Keychain,
        MasterKeySource::File => KeyLocation::File(key_file_of(&encryption, env.home)),
    };
    Ok(Purge {
        key,
        kept: kept_by_purge(&liam, &text, home),
    })
}

/// Lines naming data a purge of `liam` leaves in place: the target of a
/// symlinked `~/.liam`, or a database stored outside it.
fn kept_by_purge(liam: &Path, config_text: &str, home: &str) -> Vec<String> {
    if let Ok(target) = std::fs::read_link(liam) {
        return vec![format!(
            "{} is a link, so only the link was removed; your data in {} was kept.",
            liam.display(),
            target.display()
        )];
    }
    let configured = config_text
        .parse::<toml::Table>()
        .ok()
        .and_then(|table| table.get("database_path")?.as_str().map(str::to_owned))
        .unwrap_or_else(|| DEFAULT_DATABASE_PATH.to_owned());
    let database = PathBuf::from(expand_tilde(&configured, home));
    if database.starts_with(liam) {
        return Vec::new();
    }
    vec![format!(
        "your database {} is outside {}, so it was kept.",
        database.display(),
        liam.display()
    )]
}

/// Removes `liam` and `liamd` from the receipt's `bin_dir` for a script
/// install. Without a usable receipt no binary is touched.
fn remove_binaries(env: &UninstallEnv<'_>, receipt: Option<&Receipt>) -> anyhow::Result<()> {
    let Some(receipt) = receipt else {
        say(
            env,
            "There is no install receipt, so the liam binaries are left in place.",
        );
        return Ok(());
    };
    match receipt.method {
        InstallMethod::Homebrew => {
            say(env, "liam was installed with Homebrew; run `brew uninstall liam` to remove its binaries.");
        }
        InstallMethod::Script => {
            anyhow::ensure!(
                receipt.bin_dir.is_absolute(),
                "the install receipt names the relative folder {}, so no binary is removed",
                receipt.bin_dir.display()
            );
            for name in BINARIES {
                remove_path(&receipt.bin_dir.join(name))?;
            }
        }
    }
    Ok(())
}

/// Removes a file or a folder tree; absent already is success.
fn remove_path(path: &Path) -> anyhow::Result<()> {
    let result = match std::fs::symlink_metadata(path) {
        Ok(meta) if meta.is_dir() => std::fs::remove_dir_all(path),
        Ok(_) => std::fs::remove_file(path),
        Err(error) => Err(error),
    };
    match result {
        Ok(()) => Ok(()),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(error) => Err(error).with_context(|| format!("could not remove {}", path.display())),
    }
}

#[cfg(test)]
mod tests;
