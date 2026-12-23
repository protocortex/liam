// SPDX-License-Identifier: Apache-2.0
//! `liam doctor`: checks that the config loads, the store opens, the key is
//! reachable, the log decrypts and, when asked, that the daemon answers.
//!
//! Each check reports on its own, and a check that cannot run says so rather
//! than passing. Nothing here writes to the store: a missing database or log is
//! reported as new, never created.

use std::path::Path;
use std::sync::Arc;
use std::time::Duration;

use anyhow::Context;
use futures_util::StreamExt;
use liam_log::crypto::{KeychainItems, REGISTRY_FILE};

use crate::config::{Config, DEFAULT_LOG_FILE};
use crate::embedder_start::unused_vectors_notice;
use crate::health::{probe_health, Health};
use crate::models::{
    arctic_download_in_progress, arctic_files_cached, ensure_local_available, local_cache_dir,
    resolve_config_path, resolve_log_dir, LOCAL_PROVIDER, NONE_PROVIDER,
};
use crate::upgrade::unresolved_failure;
use crate::{event_log, store_open};

/// How long doctor waits for the MCP handshake, long enough for a
/// socket-activated cold start.
const DAEMON_PROBE_WAIT: Duration = Duration::from_secs(5);

/// How recently a partial weights file must have grown to count as a download
/// under way.
const DOWNLOAD_RECENT: Duration = Duration::from_secs(120);

/// Where launchd sends the daemon's stderr before its own log opens.
const BOOT_LOG_FILE: &str = "~/.liam/logs/liamd.boot.log";

/// Whether the daemon is asked to answer. A caller that holds the store lock
/// has stopped the daemon, so it skips the check.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DaemonCheck {
    Skip,
    Probe,
}

#[derive(Debug)]
pub struct Check {
    pub name: &'static str,
    /// What was found, or why the check failed.
    pub result: Result<String, String>,
}

/// A finding that does not fail the doctor.
#[derive(Debug)]
pub struct Warning {
    pub name: &'static str,
    pub found: String,
}

#[derive(Debug, Default)]
pub struct Report {
    pub checks: Vec<Check>,
    pub warnings: Vec<Warning>,
}

impl Report {
    pub fn passed(&self) -> bool {
        self.checks.iter().all(|check| check.result.is_ok())
    }

    /// One line per check, failures marked, then one per warning.
    pub fn render(&self) -> String {
        let checks = self.checks.iter().map(|check| match &check.result {
            Ok(found) => format!("ok    {}: {found}\n", check.name),
            Err(why) => format!("FAIL  {}: {why}\n", check.name),
        });
        let warnings = self
            .warnings
            .iter()
            .map(|warning| format!("warn  {}: {}\n", warning.name, warning.found));
        checks.chain(warnings).collect()
    }

    /// Adds a failed check when an upgrade under `home` failed and is not resolved.
    pub fn check_upgrade(&mut self, home: &Path) {
        if let Some(why) = unresolved_failure(home) {
            self.checks.insert(
                0,
                Check {
                    name: "upgrade",
                    result: Err(why),
                },
            );
        }
    }

    fn record(&mut self, name: &'static str, result: anyhow::Result<String>) {
        let result = result.map_err(|error| format!("{error:#}"));
        self.checks.push(Check { name, result });
    }
}

/// Runs every check against the config at `config_path`. A config that does
/// not load stops the rest, because they all depend on it.
pub async fn run(
    config_path: &Path,
    keychain: &Arc<dyn KeychainItems>,
    daemon: DaemonCheck,
) -> Report {
    let mut report = Report::default();
    let config = Config::load(config_path)
        .with_context(|| format!("could not load {}", config_path.display()));
    let config = match config {
        Ok(config) => {
            report.record("config", Ok(format!("{} loads", config_path.display())));
            config
        }
        Err(error) => {
            report.record("config", Err(error));
            return report;
        }
    };
    tracing::debug!("doctor: config loaded");
    report.record("embedder", embedder_check(&config));
    report.record("store", check_store(&config).await);
    let log = check_log(&config, keychain).await;
    match log {
        Ok((key, records)) => {
            report.record("key", Ok(key));
            report.record("log", Ok(records));
        }
        Err(error) => report.record("log", Err(error)),
    }
    if daemon == DaemonCheck::Probe {
        report.record("daemon", check_daemon(&config).await);
    }
    report.warnings.extend(arctic_warning(&config));
    report.warnings.extend(unused_vectors_warning(&config));
    report
}

/// Warns when the store holds arctic vectors the provider none leaves unused.
fn unused_vectors_warning(config: &Config) -> Option<Warning> {
    let database = resolve_config_path("database_path", &config.database_path).ok()?;
    unused_vectors_notice(&database, config).map(|found| Warning {
        name: "embedder",
        found,
    })
}

/// The embedder line, or the error when the provider needs a feature this
/// build lacks.
fn embedder_check(config: &Config) -> anyhow::Result<String> {
    if config.embedder.provider == LOCAL_PROVIDER {
        ensure_local_available()?;
    }
    Ok(embedder_line(config))
}

fn embedder_line(config: &Config) -> String {
    let profile = config.embedder.resolved_profile().as_str();
    let provider = &config.embedder.provider;
    if provider == NONE_PROVIDER {
        format!("profile {profile} (provider {provider}, no model)")
    } else {
        format!(
            "profile {profile} (provider {provider}, model {})",
            config.embedder.model
        )
    }
}

/// Warns when the local embedder's weights are not cached yet. It is a warning
/// because the daemon fetches them in the background and serves keyword recall
/// meanwhile. A partial file touched recently is the only sign of a download
/// under way, so a stale one counts as missing.
fn arctic_warning(config: &Config) -> Option<Warning> {
    if config.embedder.provider != LOCAL_PROVIDER || ensure_local_available().is_err() {
        return None;
    }
    let cache_dir = local_cache_dir(config).ok()?;
    if arctic_files_cached(&cache_dir) {
        return None;
    }
    let found = if arctic_download_in_progress(&cache_dir, DOWNLOAD_RECENT) {
        "downloading, recall is keyword-only until it finishes"
    } else {
        "missing, liamd fetches it in the background, restart liamd if it stays missing"
    };
    Some(Warning {
        name: "arctic",
        found: found.to_owned(),
    })
}

async fn check_store(config: &Config) -> anyhow::Result<String> {
    let database = resolve_config_path("database_path", &config.database_path)?;
    if !database.exists() {
        return Ok(format!("{} does not exist yet", database.display()));
    }
    store_open::open_database(config, &database).await?;
    Ok(format!("{} opens", database.display()))
}

/// The key and what the log holds, read through that key.
async fn check_log(
    config: &Config,
    keychain: &Arc<dyn KeychainItems>,
) -> anyhow::Result<(String, String)> {
    let database = resolve_config_path("database_path", &config.database_path)?;
    let log_dir = resolve_log_dir(config, &database)?;
    if !log_dir.join(REGISTRY_FILE).is_file() {
        // Opening the registry would make one, and the check writes nothing.
        event_log::ensure_log_openable(&log_dir, true, event_log::Stamp::Skip)?;
        return Ok((
            "no key yet, the first start makes one".to_owned(),
            "no records yet".to_owned(),
        ));
    }
    let keys = event_log::open_key_registry_read_only(&log_dir, &config.encryption, keychain)?;
    let reader = event_log::log_reader(&log_dir, keys.as_ref())?;
    let mut records = reader.scan(None);
    let mut count = 0_u64;
    while let Some(record) = records.next().await {
        record.with_context(|| format!("record {} cannot be read", count + 1))?;
        count += 1;
    }
    Ok((
        "reachable".to_owned(),
        format!("{count} records read in {}", log_dir.display()),
    ))
}

async fn check_daemon(config: &Config) -> anyhow::Result<String> {
    let socket = resolve_config_path("socket_path", &config.socket_path)?;
    let health = probe_health(&socket, DAEMON_PROBE_WAIT)
        .await
        .with_context(|| format!("no daemon answers at {}", socket.display()))?;
    match health {
        Health::Ready => Ok("ready".to_owned()),
        Health::NotReady => anyhow::bail!(
            "accepting connections but not answering MCP; check {BOOT_LOG_FILE} and {DEFAULT_LOG_FILE}"
        ),
        Health::AtCapacity => Ok("answering, every session slot is taken".to_owned()),
    }
}
