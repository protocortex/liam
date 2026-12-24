// SPDX-License-Identifier: Apache-2.0
//! All daemon configuration in one TOML file. Missing file or key falls back to
//! defaults; unknown keys are rejected so typos fail loudly.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::time::Duration;

use liam_log::dedup::BloomConfig;
use liam_log::wal::WalConfig;
use liam_store::{Millis, RetentionPolicy, DEFAULT_READ_POOL_SIZE};
use serde::Deserialize;

mod admin;
mod archive;
mod consolidation;
mod deletion;
#[cfg(test)]
mod docs;
mod embedder;
mod encryption;
mod extraction;
mod metrics;
mod ranking;
mod summary;
mod tiering;

pub use admin::AdminConfig;
pub use archive::ArchiveConfig;
pub(crate) use consolidation::default_snapshot_dir;
pub use consolidation::ConsolidationConfig;
pub use deletion::DeletionConfig;
pub use embedder::{provider_line_present, EmbedderConfig, EmbedderProfile};
pub use encryption::{EncryptionConfig, MasterKeySource};
pub use extraction::{resolve_vocabulary, ExtractionConfig, PredicateOverride};
pub use metrics::{MetricsConfig, SinkKind};
pub use ranking::RankingConfig;
pub use summary::{
    SummaryConfig, DEFAULT_MAX_BASIS_IDS_RENDERED, DEFAULT_MIN_SUMMARY_SIMILARITY,
    MAX_SUMMARY_DEPTH,
};
pub use tiering::TieringConfig;

/// Producer ids starting with this are reserved for consolidation writes.
pub const RESERVED_PRODUCER_PREFIX: &str = "consolidation";

const REMOVED_ASK_SUFFICIENCY_CHECK_WARNING: &str =
    "ask_sufficiency_check was removed with the ask tool and is ignored: delete it from your \
     liam.toml";

const REMOVED_FULL_SYNTHESIS_MENTION_THRESHOLD_WARNING: &str =
    "gc.full_synthesis_mention_threshold was removed with the model-written entity pages and is \
     ignored: delete it from your liam.toml";

const REMOVED_FULL_SYNTHESIS_MAX_NEW_TOKENS_WARNING: &str =
    "gc.full_synthesis_max_new_tokens was removed with the model-written entity pages and is \
     ignored: delete it from your liam.toml";

const REMOVED_RERANKER_WARNING: &str =
    "the reranker was removed and the [reranker] section is ignored: delete it from your liam.toml";

const REMOVED_LLM_WARNING: &str =
    "the local generation model was removed and the [llm] section is ignored: delete it from \
     your liam.toml. You may also delete the old model file from the models directory, \
     which LIAM no longer reads";

/// Keys that chose a hosted or local model. A file that still sets one stops
/// the load, because ignoring it would silently run a different setup.
const REMOVED_MODEL_KEYS: [&[&str]; 6] = [
    &["hosted"],
    &["extraction", "provider"],
    &["extraction", "llm_enabled"],
    &["extraction", "llama_server_path"],
    &["extraction", "model_gguf"],
    &["summary", "provider"],
];

/// Tuning keys of the removed local model. They change nothing that runs, so
/// a file that still sets them loads and each is ignored with one warning.
const IGNORED_TUNING_KEYS: [&[&str]; 14] = [
    &["extraction", "extra_args"],
    &["extraction", "host"],
    &["extraction", "port"],
    &["extraction", "ctx_tokens"],
    &["extraction", "request_timeout_secs"],
    &["extraction", "start_timeout_secs"],
    &["extraction", "run_deadline_secs"],
    &["extraction", "ram_budget_mb"],
    &["extraction", "batch_events"],
    &["extraction", "max_batch_failures"],
    &["extraction", "llm_trust_factor"],
    &["extraction", "end_cues"],
    &["extraction", "min_confidence"],
    &["metrics", "model_calls_per_hour"],
];

#[derive(Debug, Clone, Deserialize)]
#[cfg_attr(test, derive(serde::Serialize))]
#[serde(default, deny_unknown_fields)]
pub struct Config {
    pub database_path: String,
    pub log_filter: String,
    /// The log file rotates before a write that would take it past this size.
    pub log_max_bytes: u64,
    /// Log files kept, the live one included. The oldest is deleted on rotation.
    pub log_keep_files: usize,
    /// The daemon's log file. Empty logs to stderr; a relative path is taken from
    /// the database's directory.
    pub log_file: String,
    pub embedding_dims: usize,
    pub gc: GcConfig,
    pub embedder: EmbedderConfig,
    /// The removed `[llm]` section. Kept so an old `liam.toml` still loads, since
    /// `deny_unknown_fields` would reject it. Its content is ignored, see
    /// `removed_llm_warning`.
    #[doc(hidden)]
    pub llm: Option<toml::Value>,
    /// Wall-clock cap on one batch of entity-page syntheses. The key keeps the
    /// name it had when `ask` shared it, so an existing `liam.toml` still loads.
    pub ask_timeout_secs: u64,
    /// Seconds `recall` may spend retrieving before it answers with a timeout.
    pub recall_timeout_secs: u64,
    /// The removed `ask_sufficiency_check` key. Kept so an old `liam.toml` still
    /// loads, since `deny_unknown_fields` would reject it. Its value is
    /// ignored, see `removed_ask_sufficiency_check_warning`.
    #[doc(hidden)]
    pub ask_sufficiency_check: Option<toml::Value>,
    /// Unix socket path for the multi-client listener. `~` is not
    /// meaningful to the socket API, so resolve it with `expand_tilde`
    /// before binding rather than passing this literally.
    pub socket_path: String,
    /// Independent connections `liam-store` holds open for reads; passed
    /// straight through to `GraphConfig::read_pool_size`. See that field's
    /// doc for why an in-memory database ignores this regardless of what is
    /// configured here.
    pub read_pool_size: usize,
    /// Ceiling on concurrent Unix-socket connections `transport::socket`'s
    /// accept loop holds open at once. Without a cap, an unbounded accept
    /// loop can exhaust file descriptors, so this is a real resource bound,
    /// not a nicety. A client over the cap gets an error and is closed. `0`
    /// is floored to 1 by the accept loop, which would otherwise reject
    /// everyone: see `transport::socket::floor_max_connections`.
    pub max_connections: usize,
    /// MCP client name to canonical producer id, plus the fallback id for a
    /// client this map does not name.
    pub producers: ProducersConfig,
    /// The event log every write goes through before it reaches the database.
    pub log: LogConfig,
    /// Deriving subject/predicate/object facts from the log. Off by default.
    pub extraction: ExtractionConfig,
    /// The snapshot, merge, probe and commit job that wraps maintenance.
    pub consolidation: ConsolidationConfig,
    /// The summary tree built over recorded nodes. Off by default.
    pub summary: SummaryConfig,
    /// Moving unused items' vectors out of the hot tier. Off by default.
    pub tiering: TieringConfig,
    /// How recorded verdicts move a hit's score.
    pub ranking: RankingConfig,
    /// Sealing the log's payloads so a delete can destroy their keys. Off by default.
    pub encryption: EncryptionConfig,
    /// How a delete behaves: its deadline and whether freed pages are zeroed.
    pub deletion: DeletionConfig,
    /// Who may call the admin tools.
    pub admin: AdminConfig,
    /// Moving old closed log partitions to another directory. Off by default.
    pub archive: ArchiveConfig,
    /// Metrics, their alert thresholds and where an alert is reported.
    pub metrics: MetricsConfig,
    /// The removed `[reranker]` section. Kept so an old `liam.toml` still
    /// loads, since `deny_unknown_fields` would reject it. Its content is
    /// ignored, see `removed_reranker_warning`.
    #[doc(hidden)]
    pub reranker: Option<toml::Value>,
    /// The config path `load` looked for and did not find, so the values are
    /// the built-in defaults. Never read from a file.
    #[serde(skip)]
    pub missing_file: Option<PathBuf>,
    /// The removed tuning keys the file set, dotted, in a fixed order. Taken
    /// out before the strict parse, see `ignored_tuning_keys_warning`.
    #[serde(skip)]
    pub ignored_tuning_keys: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Deserialize)]
#[cfg_attr(test, derive(serde::Serialize))]
#[serde(default, deny_unknown_fields)]
pub struct LogConfig {
    /// Where the log lives. Unset means `<database stem>.log` beside the
    /// database, see `default_log_dir`. A relative path is taken from the
    /// database's directory, not the working directory.
    pub dir: Option<String>,
    /// The open WAL segment is closed by the first write after it reaches this
    /// size, and the compactor then turns it into Parquet.
    pub wal_segment_max_bytes: u64,
    /// The open WAL segment is closed by the first write after it is this old,
    /// and the compactor then turns it into Parquet.
    pub wal_rotate_interval_secs: u64,
    /// False positive rate of the dedup filter in front of the hash index.
    pub bloom_fpr: f64,
}

#[derive(Debug, Clone, Deserialize)]
#[cfg_attr(test, derive(serde::Serialize))]
#[serde(default, deny_unknown_fields)]
pub struct GcConfig {
    /// `false` keeps every episode, whatever `episode_retention_days` says.
    pub expire_episodes: bool,
    pub episode_retention_days: i64,
    pub interval_hours: u64,
    pub reclaim: bool,
    pub run_on_start: bool,
    /// Ceiling on entity pages rebuilt per maintenance tick.
    pub max_resynth_per_tick: usize,
    /// The removed `full_synthesis_mention_threshold` key. Kept so an old
    /// `liam.toml` still loads, since `deny_unknown_fields` would reject it. Its
    /// value is ignored, see `Config::removed_gc_page_warnings`.
    #[doc(hidden)]
    pub full_synthesis_mention_threshold: Option<toml::Value>,
    /// The removed `full_synthesis_max_new_tokens` key, kept for the same reason.
    #[doc(hidden)]
    pub full_synthesis_max_new_tokens: Option<toml::Value>,
}

#[derive(Debug, Clone, Deserialize)]
#[cfg_attr(test, derive(serde::Serialize))]
#[serde(default, deny_unknown_fields)]
pub struct ProducersConfig {
    /// Producer id recorded for a connecting MCP client whose name is not a
    /// key in `clients`. Defaults to "unknown", the same fallback
    /// `nodes.producer` uses for a database predating producer tracking, so
    /// an unrecognised client looks the same as a pre-existing row.
    pub unknown_id: String,
    /// MCP client name to canonical producer id (each connection is
    /// resolved through this). Kept as its own field rather than flattened
    /// into `ProducersConfig` itself: a free-form map of arbitrary keys
    /// cannot carry `deny_unknown_fields`, since every key is unknown by
    /// design, so nesting it under a named key is what lets this struct, and
    /// every other section, keep that strictness.
    pub clients: HashMap<String, String>,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            database_path: DEFAULT_DATABASE_PATH.into(),
            log_filter: "info".into(),
            log_max_bytes: DEFAULT_LOG_MAX_BYTES,
            log_keep_files: DEFAULT_LOG_KEEP_FILES,
            log_file: DEFAULT_LOG_FILE.into(),
            embedding_dims: DEFAULT_EMBEDDING_DIMS,
            gc: GcConfig::default(),
            embedder: EmbedderConfig::default(),
            llm: None,
            ask_timeout_secs: 30,
            recall_timeout_secs: DEFAULT_RECALL_TIMEOUT_SECS,
            ask_sufficiency_check: None,
            socket_path: "~/.liam/liamd.sock".into(),
            read_pool_size: DEFAULT_READ_POOL_SIZE,
            max_connections: 16,
            producers: ProducersConfig::default(),
            log: LogConfig::default(),
            extraction: ExtractionConfig::default(),
            consolidation: ConsolidationConfig::default(),
            summary: SummaryConfig::default(),
            tiering: TieringConfig::default(),
            ranking: RankingConfig::default(),
            encryption: EncryptionConfig::default(),
            deletion: DeletionConfig::default(),
            admin: AdminConfig::default(),
            archive: ArchiveConfig::default(),
            metrics: MetricsConfig::default(),
            reranker: None,
            missing_file: None,
            ignored_tuning_keys: Vec::new(),
        }
    }
}

impl Default for LogConfig {
    fn default() -> Self {
        Self {
            dir: None,
            wal_segment_max_bytes: 8_388_608,
            wal_rotate_interval_secs: 300,
            bloom_fpr: 0.01,
        }
    }
}

impl LogConfig {
    /// Rejects values the log cannot run with, naming the key to fix.
    pub fn validate(&self) -> anyhow::Result<()> {
        // An empty path would put the log in the working directory.
        anyhow::ensure!(
            self.dir.as_deref().is_none_or(|dir| !dir.trim().is_empty()),
            "log.dir must not be empty; remove it to keep the log beside the database"
        );
        anyhow::ensure!(
            self.wal_segment_max_bytes > 0,
            "log.wal_segment_max_bytes must be at least 1"
        );
        // Zero would rotate the WAL on every append.
        anyhow::ensure!(
            self.wal_rotate_interval_secs > 0,
            "log.wal_rotate_interval_secs must be at least 1"
        );
        self.bloom().map(|_| ())
    }

    pub fn wal(&self) -> WalConfig {
        WalConfig {
            segment_max_bytes: self.wal_segment_max_bytes,
            rotate_interval_secs: self.wal_rotate_interval_secs,
        }
    }

    /// The dedup filter at the configured false positive rate, sized for the
    /// default item count.
    pub fn bloom(&self) -> anyhow::Result<BloomConfig> {
        BloomConfig::new(BloomConfig::default().expected_items(), self.bloom_fpr)
            .map_err(|error| anyhow::anyhow!("log.bloom_fpr is invalid: {error}"))
    }
}

impl ProducersConfig {
    /// A producer id may not take the tag consolidation writes under, or a
    /// client's writes would be mistaken for a rolled-back run's.
    pub fn validate(&self) -> anyhow::Result<()> {
        let ids = std::iter::once(&self.unknown_id).chain(self.clients.values());
        for id in ids {
            anyhow::ensure!(
                !id.to_lowercase().starts_with(RESERVED_PRODUCER_PREFIX),
                "producer id {id:?} must not start with {RESERVED_PRODUCER_PREFIX:?}: \
                 that prefix tags the daemon's own consolidation writes"
            );
        }
        Ok(())
    }
}

impl Default for ProducersConfig {
    fn default() -> Self {
        Self {
            unknown_id: "unknown".into(),
            clients: HashMap::new(),
        }
    }
}

impl GcConfig {
    /// Rejects values that would delete every episode or stop maintenance,
    /// naming the key to fix.
    pub fn validate(&self) -> anyhow::Result<()> {
        anyhow::ensure!(
            (MIN_EPISODE_RETENTION_DAYS..=MAX_EPISODE_RETENTION_DAYS)
                .contains(&self.episode_retention_days),
            "gc.episode_retention_days must be between {MIN_EPISODE_RETENTION_DAYS} and \
             {MAX_EPISODE_RETENTION_DAYS}, got {}: a retention of 0 or less would delete every \
             episode. Set {MAX_EPISODE_RETENTION_DAYS} to keep episodes for the longest allowed \
             time, or `gc.expire_episodes = false` to keep every episode",
            self.episode_retention_days
        );
        anyhow::ensure!(
            (MIN_GC_INTERVAL_HOURS..=MAX_GC_INTERVAL_HOURS).contains(&self.interval_hours),
            "gc.interval_hours must be between {MIN_GC_INTERVAL_HOURS} and \
             {MAX_GC_INTERVAL_HOURS}, got {}",
            self.interval_hours
        );
        Ok(())
    }
}

impl Default for GcConfig {
    fn default() -> Self {
        Self {
            expire_episodes: true,
            episode_retention_days: 30,
            interval_hours: 6,
            reclaim: true,
            run_on_start: false,
            max_resynth_per_tick: 5,
            full_synthesis_mention_threshold: None,
            full_synthesis_max_new_tokens: None,
        }
    }
}

/// Expands a leading `~` to `home`. A bare `~` becomes `home`; `~/rest`
/// becomes `{home}/rest`; anything else, including a path with no leading
/// `~`, is returned unchanged. Takes `home` explicitly rather than reading
/// `$HOME` itself, so this stays a pure function tests can exercise without
/// touching the process environment.
///
/// `socket_path` defaults to `~/.liam/liamd.sock`, and the socket API has no
/// notion of `~`, so a caller must resolve it through this (or an
/// equivalent) before using it as a filesystem path. Callers go through
/// `models::resolve_path_with_home`, which adds the missing-`HOME` check;
/// this stays the pure string half of that pair.
pub fn expand_tilde(path: &str, home: &str) -> String {
    if path == "~" {
        return home.to_string();
    }
    match path.strip_prefix("~/") {
        Some(rest) => format!("{home}/{rest}"),
        None => path.to_string(),
    }
}

/// `<database stem>.log` beside the database: the log directory used when the
/// config names none. Both binaries reach it through `models::resolve_log_dir`.
pub(crate) fn default_log_dir(database: &Path) -> PathBuf {
    let stem = database.file_stem().unwrap_or(database.as_os_str());
    let mut name = stem.to_owned();
    name.push(".log");
    database.with_file_name(name)
}

/// Fewest days an episode is kept; a smaller value would sweep every episode.
pub const MIN_EPISODE_RETENTION_DAYS: i64 = 1;

/// Most days an episode is kept (100 years); keeps the window in range.
pub const MAX_EPISODE_RETENTION_DAYS: i64 = 36_500;

/// Bounds on the hours between maintenance ticks. Zero is not a valid timer
/// period, and a year is the longest interval that still makes sense.
pub const MIN_GC_INTERVAL_HOURS: u64 = 1;
pub const MAX_GC_INTERVAL_HOURS: u64 = 8760;

const SECS_PER_HOUR: u64 = 3600;

/// Default vector width: the embedder (Snowflake arctic-embed-m-v2.0, int8
/// ONNX) truncated to 384 dims (MRL). See
/// `docs/specs/2026-11-06-embedder-speed-evaluation.md`.
pub const DEFAULT_EMBEDDING_DIMS: usize = 384;

/// Default seconds `recall` may spend retrieving.
pub const DEFAULT_RECALL_TIMEOUT_SECS: u64 = 10;
pub const DEFAULT_LOG_MAX_BYTES: u64 = 10 * 1024 * 1024;
pub const DEFAULT_LOG_KEEP_FILES: usize = 5;
pub const DEFAULT_LOG_FILE: &str = "~/.liam/logs/liamd.log";

/// The database and its event log live together in the data directory under
/// [`LIAM_DIR`], apart from the daemon's own logs.
pub const DEFAULT_DATABASE_PATH: &str = "~/.liam/data/liam.db";

/// The folder under the home directory that holds liam's config and state.
pub const LIAM_DIR: &str = ".liam";

/// The `liam.toml` that `liam setup` writes when none exists, compiled in so
/// the installed binary needs no file beside it.
pub const DEFAULT_CONFIG_TOML: &str = include_str!("default_config.toml");

/// The config file name read from [`LIAM_DIR`] when neither `--config` nor
/// `LIAM_CONFIG` says otherwise.
pub const DEFAULT_CONFIG: &str = "liam.toml";

/// Which config file to read: an explicit `--config` beats `LIAM_CONFIG`,
/// which beats `~/.liam/liam.toml`.
///
/// Lives here, rather than in either binary's argument parser, because
/// `liamd` and `liam` have to pick the SAME file. A CLI that resolved this
/// differently would fetch the models one config asks for while the daemon
/// booted from another, and the only symptom would be a download that
/// appears to have done nothing.
///
/// Takes the environment value as an argument rather than reading it here,
/// so the precedence stays a pure function. Environment variables are
/// process-global and `cargo test` runs a binary's tests in one process, so
/// a test that set `LIAM_CONFIG` would race every other test beside it. The
/// home folder is an argument for the same reason.
pub fn resolve_config_source(flag: Option<&Path>, env_config: Option<&str>, home: &str) -> PathBuf {
    if let Some(path) = flag {
        return path.to_path_buf();
    }
    match env_config {
        // An unset shell variable expands to the empty string in a launchd
        // plist or a wrapper script, so blank means absent, not a path to "".
        Some(path) if !path.is_empty() => PathBuf::from(path),
        _ => Path::new(home).join(LIAM_DIR).join(DEFAULT_CONFIG),
    }
}

impl Config {
    /// The default config with the mock embedder, for tests that need vectors
    /// without a model.
    #[cfg(test)]
    pub fn with_mock_embedder() -> Self {
        let mut config = Self::default();
        config.embedder.provider = crate::models::MOCK_PROVIDER.to_string();
        config
    }

    pub fn load(path: &Path) -> anyhow::Result<Self> {
        let home = std::env::var("HOME").unwrap_or_default();
        Self::load_with_home(path, &home)
    }

    /// `load` with the home directory passed in, so `~` expansion is testable
    /// without mutating the process environment.
    fn load_with_home(path: &Path, home: &str) -> anyhow::Result<Self> {
        let exists = path.try_exists().map_err(|error| {
            anyhow::anyhow!(
                "could not check whether the config file {} exists: {error}",
                path.display()
            )
        })?;
        if !exists {
            let mut config = Self::from_value(toml::from_str(DEFAULT_CONFIG_TOML)?, home)?;
            config.missing_file = Some(path.to_path_buf());
            return Ok(config);
        }
        let text = std::fs::read_to_string(path)?;

        // Parse into a permissive `toml::Value` first so we can name a removed
        // key with a helpful error before the strict parse below rejects it as
        // just another unknown field. We check the parsed value rather than
        // matching on toml's error string: error text is not part of the
        // crate's stability contract, so a string match would silently stop
        // catching this the next time the `toml` dependency is upgraded.
        let value = toml::from_str(&text).map_err(|error| {
            anyhow::anyhow!(
                "could not parse the config file {}: {error}",
                path.display()
            )
        })?;
        Self::from_value(value, home)
    }

    /// The config a parsed file describes, checked the way `load` checks it.
    pub fn from_value(mut value: toml::Value, home: &str) -> anyhow::Result<Self> {
        reject_removed_model_keys(&value)?;
        let ignored_tuning_keys = take_ignored_tuning_keys(&mut value);
        let provider_line_present = provider_line_present(&value);
        let mut config: Self = value.try_into()?;
        config.ignored_tuning_keys = ignored_tuning_keys;
        config.embedder.validate(provider_line_present)?;
        config.validate_recall_timeout()?;
        config.encryption.expand_paths(home)?;
        config.archive.expand_paths(home)?;
        config.log.validate()?;
        anyhow::ensure!(
            config.log_max_bytes >= 1,
            "log_max_bytes must be at least 1"
        );
        anyhow::ensure!(
            config.log_keep_files >= 1,
            "log_keep_files must be at least 1"
        );
        config.gc.validate()?;
        config.producers.validate()?;
        config.extraction.validate()?;
        config.consolidation.validate()?;
        config.summary.validate()?;
        config.tiering.validate()?;
        config.ranking.validate()?;
        config.encryption.validate()?;
        config.deletion.validate()?;
        config.admin.validate()?;
        config.archive.validate()?;
        config.metrics.validate()?;
        Ok(config)
    }

    /// The first request after a quiet spell waits up to `FIRST_USE_LOAD_WAIT`
    /// for the adaptive model, so a recall deadline at or below it could never
    /// see the model.
    fn validate_recall_timeout(&self) -> anyhow::Result<()> {
        let wait = crate::models::FIRST_USE_LOAD_WAIT.as_secs();
        anyhow::ensure!(
            self.embedder.resolved_profile() != EmbedderProfile::Adaptive
                || self.recall_timeout_secs > wait,
            "recall_timeout_secs = {} must be above {wait} under embedder.profile = \"adaptive\", \
             because the first recall waits up to {wait} s for the model to load",
            self.recall_timeout_secs
        );
        Ok(())
    }

    /// The warning to log at start when the config still has a `[reranker]`
    /// section, which no longer does anything.
    pub fn removed_reranker_warning(&self) -> Option<&'static str> {
        removed_key(&self.reranker, REMOVED_RERANKER_WARNING)
    }

    /// The warning to log at start when the config still has the removed
    /// `ask_sufficiency_check` key.
    pub fn removed_ask_sufficiency_check_warning(&self) -> Option<&'static str> {
        removed_key(
            &self.ask_sufficiency_check,
            REMOVED_ASK_SUFFICIENCY_CHECK_WARNING,
        )
    }

    /// The warning to log at start when the config still has an `[llm]`
    /// section, which no longer does anything.
    pub fn removed_llm_warning(&self) -> Option<&'static str> {
        removed_key(&self.llm, REMOVED_LLM_WARNING)
    }

    /// The warning to log at start naming every removed local model tuning key
    /// the config still sets, or none when it sets none.
    pub fn ignored_tuning_keys_warning(&self) -> Option<String> {
        (!self.ignored_tuning_keys.is_empty()).then(|| {
            format!(
                "the local generation model was removed and these keys are ignored: delete them \
                 from your liam.toml: {}",
                self.ignored_tuning_keys.join(", ")
            )
        })
    }

    /// The warnings to log at start for each removed `[gc]` key the config
    /// still sets, one per key, in a fixed order.
    pub fn removed_gc_page_warnings(&self) -> Vec<&'static str> {
        [
            removed_key(
                &self.gc.full_synthesis_mention_threshold,
                REMOVED_FULL_SYNTHESIS_MENTION_THRESHOLD_WARNING,
            ),
            removed_key(
                &self.gc.full_synthesis_max_new_tokens,
                REMOVED_FULL_SYNTHESIS_MAX_NEW_TOKENS_WARNING,
            ),
        ]
        .into_iter()
        .flatten()
        .collect()
    }

    /// Every warning to log at start for a removed key the config still sets,
    /// one per key, in a fixed order.
    pub fn removed_key_warnings(&self) -> Vec<String> {
        [
            self.removed_reranker_warning(),
            self.embedder.removed_device_warning(),
            self.archive.removed_enabled_warning(),
            self.removed_ask_sufficiency_check_warning(),
            self.removed_llm_warning(),
            self.summary.unused_keys_warning(),
        ]
        .into_iter()
        .flatten()
        .chain(self.removed_gc_page_warnings())
        .map(str::to_owned)
        .chain(self.ignored_tuning_keys_warning())
        .collect()
    }

    /// The warning to log at start when no config file was found, so the
    /// built-in default config is in effect.
    pub fn missing_config_warning(&self) -> Option<String> {
        let path = self.missing_file.as_deref()?;
        let looked_in = std::path::absolute(path).unwrap_or_else(|_| path.to_path_buf());
        Some(format!(
            "no config file at {}, so liamd runs with the built-in default config. \
             Point at a config with --config <path> \
             or the LIAM_CONFIG environment variable",
            looked_in.display()
        ))
    }

    pub fn gc_policy(&self) -> RetentionPolicy {
        let mut policy =
            RetentionPolicy::keep("episode", Millis::days(self.gc.episode_retention_days))
                .without_reclaim_unless(self.gc.reclaim)
                .sparing_recent_writes();
        if !self.gc.expire_episodes {
            policy.rules.clear();
        }
        policy
    }

    pub fn gc_interval(&self) -> Duration {
        Duration::from_secs(self.gc.interval_hours.saturating_mul(SECS_PER_HOUR))
    }
}

/// Fails when the file sets any removed hosted or local model key, naming all
/// of them in the order of `REMOVED_MODEL_KEYS`.
fn reject_removed_model_keys(value: &toml::Value) -> anyhow::Result<()> {
    let set: Vec<String> = REMOVED_MODEL_KEYS
        .iter()
        .filter(|path| {
            path.iter()
                .try_fold(value, |table, key| table.get(key))
                .is_some()
        })
        .map(|path| path.join("."))
        .collect();
    anyhow::ensure!(
        set.is_empty(),
        "{} removed: arctic is the only model and extraction uses rules only. \
         Delete from your liam.toml",
        set.iter()
            .map(|key| format!("{key} was"))
            .collect::<Vec<_>>()
            .join(", ")
    );
    Ok(())
}

/// Removes every ignored tuning key from the parsed file and returns the
/// dotted names of those it held, so the strict parse does not reject them.
fn take_ignored_tuning_keys(value: &mut toml::Value) -> Vec<String> {
    take_keys(value, &IGNORED_TUNING_KEYS)
}

/// Removes each key in `paths` that the parsed file holds and returns their
/// dotted names, in the order of `paths`.
fn take_keys(value: &mut toml::Value, paths: &[&[&str]]) -> Vec<String> {
    paths
        .iter()
        .filter(|path| {
            let (last, parents) = path.split_last().expect("a key path is never empty");
            parents
                .iter()
                .try_fold(&mut *value, |table, key| table.get_mut(key))
                .and_then(toml::Value::as_table_mut)
                .is_some_and(|table| table.remove(*last).is_some())
        })
        .map(|path| path.join("."))
        .collect()
}

/// The warning for a removed key that is still set. Its value is never read:
/// the key only has to load, since `deny_unknown_fields` would reject it.
fn removed_key(value: &Option<toml::Value>, warning: &'static str) -> Option<&'static str> {
    value.as_ref().map(|_| warning)
}

// Small ergonomic shim so config reads naturally.
trait ReclaimExt {
    fn without_reclaim_unless(self, reclaim: bool) -> Self;
}
impl ReclaimExt for RetentionPolicy {
    fn without_reclaim_unless(self, reclaim: bool) -> Self {
        if reclaim {
            self
        } else {
            self.without_reclaim()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_config_source_defaults_to_the_liam_folder_in_the_home() {
        // Arrange
        let home = "/home/ada";

        // Act
        let source = resolve_config_source(None, None, home);

        // Assert
        assert_eq!(source, PathBuf::from("/home/ada/.liam/liam.toml"));
    }

    fn load_text(text: &str, home: &str) -> anyhow::Result<Config> {
        let dir = tempfile::TempDir::new().unwrap();
        let path = dir.path().join("liam.toml");
        std::fs::write(&path, text).unwrap();
        Config::load_with_home(&path, home)
    }

    #[test]
    fn a_retention_below_one_day_is_refused_at_load() {
        for days in [0, -1] {
            // Arrange
            let text = format!("[gc]\nepisode_retention_days = {days}\n");

            // Act
            let error = load_text(&text, "/home/alice").unwrap_err().to_string();

            // Assert
            assert!(error.contains("gc.episode_retention_days"), "{error}");
        }
    }

    #[test]
    fn a_retention_above_the_maximum_is_refused_at_load() {
        for days in [MAX_EPISODE_RETENTION_DAYS + 1, i64::MAX] {
            // Arrange
            let text = format!("[gc]\nepisode_retention_days = {days}\n");

            // Act
            let error = load_text(&text, "/home/alice").unwrap_err().to_string();

            // Assert
            assert!(error.contains("gc.episode_retention_days"), "{error}");
            assert!(error.contains("36500"), "{error}");
        }
    }

    #[test]
    fn a_retention_of_the_maximum_loads() {
        // Arrange
        let text = format!("[gc]\nepisode_retention_days = {MAX_EPISODE_RETENTION_DAYS}\n");

        // Act
        let config = load_text(&text, "/home/alice").unwrap();

        // Assert
        assert_eq!(config.gc.episode_retention_days, MAX_EPISODE_RETENTION_DAYS);
    }

    #[test]
    fn a_retention_of_one_day_loads() {
        // Arrange
        let text = "[gc]\nepisode_retention_days = 1\n";

        // Act
        let config = load_text(text, "/home/alice").unwrap();

        // Assert
        assert_eq!(config.gc.episode_retention_days, 1);
    }

    #[test]
    fn expiry_is_on_unless_the_config_turns_it_off() {
        // Arrange
        let off: Config = toml::from_str("[gc]\nexpire_episodes = false\n").unwrap();

        // Act
        let (default_rules, off_rules) = (
            Config::default().gc_policy().rules.len(),
            off.gc_policy().rules.len(),
        );

        // Assert
        assert_eq!((default_rules, off_rules), (1, 0));
    }

    #[test]
    fn an_interval_outside_one_to_8760_hours_is_refused_at_load() {
        for hours in [0, MAX_GC_INTERVAL_HOURS + 1] {
            // Arrange
            let text = format!("[gc]\ninterval_hours = {hours}\n");

            // Act
            let error = load_text(&text, "/home/alice").unwrap_err().to_string();

            // Assert
            assert!(error.contains("gc.interval_hours"), "{error}");
        }
    }

    #[test]
    fn an_interval_at_either_end_of_the_range_loads() {
        for hours in [MIN_GC_INTERVAL_HOURS, MAX_GC_INTERVAL_HOURS] {
            // Arrange
            let text = format!("[gc]\ninterval_hours = {hours}\n");

            // Act
            let config = load_text(&text, "/home/alice").unwrap();

            // Assert
            assert_eq!(config.gc_interval(), Duration::from_secs(hours * 3600));
        }
    }

    #[test]
    fn a_reranker_section_loads_and_yields_one_removal_warning() {
        // Arrange
        let text = "[reranker]\nmodel = \"bge-reranker-v2-m3\"\npool_cap = 16\n";

        // Act
        let config = load_text(text, "/home/alice").unwrap();

        // Assert
        let warning = config.removed_reranker_warning().unwrap();
        assert!(warning.contains("reranker was removed"), "{warning}");
        assert!(warning.contains("delete it"), "{warning}");
    }

    #[test]
    fn a_removed_ask_sufficiency_check_key_loads_and_yields_one_removal_warning() {
        for value in ["true", "false"] {
            // Arrange
            let text = format!("ask_sufficiency_check = {value}\n");

            // Act
            let config = load_text(&text, "/home/alice").unwrap();

            // Assert
            let warning = config.removed_ask_sufficiency_check_warning().unwrap();
            assert!(
                warning.contains("ask_sufficiency_check was removed"),
                "{warning}"
            );
            assert!(warning.contains("delete it"), "{warning}");
        }
    }

    #[test]
    fn a_config_without_the_ask_sufficiency_check_key_has_no_removal_warning() {
        // Act
        let loaded = load_text("[gc]\n", "/home/alice").unwrap();

        // Assert
        assert_eq!(loaded.removed_ask_sufficiency_check_warning(), None);
        assert_eq!(
            Config::default().removed_ask_sufficiency_check_warning(),
            None
        );
    }

    #[test]
    fn a_missing_config_file_yields_one_warning_naming_the_path_and_the_fix() {
        // Arrange
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("absent.toml");

        // Act
        let config = Config::load_with_home(&path, "/home/alice").unwrap();

        // Assert
        let warning = config.missing_config_warning().unwrap();
        assert!(warning.contains(&*path.to_string_lossy()), "{warning}");
        assert!(warning.contains("built-in default config"), "{warning}");
        assert!(warning.contains("--config"), "{warning}");
        assert!(warning.contains("LIAM_CONFIG"), "{warning}");
    }

    #[test]
    fn a_config_path_that_cannot_be_checked_is_an_error_not_a_missing_file() {
        // Arrange: a path below a regular file, which the OS refuses to look up
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("plain");
        std::fs::write(&file, "").unwrap();
        let path = file.join("liam.toml");

        // Act
        let result = Config::load_with_home(&path, "/home/alice");

        // Assert
        let message = result.unwrap_err().to_string();
        assert!(message.contains("could not check"), "{message}");
    }

    #[test]
    fn a_present_config_file_yields_no_missing_file_warning() {
        // Arrange
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("liam.toml");
        std::fs::write(&path, "").unwrap();

        // Act
        let config = Config::load_with_home(&path, "/home/alice").unwrap();

        // Assert
        assert_eq!(config.missing_config_warning(), None);
    }

    #[test]
    fn a_non_table_reranker_value_loads_and_yields_the_removal_warning() {
        // Arrange
        let text = "reranker = \"none\"\n";

        // Act
        let config = load_text(text, "/home/alice").unwrap();

        // Assert
        let warning = config.removed_reranker_warning().unwrap();
        assert!(warning.contains("[reranker] section"), "{warning}");
    }

    #[test]
    fn a_config_without_a_reranker_section_has_no_removal_warning() {
        // Act
        let loaded = load_text("[gc]\n", "/home/alice").unwrap();

        // Assert
        assert_eq!(loaded.removed_reranker_warning(), None);
        assert!(Config::default().reranker.is_none());
        assert_eq!(Config::default().removed_reranker_warning(), None);
    }

    /// Writes `contents` to a fresh, uniquely-named temp file so tests exercise
    /// the real `Config::load` file-reading path without touching the repo's
    /// `liam.toml`. The counter plus pid keeps filenames unique across the
    /// parallel threads `cargo test` runs within one process.
    fn write_temp_toml(contents: &str) -> std::path::PathBuf {
        use std::sync::atomic::{AtomicU64, Ordering};
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let unique = COUNTER.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "liam-daemon-config-test-{}-{unique}.toml",
            std::process::id()
        ));
        std::fs::write(&path, contents).expect("write temp config fixture");
        path
    }

    #[test]
    fn recall_timeout_defaults_to_ten_seconds() {
        // Arrange
        let path = write_temp_toml("");

        // Act
        let c = Config::load(&path).expect("empty config parses");

        // Assert
        assert_eq!(Config::default().recall_timeout_secs, 10);
        assert_eq!(c.recall_timeout_secs, 10);
    }

    #[test]
    fn an_explicit_recall_timeout_round_trips() {
        // Arrange
        let path = write_temp_toml("recall_timeout_secs = 3\n");

        // Act
        let c = Config::load(&path).expect("config with the key parses");

        // Assert
        assert_eq!(c.recall_timeout_secs, 3);
    }

    #[test]
    fn the_adaptive_profile_rejects_a_recall_timeout_the_first_load_can_outlast() {
        for timeout in [1, crate::models::FIRST_USE_LOAD_WAIT.as_secs()] {
            // Arrange
            let path = write_temp_toml(&format!(
                "recall_timeout_secs = {timeout}\n[embedder]\nprofile = \"adaptive\"\nprovider = \"mock\"\n"
            ));

            // Act
            let error = Config::load(&path).unwrap_err().to_string();

            // Assert
            assert!(error.contains("recall_timeout_secs"), "{error}");
            assert!(error.contains("embedder.profile"), "{error}");
        }
    }

    #[test]
    fn the_adaptive_profile_accepts_a_recall_timeout_above_the_first_load_wait() {
        // Arrange
        let timeout = crate::models::FIRST_USE_LOAD_WAIT.as_secs() + 1;
        let path = write_temp_toml(&format!(
            "recall_timeout_secs = {timeout}\n[embedder]\nprofile = \"adaptive\"\nprovider = \"mock\"\n"
        ));

        // Act
        let loaded = Config::load(&path);

        // Assert
        assert_eq!(loaded.unwrap().recall_timeout_secs, timeout);
    }

    #[test]
    fn the_other_profiles_accept_a_short_recall_timeout() {
        // Arrange
        let path = write_temp_toml(
            "recall_timeout_secs = 1\n[embedder]\nprofile = \"hybrid\"\nprovider = \"mock\"\n",
        );

        // Act
        let loaded = Config::load(&path);

        // Assert
        assert_eq!(loaded.unwrap().recall_timeout_secs, 1);
    }

    #[test]
    fn the_compiled_in_default_loads_and_selects_no_embedder() {
        // Arrange
        let home = tempfile::tempdir().unwrap();
        let path = home.path().join("liam.toml");
        std::fs::write(&path, DEFAULT_CONFIG_TOML).unwrap();

        // Act
        let c = Config::load_with_home(&path, "/home/alice").expect("the default must load");

        // Assert
        assert_eq!(c.embedder.provider, "none");
        assert_eq!(c.embedder.resolved_profile(), EmbedderProfile::ModelFree);
        assert_eq!(c.database_path, DEFAULT_DATABASE_PATH);
        assert_eq!(c.log.dir.as_deref(), Some("~/.liam/data/log"));
        assert!(c.missing_file.is_none());
        assert!(!DEFAULT_CONFIG_TOML.contains("mock"));
    }

    #[test]
    fn a_config_that_names_no_embedder_is_model_free() {
        // Act
        let loaded = load_text("[gc]\n", "/home/alice").unwrap();

        // Assert
        assert_eq!(loaded.embedder.provider, "none");
        assert_eq!(
            loaded.embedder.resolved_profile(),
            EmbedderProfile::ModelFree
        );
        assert_eq!(Config::default().embedder.provider, "none");
    }

    #[test]
    fn both_shipped_configs_say_how_to_opt_in_to_arctic_above_the_provider_line() {
        for (name, text) in [
            ("default_config.toml", DEFAULT_CONFIG_TOML),
            ("liam.toml", include_str!("../../../liam.toml")),
        ] {
            // Arrange
            let lines: Vec<&str> = text.lines().collect();
            let provider = lines
                .iter()
                .position(|line| line.starts_with("provider") && line.contains("\"none\""))
                .unwrap_or_else(|| panic!("{name} ships provider = \"none\""));

            // Act
            let comment = lines[provider - 1];

            // Assert
            assert!(comment.starts_with('#'), "{name}: {comment}");
            assert!(
                comment.contains("provider = \"local\""),
                "{name}: {comment}"
            );
            assert!(comment.contains("profile"), "{name}: {comment}");
            assert!(
                lines.iter().any(|line| line.starts_with("# profile = ")),
                "{name} keeps the commented profile line"
            );
        }
    }

    #[test]
    fn a_missing_config_file_loads_the_same_paths_as_the_compiled_in_default() {
        // Arrange
        let home = tempfile::tempdir().unwrap();
        let present = home.path().join("liam.toml");
        std::fs::write(&present, DEFAULT_CONFIG_TOML).unwrap();
        let absent = home.path().join("absent.toml");

        // Act
        let from_file = Config::load_with_home(&present, "/home/alice").unwrap();
        let from_missing = Config::load_with_home(&absent, "/home/alice").unwrap();

        // Assert
        assert_eq!(from_missing.log.dir, from_file.log.dir);
        assert_eq!(from_missing.database_path, from_file.database_path);
        assert_eq!(from_missing.socket_path, from_file.socket_path);
        assert_eq!(from_missing.log_file, from_file.log_file);
        assert_eq!(from_missing.missing_file, Some(absent));
    }

    #[test]
    fn shipped_liam_toml_parses() {
        // WHY: `deny_unknown_fields` plus TOML's table scoping (a top-level key
        // written after a `[table]` header belongs to that table) make it easy to
        // ship a config the daemon rejects at startup. Parsing the real file in
        // CI catches that before an operator does.
        let path = std::path::Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../liam.toml"));
        let c = Config::load(path).expect("shipped liam.toml must parse");
        assert_eq!(c.ask_timeout_secs, 30);
        assert!(c.removed_ask_sufficiency_check_warning().is_none());
        assert_eq!(c.socket_path, "~/.liam/liamd.sock");
        assert_eq!(c.database_path, DEFAULT_DATABASE_PATH);
        assert_eq!(c.read_pool_size, 2);
        assert_eq!(c.max_connections, 16);
        assert_eq!(c.producers.unknown_id, "unknown");
        assert_eq!(
            c.producers.clients.get("ai-notetaker"),
            Some(&"notetaker".to_string())
        );
    }

    const OLD_LLM_SECTION: &str = "[llm]\nprovider = \"llama-cpp\"\n\
        model = \"Qwen/Qwen2.5-1.5B-Instruct-GGUF\"\ngguf_file = \"qwen2.5-1.5b-instruct-q4_k_m.gguf\"\n\
        cache_dir = \"~/.liam/models\"\ndevice = \"auto\"\nwarmup = true\nidle_unload_secs = 300\n\
        context_tokens = 8192\nmax_concurrent_generations = 0\ntokenizer_model = \"Qwen/Qwen2.5\"\n";

    #[test]
    fn an_old_llm_section_loads_and_yields_one_removal_warning() {
        // Arrange
        let text = format!("[embedder]\nprovider = \"mock\"\n\n{OLD_LLM_SECTION}");

        // Act
        let config = load_text(&text, "/home/alice").unwrap();

        // Assert
        let warning = config.removed_llm_warning().unwrap();
        assert!(warning.contains("[llm] section is ignored"), "{warning}");
        assert!(warning.contains("delete it"), "{warning}");
        let all = config.removed_key_warnings();
        assert_eq!(all.iter().filter(|w| w.contains("[llm]")).count(), 1);
        assert_eq!(all.len(), 1, "{all:?}");
    }

    #[test]
    fn a_config_without_an_llm_section_has_no_llm_warning() {
        // Act
        let loaded = load_text("[gc]\n", "/home/alice").unwrap();

        // Assert
        assert_eq!(loaded.removed_llm_warning(), None);
        assert!(loaded.removed_key_warnings().is_empty());
        assert!(Config::default().removed_key_warnings().is_empty());
    }

    #[test]
    fn every_removed_key_gives_its_own_warning_in_a_fixed_order() {
        // Arrange
        let text = "ask_sufficiency_check = true\n[reranker]\nmodel = \"x\"\n\
                    [embedder]\ndevice = \"cpu\"\n\
                    [llm]\nwarmup = true\n\
                    [gc]\nfull_synthesis_mention_threshold = 1\nfull_synthesis_max_new_tokens = 2\n";

        // Act
        let warnings = load_text(text, "/home/alice")
            .unwrap()
            .removed_key_warnings();

        // Assert
        let leads: Vec<&str> = [
            "the reranker was removed",
            "embedder.device was removed",
            "ask_sufficiency_check was removed",
            "the local generation model was removed",
            "gc.full_synthesis_mention_threshold was removed",
            "gc.full_synthesis_max_new_tokens was removed",
        ]
        .to_vec();
        assert_eq!(warnings.len(), leads.len(), "{warnings:?}");
        for (warning, lead) in warnings.iter().zip(leads) {
            assert!(
                warning.starts_with(lead),
                "{warning} should start with {lead}"
            );
        }
    }

    #[test]
    fn max_resynth_per_tick_defaults_to_five() {
        let c = Config::default();
        assert_eq!(c.gc.max_resynth_per_tick, 5);
    }

    #[test]
    fn max_resynth_per_tick_override_is_used() {
        // Given an explicit override in the [gc] table
        let path = write_temp_toml("[gc]\nmax_resynth_per_tick = 12\n");

        // When loaded
        let c = Config::load(&path).expect("config with gc.max_resynth_per_tick must parse");

        // Then the configured value is used
        assert_eq!(c.gc.max_resynth_per_tick, 12);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn removed_page_keys_load_and_each_yields_one_removal_warning() {
        // Arrange
        let text =
            "[gc]\nfull_synthesis_mention_threshold = 16\nfull_synthesis_max_new_tokens = 1024\n";

        // Act
        let config = load_text(text, "/home/alice").unwrap();

        // Assert
        let warnings = config.removed_gc_page_warnings();
        assert_eq!(warnings.len(), 2, "{warnings:?}");
        assert!(warnings[0].contains("gc.full_synthesis_mention_threshold was removed"));
        assert!(warnings[1].contains("gc.full_synthesis_max_new_tokens was removed"));
        assert!(
            warnings.iter().all(|w| w.contains("delete it")),
            "{warnings:?}"
        );
    }

    #[test]
    fn a_single_removed_page_key_yields_only_its_own_warning() {
        // Arrange / Act
        let config =
            load_text("[gc]\nfull_synthesis_max_new_tokens = 64\n", "/home/alice").unwrap();

        // Assert
        let warnings = config.removed_gc_page_warnings();
        assert_eq!(warnings.len(), 1, "{warnings:?}");
        assert!(warnings[0].contains("gc.full_synthesis_max_new_tokens"));
    }

    #[test]
    fn a_config_without_the_removed_page_keys_has_no_removal_warning() {
        // Arrange / Act
        let loaded = load_text("[gc]\nmax_resynth_per_tick = 3\n", "/home/alice").unwrap();

        // Assert
        assert!(loaded.removed_gc_page_warnings().is_empty());
        assert!(Config::default().removed_gc_page_warnings().is_empty());
        assert_eq!(loaded.gc.max_resynth_per_tick, 3);
    }

    #[test]
    fn producers_table_maps_client_names_to_producer_ids() {
        // Given a config with `[producers]` entries
        let path = write_temp_toml(
            "[producers]\n\
             unknown_id = \"guest\"\n\
             \n\
             [producers.clients]\n\
             claude-code = \"claude\"\n\
             ai-notetaker = \"notetaker\"\n",
        );

        // When loaded
        let c = Config::load(&path).expect("config with producers must parse");

        // Then the mapping is available and maps the names given
        assert_eq!(c.producers.unknown_id, "guest");
        assert_eq!(
            c.producers.clients.get("claude-code").map(String::as_str),
            Some("claude")
        );
        assert_eq!(
            c.producers.clients.get("ai-notetaker").map(String::as_str),
            Some("notetaker")
        );
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn shipped_liam_toml_has_ai_notetaker_producer_entry() {
        // Given the real shipped liam.toml
        let path = std::path::Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../liam.toml"));

        // When loaded
        let c = Config::load(path).expect("shipped liam.toml must parse");

        // Then it maps the ai-notetaker client to the notetaker producer
        assert_eq!(
            c.producers.clients.get("ai-notetaker"),
            Some(&"notetaker".to_string())
        );
    }

    #[test]
    fn unknown_key_under_producers_still_fails_loudly() {
        // Given an unknown key directly under `[producers]` (not nested
        // under `producers.clients`, whose keys are arbitrary by design).
        // Proves `deny_unknown_fields` still guards `ProducersConfig` even
        // though `clients` itself accepts any key.
        let path = write_temp_toml("[producers]\nbogus = \"x\"\n");

        // When loaded
        let err = Config::load(&path).expect_err("unknown key under [producers] must be rejected");

        // Then it still fails loudly
        let message = err.to_string();
        assert!(message.contains("bogus"), "message: {message}");
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn unknown_top_level_key_still_fails_loudly() {
        // Given an unexpected top-level key
        let path = write_temp_toml("bogus_top_level_key = true\n");

        // When loaded
        let err = Config::load(&path).expect_err("unknown top-level key must be rejected");

        // Then it still fails loudly, confirming adding `producers` did not
        // weaken `deny_unknown_fields` on the rest of the config
        let message = err.to_string();
        assert!(
            message.contains("bogus_top_level_key"),
            "message: {message}"
        );
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn the_built_in_database_default_lives_under_the_home_directory() {
        // Given no config file at all, which is what an installed daemon
        // gets before anyone writes one
        let c = Config::default();

        // Then the database lands somewhere stable rather than relative to
        // whatever directory the process happened to start in. A relative
        // default scatters a separate store per working directory, and under
        // a supervisor it resolves against `/`, which is read-only.
        assert_eq!(c.database_path, "~/.liam/data/liam.db");
        assert!(
            c.database_path.starts_with('~'),
            "the default must be home-relative so it survives any working directory"
        );
    }

    #[test]
    fn tilde_prefixed_socket_path_expands_to_the_given_home_directory() {
        // Given a socket path containing `~`
        // When resolved (against a home this test controls, not $HOME)
        // Then it expands to that home directory
        assert_eq!(
            expand_tilde("~/.liam/liamd.sock", "/home/alice"),
            "/home/alice/.liam/liamd.sock"
        );
    }

    #[test]
    fn a_bare_tilde_expands_to_home_itself() {
        assert_eq!(expand_tilde("~", "/home/alice"), "/home/alice");
    }

    #[test]
    fn a_path_without_a_leading_tilde_is_unchanged() {
        assert_eq!(
            expand_tilde("/var/run/liamd.sock", "/home/alice"),
            "/var/run/liamd.sock"
        );
    }

    #[test]
    fn a_default_config_filters_the_log_at_info() {
        // Arrange / Act
        let c = Config::default();

        // Assert
        assert_eq!(c.log_filter, "info");
    }

    #[test]
    fn the_log_rotation_defaults_are_ten_megabytes_and_five_files() {
        // Arrange / Act
        let c = Config::default();

        // Assert
        assert_eq!(c.log_max_bytes, 10_485_760);
        assert_eq!(c.log_keep_files, 5);
    }

    #[test]
    fn the_log_rotation_keys_can_be_overridden() {
        // Arrange
        let path = write_temp_toml("log_max_bytes = 2048\nlog_keep_files = 3\n");

        // Act
        let c = Config::load(&path).expect("rotation keys must parse");

        // Assert
        assert_eq!(c.log_max_bytes, 2048);
        assert_eq!(c.log_keep_files, 3);
    }

    #[test]
    fn a_zero_log_keep_files_is_refused_naming_the_key() {
        // Arrange
        let path = write_temp_toml("log_keep_files = 0\n");

        // Act
        let error = Config::load(&path).expect_err("zero kept files must be rejected");

        // Assert
        assert!(error.to_string().contains("log_keep_files"), "{error}");
    }

    // ---- [log] ----

    #[test]
    fn a_config_with_no_log_section_gets_every_log_default() {
        // Arrange: a file that never mentions [log]
        let path = write_temp_toml("[gc]\n");

        // Act
        let c = Config::load(&path).expect("a config without [log] must parse");

        // Assert: all four keys fall back to their documented defaults
        assert_eq!(c.log.dir, None);
        assert_eq!(c.log.wal_segment_max_bytes, 8_388_608);
        assert_eq!(c.log.wal_rotate_interval_secs, 300);
        assert_eq!(c.log.bloom_fpr, 0.01);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn a_log_section_with_one_key_keeps_the_defaults_of_the_others() {
        // Arrange
        let path = write_temp_toml("[log]\nwal_rotate_interval_secs = 60\n");

        // Act
        let c = Config::load(&path).expect("a partial [log] must parse");

        // Assert
        assert_eq!(c.log.wal_rotate_interval_secs, 60);
        assert_eq!(c.log.wal_segment_max_bytes, 8_388_608);
        assert_eq!(c.log.bloom_fpr, 0.01);
        assert_eq!(c.log.dir, None);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn every_log_key_can_be_overridden() {
        // Arrange
        let path = write_temp_toml(
            "[log]\ndir = \"/var/liam/events\"\nwal_segment_max_bytes = 1048576\n\
             wal_rotate_interval_secs = 30\nbloom_fpr = 0.001\n",
        );

        // Act
        let c = Config::load(&path).expect("a full [log] must parse");

        // Assert
        assert_eq!(c.log.dir.as_deref(), Some("/var/liam/events"));
        assert_eq!(c.log.wal_segment_max_bytes, 1_048_576);
        assert_eq!(c.log.wal_rotate_interval_secs, 30);
        assert_eq!(c.log.bloom_fpr, 0.001);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn an_unknown_key_under_log_fails_loudly_naming_the_key() {
        // Arrange: a typo of wal_segment_max_bytes
        let path = write_temp_toml("[log]\nwal_segment_max_byte = 1024\n");

        // Act
        let error = Config::load(&path).expect_err("an unknown [log] key must be rejected");

        // Assert
        let message = error.to_string();
        assert!(
            message.contains("wal_segment_max_byte"),
            "message: {message}"
        );
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn a_bloom_fpr_outside_zero_and_one_is_rejected_naming_the_key() {
        for bad in ["0.0", "1.0", "-0.5", "1.5", "nan"] {
            // Arrange
            let path = write_temp_toml(&format!("[log]\nbloom_fpr = {bad}\n"));

            // Act
            let error = Config::load(&path)
                .expect_err(&format!("bloom_fpr = {bad} must be rejected at load"));

            // Assert
            let message = error.to_string();
            assert!(message.contains("log.bloom_fpr"), "{bad}: {message}");
            let _ = std::fs::remove_file(&path);
        }
    }

    #[test]
    fn a_zero_wal_segment_size_is_rejected_naming_the_key() {
        // Arrange
        let path = write_temp_toml("[log]\nwal_segment_max_bytes = 0\n");

        // Act
        let error = Config::load(&path).expect_err("a zero segment size must be rejected");

        // Assert
        let message = error.to_string();
        assert!(message.contains("log.wal_segment_max_bytes"), "{message}");
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn a_zero_rotation_interval_is_rejected_naming_the_key() {
        // Arrange: zero would rotate the WAL on every append
        let path = write_temp_toml("[log]\nwal_rotate_interval_secs = 0\n");

        // Act
        let error = Config::load(&path).expect_err("a zero rotation interval must be rejected");

        // Assert
        let message = error.to_string();
        assert!(
            message.contains("log.wal_rotate_interval_secs"),
            "{message}"
        );
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn the_default_log_config_is_valid() {
        LogConfig::default()
            .validate()
            .expect("the shipped defaults must pass their own validation");
    }

    #[test]
    fn the_default_log_directory_is_a_sibling_named_after_the_database_stem() {
        for (database, log_dir) in [
            ("/data/work.db", "/data/work.log"),
            ("liam.db", "liam.log"),
            ("/home/alice/.liam/liam.db", "/home/alice/.liam/liam.log"),
            ("/data/store", "/data/store.log"),
        ] {
            assert_eq!(
                default_log_dir(Path::new(database)),
                PathBuf::from(log_dir),
                "database {database}"
            );
        }
    }

    #[test]
    fn the_default_layout_puts_data_logs_and_the_socket_under_the_liam_directory() {
        // Arrange
        let shipped = std::path::Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../liam.toml"));
        let config = Config::load_with_home(shipped, "/home/alice").unwrap();
        let database = PathBuf::from(expand_tilde(&config.database_path, "/home/alice"));

        // Act
        let log_dir =
            crate::models::resolve_log_dir_with_home(&config, &database, "/home/alice").unwrap();

        // Assert
        assert_eq!(database, PathBuf::from("/home/alice/.liam/data/liam.db"));
        assert_eq!(log_dir, PathBuf::from("/home/alice/.liam/data/log"));
        assert_eq!(config.socket_path, "~/.liam/liamd.sock");
        assert_eq!(config.embedder.cache_dir, "~/.liam/models");
    }

    #[test]
    fn the_shipped_liam_toml_documents_the_log_section_with_the_defaults() {
        // Arrange
        let path = std::path::Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../liam.toml"));
        let text = std::fs::read_to_string(path).expect("read shipped liam.toml");

        // Act
        let c = Config::load(path).expect("shipped liam.toml must parse");

        // Assert: the section is present, names every key, and does not drift
        // from the built-in defaults
        assert!(
            text.contains("[log]"),
            "liam.toml must carry a [log] section"
        );
        for key in [
            "dir",
            "wal_segment_max_bytes",
            "wal_rotate_interval_secs",
            "bloom_fpr",
        ] {
            assert!(
                text.lines()
                    .any(|line| { line.trim_start_matches('#').trim_start().starts_with(key) }),
                "liam.toml must document log.{key}"
            );
        }
        assert_eq!(
            c.log,
            LogConfig {
                dir: Some("~/.liam/data/log".into()),
                ..LogConfig::default()
            }
        );
    }

    #[test]
    fn the_configuration_page_log_rows_carry_the_code_defaults() {
        // Arrange
        let text = crate::config::docs::read_root(crate::config::docs::CONFIGURATION_PAGE);
        let defaults = LogConfig::default();

        // Act
        let row = |key: &str| {
            let prefix = format!("| `log.{key}` | ");
            let line = text
                .lines()
                .find(|line| line.starts_with(&prefix))
                .unwrap_or_else(|| {
                    panic!(
                        "{} must have a row for log.{key}",
                        crate::config::docs::CONFIGURATION_PAGE
                    )
                });
            line[prefix.len()..]
                .split('|')
                .next()
                .unwrap()
                .trim()
                .to_string()
        };

        // Assert
        assert_eq!(
            row("wal_segment_max_bytes"),
            format!("`{}`", defaults.wal_segment_max_bytes)
        );
        assert_eq!(
            row("wal_rotate_interval_secs"),
            format!("`{}`", defaults.wal_rotate_interval_secs)
        );
        assert_eq!(row("bloom_fpr"), format!("`{}`", defaults.bloom_fpr));
        assert!(defaults.dir.is_none());
        assert_eq!(
            row("dir"),
            "`<database stem>.log` beside the database",
            "the unset default is the derived directory"
        );
    }

    #[test]
    fn an_empty_log_dir_is_rejected_naming_the_key() {
        for empty in ["\"\"", "\"  \""] {
            // Arrange
            let path = write_temp_toml(&format!("[log]\ndir = {empty}\n"));

            // Act
            let error = Config::load(&path).expect_err("an empty log.dir must be rejected");

            // Assert
            assert!(error.to_string().contains("log.dir"), "{empty}: {error}");
            let _ = std::fs::remove_file(&path);
        }
    }

    #[test]
    fn the_log_section_hands_its_values_to_the_wal_and_the_filter() {
        // Arrange
        let log = LogConfig {
            wal_segment_max_bytes: 1234,
            wal_rotate_interval_secs: 56,
            bloom_fpr: 0.05,
            ..LogConfig::default()
        };

        // Act
        let wal = log.wal();
        let bloom = log.bloom().unwrap();

        // Assert
        assert_eq!(wal.segment_max_bytes, 1234);
        assert_eq!(wal.rotate_interval_secs, 56);
        assert_eq!(bloom.false_positive_rate(), 0.05);
        assert_eq!(
            bloom.expected_items(),
            BloomConfig::default().expected_items()
        );
    }

    #[test]
    fn a_config_with_no_hosted_or_local_model_keys_loads() {
        // Arrange
        let text = "[extraction]\nenabled = true\n";

        // Act
        let config = load_text(text, "/home/alice");

        // Assert
        assert!(config.is_ok(), "{:?}", config.err());
    }

    #[test]
    fn every_removed_model_key_set_at_once_is_named_in_one_error() {
        // Arrange
        let text = "[hosted]\nenabled = false\n[extraction]\nprovider = \"local\"\n\
                    model_gguf = \"m.gguf\"\nllm_enabled = false\n\
                    llama_server_path = \"/bin/llama-server\"\n[summary]\nprovider = \"local\"\n";

        // Act
        let error = load_text(text, "/home/alice").unwrap_err().to_string();

        // Assert
        for key in REMOVED_MODEL_KEYS.map(|path| path.join(".")) {
            assert!(error.contains(&format!("{key} was")), "{key}: {error}");
        }
    }

    #[test]
    fn each_removed_model_key_stops_the_load_and_is_named_in_the_error() {
        let cases = [
            ("[hosted]\nenabled = false\n", "hosted"),
            (
                "[extraction]\nprovider = \"local\"\n",
                "extraction.provider",
            ),
            (
                "[extraction]\nllm_enabled = false\n",
                "extraction.llm_enabled",
            ),
            (
                "[extraction]\nllama_server_path = \"/bin/llama-server\"\n",
                "extraction.llama_server_path",
            ),
            (
                "[extraction]\nmodel_gguf = \"m.gguf\"\n",
                "extraction.model_gguf",
            ),
            ("[summary]\nprovider = \"local\"\n", "summary.provider"),
        ];
        for (text, key) in cases {
            // Arrange: each case sets only its own removed key.

            // Act
            let error = load_text(text, "/home/alice").unwrap_err().to_string();

            // Assert
            assert!(
                error.contains(&format!("{key} was removed")),
                "{key}: {error}"
            );
        }
    }

    #[test]
    fn removed_tuning_keys_load_and_one_warning_names_every_one_set() {
        // Arrange
        let text = "[extraction]\nhost = \"127.0.0.1\"\nport = 0\nctx_tokens = 4096\n\
                    extra_args = [\"--threads\", \"4\"]\nmax_events_per_run = 7\n\
                    [metrics]\nmodel_calls_per_hour = 1000.0\n";

        // Act
        let config = load_text(text, "/home/alice").unwrap();

        // Assert
        assert_eq!(config.extraction.max_events_per_run, 7);
        let warning = config.ignored_tuning_keys_warning().unwrap();
        for key in [
            "extraction.host",
            "extraction.port",
            "extraction.ctx_tokens",
            "extraction.extra_args",
            "metrics.model_calls_per_hour",
        ] {
            assert!(warning.contains(key), "{key}: {warning}");
        }
        assert!(!warning.contains("extraction.batch_events"), "{warning}");
        let all = config.removed_key_warnings();
        assert_eq!(all, vec![warning]);
    }

    #[test]
    fn every_removed_tuning_key_loads_and_is_named_in_the_warning() {
        for path in IGNORED_TUNING_KEYS {
            // Arrange
            let (table, key) = (path[0], path[1]);
            let text = format!("[{table}]\n{key} = 1\n");

            // Act
            let config = load_text(&text, "/home/alice").unwrap();

            // Assert
            let warning = config.ignored_tuning_keys_warning().unwrap();
            assert!(warning.contains(&path.join(".")), "{warning}");
        }
    }

    #[test]
    fn a_config_without_tuning_keys_has_no_tuning_warning() {
        // Act
        let config = load_text("[extraction]\nenabled = true\n", "/home/alice").unwrap();

        // Assert
        assert_eq!(config.ignored_tuning_keys_warning(), None);
    }
}
