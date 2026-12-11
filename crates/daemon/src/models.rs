// SPDX-License-Identifier: Apache-2.0
//! Config path resolution and model construction, shared by `liamd` and `liam`.
//!
//! The daemon calls these at startup to build what it serves with. The CLI
//! calls the same functions from `liam setup` to download and verify
//! those models ahead of time. Sharing them is the point: a fetch that
//! resolved a cache directory or a model id differently from the
//! daemon would report success and still leave the daemon unable to start.
//!
//! Every loader here is synchronous, so the CLI needs no async runtime to
//! drive them.

use std::path::PathBuf;
use std::sync::Arc;

use async_trait::async_trait;
use liam_model::{Embedder, MockEmbedder, ModelError, NoticeCaller, TextKind};
use liam_store::{ContentEmbedder, EmbedError};

use crate::config::{self, Config};
use crate::memory_relief::FreedMemory;

mod local_backend;
mod on_demand;

pub use on_demand::{AfterLoad, EmbedGuard, FIRST_USE_LOAD_WAIT, LOAD_RETRY_COOLDOWN};

/// Expands `~` in a configured path. Nothing below the config layer
/// understands a home directory: the socket API would create a directory
/// literally named `~`, libSQL would create a database inside one, and the
/// model loaders would download gigabytes into one.
///
/// A tilde path with no `HOME` set is an error rather than a default,
/// because the silent version is worse than useless: an empty home turns
/// `~/.liam/liamd.sock` into `/.liam/liamd.sock`, at the filesystem root,
/// which fails later with a permission error naming a path the operator
/// never configured. Sparse environments are a real case here, since a
/// launchd job only has the variables its plist declares.
///
/// `key` names the config field so the error tells the operator which line
/// to fix rather than making them guess which path was at fault.
pub fn resolve_config_path(key: &str, value: &str) -> anyhow::Result<std::path::PathBuf> {
    let home = std::env::var("HOME").unwrap_or_default();
    Ok(std::path::PathBuf::from(resolve_path_with_home(
        key, value, &home,
    )?))
}

/// The same rule as `resolve_config_path`, yielding a `String` because the
/// model loaders take `&str` paths rather than `Path`, and taking `home` as an
/// argument so it is testable without mutating the process environment (which
/// would race the other tests in this binary).
pub fn resolve_path_with_home(key: &str, value: &str, home: &str) -> anyhow::Result<String> {
    if home.is_empty() && value.starts_with('~') {
        anyhow::bail!(
            "{key} is {value:?} but HOME is not set, so `~` cannot be expanded. \
             Set HOME, or write an absolute {key} in your config."
        );
    }
    Ok(config::expand_tilde(value, home))
}

/// The directory of the event log for the database at `database`: `[log] dir`
/// when set, else the default beside the database. The configured one has `~`
/// expanded and, when relative, is taken from the database's directory so the
/// log does not move with the working directory. `liamd` and `liam rebuild`
/// both go through this so they open the same log.
pub fn resolve_log_dir(config: &Config, database: &std::path::Path) -> anyhow::Result<PathBuf> {
    let home = std::env::var("HOME").unwrap_or_default();
    resolve_log_dir_with_home(config, database, &home)
}

/// `resolve_log_dir` with `home` passed in, so it is testable without
/// mutating the process environment.
pub(crate) fn resolve_log_dir_with_home(
    config: &Config,
    database: &std::path::Path,
    home: &str,
) -> anyhow::Result<PathBuf> {
    match &config.log.dir {
        Some(dir) => {
            let dir = PathBuf::from(resolve_path_with_home("log.dir", dir, home)?);
            Ok(match database.parent() {
                Some(parent) if dir.is_relative() => parent.join(dir),
                _ => dir,
            })
        }
        None => Ok(config::default_log_dir(database)),
    }
}

/// The daemon's log file for the database at `database`, or `None` when
/// `log_file` is empty and the log goes to stderr. Resolved like the log
/// directory: `~` expanded, and a relative path taken from the database's
/// directory.
pub fn resolve_log_file(
    config: &Config,
    database: &std::path::Path,
) -> anyhow::Result<Option<PathBuf>> {
    let home = std::env::var("HOME").unwrap_or_default();
    resolve_log_file_with_home(config, database, &home)
}

fn resolve_log_file_with_home(
    config: &Config,
    database: &std::path::Path,
    home: &str,
) -> anyhow::Result<Option<PathBuf>> {
    if config.log_file.is_empty() {
        return Ok(None);
    }
    let file = PathBuf::from(resolve_path_with_home("log_file", &config.log_file, home)?);
    Ok(Some(match database.parent() {
        Some(parent) if file.is_relative() => parent.join(file),
        _ => file,
    }))
}

/// The archive directory for `dir`, taken as configured (`~` already expanded).
/// A relative `dir` is taken from the database's directory, as the log is, so
/// the daemon and `liam stats` read the same archive.
pub fn resolve_archive_dir(dir: &str, database: &std::path::Path) -> PathBuf {
    let dir = PathBuf::from(dir);
    match database.parent() {
        Some(parent) if dir.is_relative() => parent.join(dir),
        _ => dir,
    }
}

/// The directory consolidation runs keep their snapshots in: `[consolidation]
/// snapshot_dir` when set, else the default beside the database. Resolved like
/// the log directory, so `liamd` and `liam consolidate` agree.
pub fn resolve_snapshot_dir(
    config: &Config,
    database: &std::path::Path,
) -> anyhow::Result<PathBuf> {
    let home = std::env::var("HOME").unwrap_or_default();
    resolve_snapshot_dir_with_home(config, database, &home)
}

fn resolve_snapshot_dir_with_home(
    config: &Config,
    database: &std::path::Path,
    home: &str,
) -> anyhow::Result<PathBuf> {
    match &config.consolidation.snapshot_dir {
        Some(dir) => {
            let dir = PathBuf::from(resolve_path_with_home(
                "consolidation.snapshot_dir",
                dir,
                home,
            )?);
            Ok(match database.parent() {
                Some(parent) if dir.is_relative() => parent.join(dir),
                _ => dir,
            })
        }
        None => Ok(config::default_snapshot_dir(database)),
    }
}

/// Lets the store embed the content of nodes a replay restored, with the same
/// embedder the daemon serves with.
pub struct StoreEmbedder(pub Arc<dyn Embedder>);

#[async_trait]
impl ContentEmbedder for StoreEmbedder {
    async fn embed(&self, text: &str) -> Result<Vec<f32>, EmbedError> {
        Ok(self.0.embed(text, TextKind::Document).await?)
    }
}

/// The `embedder.provider` value that selects the in-process models.
pub const LOCAL_PROVIDER: &str = "local";

/// The provider value that selects the mock embedder, for tests and dev.
pub const MOCK_PROVIDER: &str = "mock";

/// The cargo feature that builds the in-process embedder behind `local`.
pub const ONNX_FEATURE: &str = "onnx";

/// The provider value that loads no embedding model.
pub const NONE_PROVIDER: &str = "none";

/// Every accepted `embedder.provider` value.
pub const PROVIDERS: [&str; 3] = [LOCAL_PROVIDER, MOCK_PROVIDER, NONE_PROVIDER];

/// The error for an `embedder.provider` that is not in [`PROVIDERS`].
pub fn unknown_provider(provider: &str) -> anyhow::Error {
    anyhow::anyhow!(
        "embedder.provider = {provider:?} is not one of {LOCAL_PROVIDER:?}, {MOCK_PROVIDER:?}, \
         {NONE_PROVIDER:?}"
    )
}

/// Choose the embedder from config. `mock` is for tests and dev; the `local`
/// provider loads the arctic ONNX model in-process. Any other name is an error,
/// so a typo cannot quietly select the mock.
pub fn build_embedder(config: &Config) -> anyhow::Result<Arc<dyn Embedder>> {
    build_embedder_for(config, NoticeCaller::Daemon)
}

/// `build_embedder`, where `caller` decides what the download notice says.
pub fn build_embedder_for(
    config: &Config,
    caller: NoticeCaller,
) -> anyhow::Result<Arc<dyn Embedder>> {
    if config.embedder.provider == LOCAL_PROVIDER {
        return build_local_embedder(config, caller);
    }
    if config.embedder.provider == MOCK_PROVIDER {
        return Ok(Arc::new(MockEmbedder::new(config.embedding_dims)));
    }
    if config.embedder.provider == NONE_PROVIDER {
        return Ok(Arc::new(SlotEmbedder::new(
            Arc::new(EmbedderSlot::absent()),
            config.embedding_dims,
        )));
    }
    Err(unknown_provider(&config.embedder.provider))
}

fn build_local_embedder(
    config: &Config,
    caller: NoticeCaller,
) -> anyhow::Result<Arc<dyn Embedder>> {
    local_backend::ensure_available()?;
    let cache_dir = local_cache_dir(config)?;
    local_backend::load(config.embedding_dims, &cache_dir, caller)
}

/// The embedder the store embeds replayed nodes with: none under the `none`
/// provider, so the store counts those nodes as pending instead of failing
/// to embed each one.
pub fn store_embedder(config: &Config, embedder: Arc<dyn Embedder>) -> Option<Arc<dyn Embedder>> {
    (config.embedder.provider != NONE_PROVIDER).then_some(embedder)
}

/// Whether the embedder can be built now or must be fetched first.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EmbedderStart {
    /// Building it needs no download.
    Ready,
    /// Its files are not cached, so the daemon serves without it until a
    /// background fetch fills the slot.
    Deferred,
    /// The provider is `none`: no embedder is ever built.
    Absent,
}

/// Decides how the daemon starts for `config`. `is_cached` is given the
/// resolved cache dir and says whether every pinned model file is there.
pub fn embedder_start(
    config: &Config,
    is_cached: impl Fn(&str) -> bool,
) -> anyhow::Result<EmbedderStart> {
    if config.embedder.provider == LOCAL_PROVIDER {
        // Fail now: a deferred start would otherwise hit this only in the
        // background fetch and retry it to no avail.
        local_backend::validate_dims(config.embedding_dims)?;
        let cache_dir = local_cache_dir(config)?;
        return Ok(if is_cached(&cache_dir) {
            EmbedderStart::Ready
        } else {
            EmbedderStart::Deferred
        });
    }
    if config.embedder.provider == MOCK_PROVIDER {
        return Ok(EmbedderStart::Ready);
    }
    if config.embedder.provider == NONE_PROVIDER {
        return Ok(EmbedderStart::Absent);
    }
    Err(unknown_provider(&config.embedder.provider))
}

/// Whether the pinned arctic files are in the configured cache.
pub fn arctic_files_cached(cache_dir: &str) -> bool {
    local_backend::files_cached(cache_dir)
}

/// Whether a download into `cache_dir` was written within `within`.
pub(crate) fn arctic_download_in_progress(cache_dir: &str, within: std::time::Duration) -> bool {
    local_backend::download_in_progress(cache_dir, within)
}

/// Fails when this build cannot run the `local` provider.
pub(crate) fn ensure_local_available() -> anyhow::Result<()> {
    local_backend::ensure_available()
}

/// Fails when `config` names the `local` provider and this build cannot run
/// it. Callers run it before they create a directory, lock or log, so a build
/// without the model leaves the store as it found it.
pub fn ensure_provider_available(config: &Config) -> anyhow::Result<()> {
    if config.embedder.provider == LOCAL_PROVIDER {
        ensure_local_available()?;
    }
    Ok(())
}

pub(crate) fn local_cache_dir(config: &Config) -> anyhow::Result<String> {
    let home = std::env::var("HOME").unwrap_or_default();
    resolve_path_with_home("embedder.cache_dir", &config.embedder.cache_dir, &home)
}

/// Loads the arctic embedder for the background fetch, downloading what the
/// cache lacks.
pub struct ArcticLoader {
    dims: usize,
    cache_dir: String,
}

impl ArcticLoader {
    pub fn from_config(config: &Config) -> anyhow::Result<Self> {
        Ok(Self {
            dims: config.embedding_dims,
            cache_dir: local_cache_dir(config)?,
        })
    }
}

impl EmbedderLoader for ArcticLoader {
    fn load(&self) -> anyhow::Result<Arc<dyn Embedder>> {
        local_backend::load(self.dims, &self.cache_dir, NoticeCaller::Daemon)
    }
}

/// Builds the embedder the config names, on each load of an adaptive slot.
pub struct ConfiguredLoader(Config);

impl ConfiguredLoader {
    pub fn new(config: &Config) -> Self {
        Self(config.clone())
    }
}

impl EmbedderLoader for ConfiguredLoader {
    fn load(&self) -> anyhow::Result<Arc<dyn Embedder>> {
        build_embedder(&self.0)
    }
}

enum SlotState {
    /// The provider is `none`: the slot never fills.
    Absent,
    /// Waiting for the background fetch.
    Empty,
    /// The adaptive profile with no model loaded right now.
    Dormant,
    Filled(Arc<dyn Embedder>),
}

/// Why `state` holds no embedder.
fn unavailable(state: &SlotState) -> ModelError {
    match state {
        SlotState::Absent => ModelError::Absent,
        SlotState::Dormant => ModelError::Dormant,
        SlotState::Empty => ModelError::Embed("the embedder is not loaded yet".to_string()),
        SlotState::Filled(_) => unreachable!("a filled slot has an embedder"),
    }
}

/// Where the slot's embedder stands.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EmbedderMode {
    /// The provider is `none`.
    Absent,
    /// The adaptive profile with no model loaded right now.
    Dormant,
    Loading,
    Ready,
}

/// Holds the embedder the server serves with, empty until the pinned model
/// files are fetched, then filled once. Readers take a cheap clone of the
/// `Arc`, so a request never holds the lock across an embed call. Under the
/// `none` provider it is absent and stays so. Under the adaptive profile it
/// fills and empties with use, see `on_demand`.
pub struct EmbedderSlot {
    state: Arc<std::sync::RwLock<SlotState>>,
    on_demand: Option<Arc<on_demand::OnDemand>>,
}

impl Default for EmbedderSlot {
    fn default() -> Self {
        Self::in_state(SlotState::Empty)
    }
}

impl EmbedderSlot {
    fn in_state(state: SlotState) -> Self {
        Self {
            state: Arc::new(std::sync::RwLock::new(state)),
            on_demand: None,
        }
    }

    pub fn empty() -> Self {
        Self::default()
    }

    pub fn absent() -> Self {
        Self::in_state(SlotState::Absent)
    }

    pub fn filled(embedder: Arc<dyn Embedder>) -> Self {
        Self::in_state(SlotState::Filled(embedder))
    }

    pub fn get(&self) -> Option<Arc<dyn Embedder>> {
        match &*self.state.read().expect("embedder slot lock poisoned") {
            SlotState::Filled(embedder) => Some(Arc::clone(embedder)),
            SlotState::Absent | SlotState::Empty | SlotState::Dormant => None,
        }
    }

    /// The embedder, or why there is none: `Absent` under the `none` provider,
    /// `Dormant` under the adaptive profile, an embed error while the model is
    /// still loading. One lock read, so the reason always matches the state
    /// the caller saw.
    pub fn require(&self) -> Result<Arc<dyn Embedder>, ModelError> {
        match &*self.state.read().expect("embedder slot lock poisoned") {
            SlotState::Filled(embedder) => Ok(Arc::clone(embedder)),
            other => Err(unavailable(other)),
        }
    }

    pub fn mode(&self) -> EmbedderMode {
        match &*self.state.read().expect("embedder slot lock poisoned") {
            SlotState::Absent => EmbedderMode::Absent,
            SlotState::Dormant => EmbedderMode::Dormant,
            SlotState::Empty => EmbedderMode::Loading,
            SlotState::Filled(_) => EmbedderMode::Ready,
        }
    }

    pub fn set(&self, embedder: Arc<dyn Embedder>) {
        let mut state = self.state.write().expect("embedder slot lock poisoned");
        debug_assert!(
            !matches!(*state, SlotState::Absent),
            "an absent embedder slot cannot be filled"
        );
        if !matches!(*state, SlotState::Absent) {
            *state = SlotState::Filled(embedder);
        }
    }
}

/// Whether `err` says no model is loaded for a maintenance path to use, so it
/// skips the embed without logging a failure: none is configured, or the
/// adaptive profile has unloaded it and maintenance never wakes it.
pub fn skips_quietly(err: &EmbedError) -> bool {
    matches!(
        err.downcast_ref::<ModelError>(),
        Some(ModelError::Absent | ModelError::Dormant)
    )
}

/// Builds the embedder, fetching its files when they are not cached. It is
/// synchronous and may block for minutes, so it only ever runs on a blocking
/// thread.
pub trait EmbedderLoader: Send + Sync + 'static {
    fn load(&self) -> anyhow::Result<Arc<dyn Embedder>>;
}

/// The wait between fetch attempts, behind a trait so tests record the waits
/// instead of sleeping.
#[async_trait]
pub trait Sleeper: Send + Sync + 'static {
    async fn sleep(&self, wait: std::time::Duration);
}

/// Wait after the first failed attempt; each later wait doubles. A 100+ MB
/// download over a flaky link needs room to recover, so start at seconds.
pub const FETCH_BACKOFF_BASE: std::time::Duration = std::time::Duration::from_secs(5);
/// Longest wait between two attempts.
pub const FETCH_BACKOFF_CAP: std::time::Duration = std::time::Duration::from_secs(300);
/// Attempts before the fetch gives up and the daemon keeps serving by keyword.
pub const FETCH_MAX_ATTEMPTS: u32 = 8;

/// The wait after the `failed`th failed attempt (1-based).
fn backoff_after(failed: u32) -> std::time::Duration {
    let doublings = failed.saturating_sub(1).min(31);
    FETCH_BACKOFF_BASE
        .saturating_mul(1u32 << doublings)
        .min(FETCH_BACKOFF_CAP)
}

/// How a background embedder fetch ended.
#[derive(Debug, PartialEq, Eq)]
pub enum FetchOutcome {
    Loaded,
    GaveUp { attempts: u32, last_error: String },
}

/// Fetches the embedder in the background and fills `slot` on success,
/// retrying with exponential backoff up to `FETCH_MAX_ATTEMPTS`.
pub fn spawn_embedder_fetch(
    slot: Arc<EmbedderSlot>,
    loader: Arc<dyn EmbedderLoader>,
    sleeper: Arc<dyn Sleeper>,
    memory: Arc<dyn FreedMemory>,
) -> tokio::task::JoinHandle<FetchOutcome> {
    tokio::spawn(async move {
        let mut last_error = String::new();
        for attempt in 1..=FETCH_MAX_ATTEMPTS {
            let attempt_loader = Arc::clone(&loader);
            let error = match tokio::task::spawn_blocking(move || attempt_loader.load()).await {
                Ok(Ok(embedder)) => {
                    slot.set(embedder);
                    memory.release();
                    tracing::info!(attempt, "the embedder is loaded");
                    return FetchOutcome::Loaded;
                }
                Ok(Err(e)) => format!("{e:#}"),
                Err(e) => e.to_string(),
            };
            tracing::warn!(attempt, max = FETCH_MAX_ATTEMPTS, %error, "the embedder fetch failed");
            if attempt < FETCH_MAX_ATTEMPTS {
                sleeper.sleep(backoff_after(attempt)).await;
            }
            last_error = error;
        }
        tracing::warn!(error = %last_error, "the embedder fetch gave up, serving without vectors");
        FetchOutcome::GaveUp {
            attempts: FETCH_MAX_ATTEMPTS,
            last_error,
        }
    })
}

/// Waits with `tokio::time::sleep`.
pub struct TokioSleeper;

#[async_trait]
impl Sleeper for TokioSleeper {
    async fn sleep(&self, wait: std::time::Duration) {
        tokio::time::sleep(wait).await;
    }
}

/// An `Embedder` that forwards to whatever the slot holds, and fails each call
/// while it is empty, absent or dormant. It never loads a dormant model.
/// Callers that already tolerate an embed error degrade instead of blocking on
/// the fetch.
pub struct SlotEmbedder {
    slot: Arc<EmbedderSlot>,
    dims: usize,
}

impl SlotEmbedder {
    pub fn new(slot: Arc<EmbedderSlot>, dims: usize) -> Self {
        Self { slot, dims }
    }

    pub fn mode(&self) -> EmbedderMode {
        self.slot.mode()
    }
}

#[async_trait]
impl Embedder for SlotEmbedder {
    fn dims(&self) -> usize {
        self.dims
    }

    async fn embed(&self, text: &str, kind: TextKind) -> Result<Vec<f32>, ModelError> {
        let embedder = self.slot.try_acquire()?;
        embedder.embed(text, kind).await
    }

    async fn embed_batch(
        &self,
        texts: &[String],
        kind: TextKind,
    ) -> Result<Vec<Vec<f32>>, ModelError> {
        let embedder = self.slot.try_acquire()?;
        embedder.embed_batch(texts, kind).await
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;

    /// The arctic model's own output width.
    #[cfg(feature = "onnx")]
    const ARCTIC_NATIVE_DIMS: usize = 768;

    /// The model cache dir was not being expanded, while `socket_path` and
    /// `database_path` always were. Left raw, hf-hub treats `~/.liam/models` as
    /// a relative path and downloads into a directory named `~`, under the
    /// launchd job's `WorkingDirectory`. The shipped mock defaults hid this
    /// because a mock embedder never opens the cache dir.
    #[test]
    fn a_tilde_model_cache_dir_expands_to_the_home_directory() {
        assert_eq!(
            resolve_path_with_home("embedder.cache_dir", "~/.liam/models", "/home/alice").unwrap(),
            "/home/alice/.liam/models"
        );
    }

    /// The local provider must reach the arctic loader: its width check fails
    /// before any download, so this runs with no network and leaves the cache
    /// empty.
    #[cfg(feature = "onnx")]
    #[test]
    fn the_local_provider_loads_the_arctic_embedder() {
        // Arrange
        let cache = tempfile::tempdir().unwrap();
        let mut config = Config::default();
        config.embedder.provider = LOCAL_PROVIDER.to_string();
        config.embedder.cache_dir = cache.path().to_string_lossy().into_owned();
        config.embedding_dims = ARCTIC_NATIVE_DIMS + 1;

        // Act
        let error = match build_embedder(&config) {
            Ok(_) => panic!("a width beyond the model's own must be refused"),
            Err(error) => error.to_string(),
        };

        // Assert
        assert!(error.contains(liam_model::EMBEDDER_MODEL_ID), "{error}");
        assert_eq!(std::fs::read_dir(cache.path()).unwrap().count(), 0);
    }

    /// An absolute cache dir is already correct and must be passed through
    /// untouched, so an operator can point at a shared model directory.
    #[test]
    fn an_absolute_model_cache_dir_is_left_alone() {
        assert_eq!(
            resolve_path_with_home("embedder.cache_dir", "/opt/liam/models", "/home/alice")
                .unwrap(),
            "/opt/liam/models"
        );
    }

    /// A launchd job only gets the variables its plist declares, so an empty
    /// HOME is a real case here. Failing names the offending config field,
    /// because the silent version resolves to `/.liam/models` at the
    /// filesystem root and fails later with a path the operator never wrote.
    #[test]
    fn a_tilde_model_cache_dir_without_home_is_an_error_naming_the_field() {
        let error = resolve_path_with_home("embedder.cache_dir", "~/.liam/models", "")
            .expect_err("a tilde path with no HOME must not be silently resolved");
        let message = error.to_string();
        assert!(
            message.contains("embedder.cache_dir"),
            "error should name the config field: {message}"
        );
        assert!(
            message.contains("HOME"),
            "error should say what is missing: {message}"
        );
    }

    fn config_with_provider(provider: &str, cache_dir: &str) -> Config {
        let mut config = Config::default();
        config.embedder.provider = provider.to_string();
        config.embedder.cache_dir = cache_dir.to_string();
        config
    }

    #[test]
    fn the_mock_provider_is_ready_without_asking_the_cache() {
        // Arrange
        let config = config_with_provider(MOCK_PROVIDER, "/nowhere");

        // Act
        let start = embedder_start(&config, |_| panic!("the mock has no cache")).unwrap();

        // Assert
        assert_eq!(start, EmbedderStart::Ready);
    }

    #[cfg(feature = "onnx")]
    #[test]
    fn the_local_provider_is_ready_when_its_files_are_cached() {
        // Arrange
        let config = config_with_provider(LOCAL_PROVIDER, "/abs/models");

        // Act
        let start = embedder_start(&config, |dir| dir == "/abs/models").unwrap();

        // Assert
        assert_eq!(start, EmbedderStart::Ready);
    }

    #[cfg(feature = "onnx")]
    #[test]
    fn the_local_provider_is_deferred_when_its_files_are_not_cached() {
        // Arrange
        let config = config_with_provider(LOCAL_PROVIDER, "/abs/models");

        // Act
        let start = embedder_start(&config, |_| false).unwrap();

        // Assert
        assert_eq!(start, EmbedderStart::Deferred);
    }

    #[test]
    fn an_unknown_provider_is_refused_rather_than_deferred() {
        // Arrange
        let config = config_with_provider("openai", "/abs/models");

        // Act
        let error = embedder_start(&config, |_| false).unwrap_err().to_string();

        // Assert
        assert!(error.contains("openai"), "{error}");
    }

    #[cfg(feature = "onnx")]
    #[test]
    fn a_too_wide_dims_fails_the_local_start_before_any_cache_check() {
        // Arrange
        let mut config = config_with_provider(LOCAL_PROVIDER, "/abs/models");
        config.embedding_dims = 100_000;

        // Act
        let error = embedder_start(&config, |_| panic!("no cache check")).unwrap_err();

        // Assert
        assert!(error.to_string().contains("embedding_dims"), "{error}");
    }

    #[test]
    fn the_store_gets_an_embedder_unless_the_provider_is_none() {
        // Arrange
        let mock = config_with_provider(MOCK_PROVIDER, "/nowhere");
        let none = config_with_provider(NONE_PROVIDER, "/nowhere");
        let embedder: Arc<dyn Embedder> = Arc::new(MockEmbedder::new(mock.embedding_dims));

        // Act
        let under_mock = store_embedder(&mock, embedder.clone());
        let under_none = store_embedder(&none, embedder);

        // Assert
        assert!(under_mock.is_some());
        assert!(under_none.is_none());
    }

    #[test]
    fn the_none_provider_is_absent_without_asking_the_cache() {
        // Arrange
        let config = config_with_provider(NONE_PROVIDER, "/nowhere");

        // Act
        let start = embedder_start(&config, |_| panic!("none has no cache")).unwrap();

        // Assert
        assert_eq!(start, EmbedderStart::Absent);
    }

    #[tokio::test]
    async fn an_absent_slot_refuses_to_embed_and_skips_quietly() {
        // Arrange
        let config = config_with_provider(NONE_PROVIDER, "/nowhere");
        let embedder = build_embedder_for(&config, NoticeCaller::Daemon).unwrap();

        // Act
        let error = embedder
            .embed("alpha", TextKind::Document)
            .await
            .unwrap_err();
        let boxed: EmbedError = Box::new(error.clone());

        // Assert
        assert!(matches!(error, ModelError::Absent), "{error}");
        assert!(skips_quietly(&boxed));
        assert_eq!(EmbedderSlot::absent().mode(), EmbedderMode::Absent);
    }

    #[test]
    fn an_empty_slot_is_loading_until_it_is_set() {
        // Arrange
        let slot = EmbedderSlot::empty();
        let before = slot.mode();

        // Act
        slot.set(Arc::new(MockEmbedder::new(8)));

        // Assert
        assert_eq!(before, EmbedderMode::Loading);
        assert_eq!(slot.mode(), EmbedderMode::Ready);
    }

    #[test]
    fn a_loading_error_does_not_skip_quietly() {
        // Arrange
        let error: EmbedError = Box::new(ModelError::Embed("not loaded".to_string()));

        // Act
        let quiet = skips_quietly(&error);

        // Assert
        assert!(!quiet);
    }

    #[test]
    fn an_absent_slot_serves_no_embedder() {
        // Arrange
        let slot = EmbedderSlot::absent();

        // Act
        let got = slot.get();

        // Assert
        assert!(got.is_none());
    }

    #[tokio::test]
    async fn a_slot_embedder_fails_while_the_slot_is_empty() {
        // Arrange
        let embedder = SlotEmbedder::new(Arc::new(EmbedderSlot::empty()), 8);

        // Act
        let one = embedder.embed("alpha", TextKind::Document).await;
        let many = embedder
            .embed_batch(&["alpha".to_string()], TextKind::Document)
            .await;

        // Assert
        assert_eq!(embedder.dims(), 8);
        assert!(one.is_err());
        assert!(many.is_err());
    }

    #[tokio::test]
    async fn a_slot_embedder_forwards_to_what_the_slot_holds() {
        // Arrange
        let inner = Arc::new(MockEmbedder::new(8));
        let expected = inner.embed("alpha", TextKind::Query).await.unwrap();
        let embedder = SlotEmbedder::new(Arc::new(EmbedderSlot::filled(inner)), 8);

        // Act
        let one = embedder.embed("alpha", TextKind::Query).await.unwrap();
        let many = embedder
            .embed_batch(&["alpha".to_string()], TextKind::Query)
            .await
            .unwrap();

        // Assert
        assert_eq!(one, expected);
        assert_eq!(many, vec![expected]);
    }

    struct FailingEmbedder;

    #[async_trait]
    impl Embedder for FailingEmbedder {
        fn dims(&self) -> usize {
            8
        }

        async fn embed(&self, _text: &str, _kind: TextKind) -> liam_model::error::Result<Vec<f32>> {
            Err(liam_model::error::ModelError::Embed("no model".into()))
        }
    }

    #[tokio::test]
    async fn the_store_embedder_returns_the_vector_its_embedder_made() {
        // Arrange
        let embedder = Arc::new(MockEmbedder::new(8));
        let expected = embedder.embed("alpha", TextKind::Document).await.unwrap();

        // Act
        let vector = StoreEmbedder(embedder).embed("alpha").await.unwrap();

        // Assert
        assert_eq!(vector, expected);
        assert_eq!(vector.len(), 8);
    }

    #[tokio::test]
    async fn the_store_embedder_embeds_as_a_document() {
        // Arrange
        struct KindRecorder(std::sync::Mutex<Vec<TextKind>>);

        #[async_trait]
        impl Embedder for KindRecorder {
            fn dims(&self) -> usize {
                8
            }

            async fn embed(
                &self,
                _text: &str,
                kind: TextKind,
            ) -> liam_model::error::Result<Vec<f32>> {
                self.0.lock().unwrap().push(kind);
                Ok(vec![0.0; 8])
            }
        }
        let recorder = Arc::new(KindRecorder(std::sync::Mutex::new(Vec::new())));

        // Act
        StoreEmbedder(recorder.clone())
            .embed("alpha")
            .await
            .unwrap();

        // Assert
        assert_eq!(*recorder.0.lock().unwrap(), vec![TextKind::Document]);
    }

    #[tokio::test]
    async fn the_store_embedder_passes_an_embed_failure_on_as_an_error() {
        // Act
        let error = StoreEmbedder(Arc::new(FailingEmbedder))
            .embed("alpha")
            .await
            .expect_err("a failing embedder must not yield a vector");

        // Assert
        assert!(error.to_string().contains("no model"), "{error}");
    }

    #[test]
    fn the_default_config_builds_only_an_embedder() {
        // Arrange
        let config = Config::default();

        // Act
        let embedder: Arc<dyn Embedder> = build_embedder(&config).unwrap();

        // Assert
        assert_eq!(embedder.dims(), config.embedding_dims);
    }

    #[test]
    fn an_unknown_embedder_provider_is_an_error_not_a_mock() {
        let mut config = Config::default();
        config.embedder.provider = "loca".to_string();

        let message = build_embedder(&config).err().unwrap().to_string();

        assert!(
            message.contains("loca") && message.contains("local"),
            "{message}"
        );
    }

    fn config_with_snapshot_dir(dir: Option<&str>) -> Config {
        let mut config = Config::default();
        config.consolidation.snapshot_dir = dir.map(str::to_string);
        config
    }

    #[test]
    fn an_unset_snapshot_dir_is_the_default_beside_the_database() {
        let config = config_with_snapshot_dir(None);

        let dir =
            resolve_snapshot_dir_with_home(&config, Path::new("/data/work.db"), "/h").unwrap();

        assert_eq!(dir, PathBuf::from("/data/work.snapshots"));
    }

    #[test]
    fn a_snapshot_dir_expands_the_tilde_and_resolves_a_relative_path_from_the_database() {
        for (configured, expected) in [
            ("~/snaps", "/home/alice/snaps"),
            ("snaps", "/data/snaps"),
            ("/var/snaps", "/var/snaps"),
        ] {
            let config = config_with_snapshot_dir(Some(configured));

            let dir =
                resolve_snapshot_dir_with_home(&config, Path::new("/data/work.db"), "/home/alice")
                    .unwrap();

            assert_eq!(dir, PathBuf::from(expected), "configured {configured}");
        }
    }

    #[test]
    fn an_archive_dir_resolves_a_relative_path_from_the_database() {
        for (configured, expected) in [
            ("archive", "/data/archive"),
            ("/var/archive", "/var/archive"),
        ] {
            let dir = resolve_archive_dir(configured, Path::new("/data/work.db"));

            assert_eq!(dir, PathBuf::from(expected), "configured {configured}");
        }
    }

    // ---- the log directory ----

    fn config_with_log_dir(log_dir: Option<&str>) -> Config {
        let mut config = Config::default();
        config.log.dir = log_dir.map(str::to_string);
        config
    }

    fn config_with_log_file(file: &str) -> Config {
        Config {
            log_file: file.into(),
            ..Config::default()
        }
    }

    #[test]
    fn an_empty_log_file_selects_stderr() {
        // Arrange
        let config = config_with_log_file("");

        // Act
        let file =
            resolve_log_file_with_home(&config, Path::new("/data/work.db"), "/home/alice").unwrap();

        // Assert
        assert_eq!(file, None);
    }

    #[test]
    fn the_default_log_file_is_liamd_log_in_the_logs_directory() {
        // Arrange
        let config = Config::default();

        // Act
        let file = resolve_log_file_with_home(
            &config,
            Path::new("/home/alice/.liam/data/liam.db"),
            "/home/alice",
        )
        .unwrap();

        // Assert
        assert_eq!(
            file,
            Some(PathBuf::from("/home/alice/.liam/logs/liamd.log"))
        );
    }

    #[test]
    fn an_absolute_log_file_is_used_as_written() {
        // Arrange
        let config = config_with_log_file("/var/log/liamd.log");

        // Act
        let file =
            resolve_log_file_with_home(&config, Path::new("/data/work.db"), "/home/alice").unwrap();

        // Assert
        assert_eq!(file, Some(PathBuf::from("/var/log/liamd.log")));
    }

    #[test]
    fn a_relative_log_file_is_taken_from_the_database_directory() {
        // Arrange
        let config = config_with_log_file("logs/daemon.log");

        // Act
        let file =
            resolve_log_file_with_home(&config, Path::new("/data/work.db"), "/home/alice").unwrap();

        // Assert
        assert_eq!(file, Some(PathBuf::from("/data/logs/daemon.log")));
    }

    #[test]
    fn without_a_configured_dir_the_log_sits_beside_the_database() {
        // Arrange
        let config = config_with_log_dir(None);

        // Act
        let dir =
            resolve_log_dir_with_home(&config, Path::new("/data/work.db"), "/home/alice").unwrap();

        // Assert
        assert_eq!(dir, PathBuf::from("/data/work.log"));
    }

    #[test]
    fn a_configured_dir_beats_the_default() {
        // Arrange
        let config = config_with_log_dir(Some("/var/liam/events"));

        // Act
        let dir =
            resolve_log_dir_with_home(&config, Path::new("/data/work.db"), "/home/alice").unwrap();

        // Assert
        assert_eq!(dir, PathBuf::from("/var/liam/events"));
    }

    #[test]
    fn a_tilde_in_the_configured_dir_expands_to_the_home_directory() {
        // Arrange
        let config = config_with_log_dir(Some("~/events"));

        // Act
        let dir =
            resolve_log_dir_with_home(&config, Path::new("/data/work.db"), "/home/alice").unwrap();

        // Assert
        assert_eq!(dir, PathBuf::from("/home/alice/events"));
    }

    #[test]
    fn a_tilde_dir_without_home_is_an_error_naming_the_key() {
        // Arrange
        let config = config_with_log_dir(Some("~/events"));

        // Act
        let error = resolve_log_dir_with_home(&config, Path::new("/data/work.db"), "")
            .expect_err("a tilde dir with no HOME must not be silently resolved");

        // Assert
        assert!(error.to_string().contains("log.dir"), "{error}");
    }

    #[test]
    fn a_relative_dir_is_taken_from_the_database_directory() {
        // Arrange
        let config = config_with_log_dir(Some("events"));

        // Act
        let dir =
            resolve_log_dir_with_home(&config, Path::new("/data/work.db"), "/home/alice").unwrap();

        // Assert
        assert_eq!(dir, PathBuf::from("/data/events"));
    }

    const BATCH_TEXT_COUNT: usize = 20;
    const EMBED_EPSILON: f32 = 1e-4;

    fn cosine(a: &[f32], b: &[f32]) -> f32 {
        a.iter().zip(b).map(|(x, y)| x * y).sum()
    }

    /// Loads the real model through `build_embedder`. It reads the pinned files
    /// from the directory `LIAM_MODEL_CACHE` names and downloads the missing
    /// ones (311 MB). Run with
    /// `LIAM_MODEL_CACHE=/path/to/cache cargo test -p liam-daemon --lib -- --ignored arctic_ranks`.
    #[tokio::test]
    #[ignore = "needs the arctic weights (311 MB) in LIAM_MODEL_CACHE or a download"]
    async fn arctic_ranks_the_relevant_document_first() {
        // Arrange
        let mut config = Config::default();
        config.embedder.provider = LOCAL_PROVIDER.to_string();
        config.embedder.cache_dir =
            std::env::var("LIAM_MODEL_CACHE").expect("set LIAM_MODEL_CACHE");
        let embedder = build_embedder(&config).expect("load arctic");
        let documents = [
            "The mitochondria is the powerhouse of the cell".to_string(),
            "I live in Lisbon, Portugal".to_string(),
            "The stock market closed higher on Tuesday".to_string(),
        ];
        let many: Vec<String> = (0..BATCH_TEXT_COUNT)
            .map(|i| format!("{} {i}", documents[i % documents.len()]))
            .collect();

        // Act
        let query = embedder
            .embed("where do I live", TextKind::Query)
            .await
            .expect("embed query");
        let vectors = embedder
            .embed_batch(&documents, TextKind::Document)
            .await
            .expect("embed documents");
        let many_vectors = embedder
            .embed_batch(&many, TextKind::Document)
            .await
            .expect("embed more documents than one call");
        let alone = embedder
            .embed(&many[0], TextKind::Document)
            .await
            .expect("embed one document");

        // Assert
        let scores: Vec<f32> = vectors.iter().map(|v| cosine(&query, v)).collect();
        assert_eq!(query.len(), config.embedding_dims);
        assert!(scores[1] > scores[0] && scores[1] > scores[2], "{scores:?}");
        assert_eq!(many_vectors.len(), BATCH_TEXT_COUNT);
        let drift = many_vectors[0]
            .iter()
            .zip(&alone)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f32::max);
        assert!(drift < EMBED_EPSILON, "{drift}");
    }

    mod fetch_retries {
        use super::*;
        use crate::memory_relief::SystemAllocator;
        use std::sync::atomic::{AtomicU32, Ordering};
        use std::sync::Mutex;
        use std::time::Duration;

        const DIMS: usize = 4;
        const FAILURES_BEFORE_SUCCESS: u32 = 2;

        /// Fails the first `failures` loads, then returns a mock embedder.
        struct FlakyLoader {
            failures: u32,
            calls: AtomicU32,
        }

        impl FlakyLoader {
            fn new(failures: u32) -> Arc<Self> {
                Arc::new(Self {
                    failures,
                    calls: AtomicU32::new(0),
                })
            }
        }

        impl EmbedderLoader for FlakyLoader {
            fn load(&self) -> anyhow::Result<Arc<dyn Embedder>> {
                let call = self.calls.fetch_add(1, Ordering::SeqCst) + 1;
                if call <= self.failures {
                    anyhow::bail!("network down on attempt {call}");
                }
                Ok(Arc::new(MockEmbedder::new(DIMS)))
            }
        }

        #[derive(Default)]
        struct RecordingSleeper(Mutex<Vec<Duration>>);

        #[async_trait]
        impl Sleeper for RecordingSleeper {
            async fn sleep(&self, wait: Duration) {
                self.0.lock().unwrap().push(wait);
            }
        }

        /// The wait after the `n`th failed attempt (1-based): base, doubling, capped.
        fn expected_wait(n: u32) -> Duration {
            (FETCH_BACKOFF_BASE * 2u32.pow(n - 1)).min(FETCH_BACKOFF_CAP)
        }

        #[tokio::test]
        async fn a_loader_failing_twice_is_retried_and_waits_follow_the_schedule() {
            // Arrange
            let slot = Arc::new(EmbedderSlot::empty());
            let loader = FlakyLoader::new(FAILURES_BEFORE_SUCCESS);
            let sleeper = Arc::new(RecordingSleeper::default());

            // Act
            spawn_embedder_fetch(
                slot.clone(),
                loader.clone(),
                sleeper.clone(),
                Arc::new(SystemAllocator),
            )
            .await
            .unwrap();

            // Assert
            assert_eq!(
                loader.calls.load(Ordering::SeqCst),
                FAILURES_BEFORE_SUCCESS + 1
            );
            assert!(slot.get().is_some());
            let expected: Vec<Duration> =
                (1..=FAILURES_BEFORE_SUCCESS).map(expected_wait).collect();
            assert_eq!(*sleeper.0.lock().unwrap(), expected);
        }

        #[tokio::test]
        async fn a_loader_that_always_fails_stops_after_the_max_attempts_and_gives_up() {
            // Arrange
            let slot = Arc::new(EmbedderSlot::empty());
            let loader = FlakyLoader::new(u32::MAX);
            let sleeper = Arc::new(RecordingSleeper::default());

            // Act
            let outcome = spawn_embedder_fetch(
                slot.clone(),
                loader.clone(),
                sleeper.clone(),
                Arc::new(SystemAllocator),
            )
            .await
            .unwrap();

            // Assert
            assert_eq!(loader.calls.load(Ordering::SeqCst), FETCH_MAX_ATTEMPTS);
            assert!(slot.get().is_none());
            let waits = sleeper.0.lock().unwrap().clone();
            let expected: Vec<Duration> = (1..FETCH_MAX_ATTEMPTS).map(expected_wait).collect();
            assert_eq!(waits, expected, "no wait follows the last attempt");
            assert_eq!(
                outcome,
                FetchOutcome::GaveUp {
                    attempts: FETCH_MAX_ATTEMPTS,
                    last_error: format!("network down on attempt {FETCH_MAX_ATTEMPTS}"),
                }
            );
        }

        #[derive(Default)]
        struct RecordingMemory(AtomicU32);

        impl FreedMemory for RecordingMemory {
            fn release(&self) {
                self.0.fetch_add(1, Ordering::SeqCst);
            }
        }

        #[tokio::test]
        async fn memory_is_released_once_after_a_successful_fill() {
            // Arrange
            let slot = Arc::new(EmbedderSlot::empty());
            let memory = Arc::new(RecordingMemory::default());

            // Act
            spawn_embedder_fetch(
                slot.clone(),
                FlakyLoader::new(FAILURES_BEFORE_SUCCESS),
                Arc::new(RecordingSleeper::default()),
                memory.clone(),
            )
            .await
            .unwrap();

            // Assert
            assert!(slot.get().is_some());
            assert_eq!(memory.0.load(Ordering::SeqCst), 1);
        }

        #[tokio::test]
        async fn memory_is_never_released_when_the_fetch_gives_up() {
            // Arrange
            let slot = Arc::new(EmbedderSlot::empty());
            let memory = Arc::new(RecordingMemory::default());

            // Act
            spawn_embedder_fetch(
                slot,
                FlakyLoader::new(u32::MAX),
                Arc::new(RecordingSleeper::default()),
                memory.clone(),
            )
            .await
            .unwrap();

            // Assert
            assert_eq!(memory.0.load(Ordering::SeqCst), 0);
        }

        #[tokio::test]
        async fn no_wait_exceeds_the_cap() {
            // Arrange
            let slot = Arc::new(EmbedderSlot::empty());
            let loader = FlakyLoader::new(u32::MAX);
            let sleeper = Arc::new(RecordingSleeper::default());

            // Act
            spawn_embedder_fetch(slot, loader, sleeper.clone(), Arc::new(SystemAllocator))
                .await
                .unwrap();

            // Assert
            let waits = sleeper.0.lock().unwrap().clone();
            assert!(!waits.is_empty());
            assert!(
                waits.iter().all(|wait| *wait <= FETCH_BACKOFF_CAP),
                "{waits:?}"
            );
        }
    }
}

#[cfg(all(test, not(feature = "onnx")))]
mod without_onnx {
    use super::*;
    use std::cell::Cell;

    fn local_config() -> Config {
        let mut config = Config::default();
        config.embedder.provider = LOCAL_PROVIDER.to_string();
        config
    }

    fn assert_names_the_feature_and_none(error: &anyhow::Error) {
        let text = error.to_string();
        assert!(text.contains(ONNX_FEATURE), "{text}");
        assert!(text.contains(NONE_PROVIDER), "{text}");
    }

    #[test]
    fn local_start_names_the_feature_and_never_asks_the_cache() {
        // Arrange
        let asked = Cell::new(false);

        // Act
        let result = embedder_start(&local_config(), |_| {
            asked.set(true);
            true
        });

        // Assert
        assert_names_the_feature_and_none(&result.expect_err("local needs the feature"));
        assert!(!asked.get());
    }

    #[test]
    fn none_start_succeeds_without_the_feature() {
        // Arrange
        let mut config = Config::default();
        config.embedder.provider = NONE_PROVIDER.to_string();

        // Act
        let start = embedder_start(&config, |_| false);

        // Assert
        assert_eq!(start.unwrap(), EmbedderStart::Absent);
    }

    #[test]
    fn building_the_local_embedder_names_the_feature_and_none() {
        // Arrange
        let config = local_config();

        // Act
        let result = build_embedder(&config);

        // Assert
        assert_names_the_feature_and_none(&result.err().expect("local needs the feature"));
    }

    #[test]
    fn no_arctic_files_count_as_cached() {
        // Arrange / Act
        let cached = arctic_files_cached("/any/cache");

        // Assert
        assert!(!cached);
    }
}
