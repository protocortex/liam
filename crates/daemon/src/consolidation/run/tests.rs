// SPDX-License-Identifier: Apache-2.0
//! Whole runs over a real database file and a real WAL in a temp directory.
//! A crash is simulated by failing the run right after a named step, and a
//! resume by running again over the same files.

use std::collections::BTreeSet;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Mutex;

use liam_log::dedup::BloomConfig;
use liam_log::event::{LogEvent, LogPayload};
use liam_log::wal::{SystemClock, WalConfig, WalError, WalWriter};
use liam_log::{LogOffset, LogWriter};
use liam_model::ModelError;
use liam_store::{EmbedError, GraphConfig, NewNode, RetentionPolicy, SharedLog, BEGINNING};
use tracing::Level;

use super::*;
use crate::consolidation::hooks::{ExtractionHook, TierCtx, TierHook, TierReport};
use crate::event_log;
use crate::models::{LOCAL_PROVIDER, NONE_PROVIDER};
use crate::test_events::count_events;

pub(super) const DIMS: usize = 8;
pub(super) const MARGIN: f64 = 0.02;
pub(super) const THRESHOLD: f32 = 0.9;
pub(super) const PROBE_COUNT: usize = 4;
pub(super) const SEED: u64 = 11;
pub(super) const COOLDOWN_RUNS: u32 = 3;
pub(super) const TOPICS: usize = 6;
pub(super) const DUPLICATE: &str = "topic0 detail again";
const MANY_NODES: usize = 520;
const DEAD_RUN: &str = "01ARZ3NDEKTSV4RRFFQ69G5FA1";
const NEARLY_EXACT: f32 = 0.9999;
const ABSENT_RUN_NODES: usize = 600;
const DEDUP_TARGET: &str = "liam_daemon::consolidation::dedup";
pub(super) const WAL: WalConfig = WalConfig {
    segment_max_bytes: 1 << 20,
    rotate_interval_secs: 3600,
};
/// How far the near-duplicate's vector sits from its original's.
pub(super) const NUDGE: f32 = 0.05;

pub(super) fn topic(i: usize) -> String {
    format!("topic{i} detail{i}")
}

/// One axis per topic, and the duplicate on the first topic's axis with a nudge.
pub(super) struct TopicEmbedder;

#[async_trait]
impl ContentEmbedder for TopicEmbedder {
    async fn embed(&self, text: &str) -> Result<Vec<f32>, EmbedError> {
        let axis = text
            .strip_prefix("topic")
            .and_then(|rest| rest[..1].parse::<usize>().ok())
            .unwrap_or(DIMS - 1);
        let mut vector = vec![0.0; DIMS];
        vector[axis] = 1.0;
        if text.ends_with("again") {
            vector[DIMS - 2] = NUDGE;
        }
        Ok(vector)
    }
}

/// "x7" and "y7" share one pseudo-random vector, and no other pair is close.
struct ManyEmbedder;

#[async_trait]
impl ContentEmbedder for ManyEmbedder {
    async fn embed(&self, text: &str) -> Result<Vec<f32>, EmbedError> {
        let n: u64 = text[1..]
            .parse()
            .map_err(|_| -> EmbedError { "not a number".into() })?;
        Ok((0..DIMS as u64)
            .map(|j| {
                let mut z =
                    n.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ j.wrapping_mul(0xBF58_476D_1CE4_E5B9);
                z = (z ^ (z >> 30)).wrapping_mul(0x94D0_49BB_1331_11EB);
                z ^= z >> 27;
                (z % 1000) as f32 / 1000.0 - 0.5
            })
            .collect())
    }
}

/// Counts its runs and keeps the source each was given.
#[derive(Default)]
pub(super) struct CountingMaintenance {
    pub(super) runs: AtomicUsize,
    pub(super) sources: Mutex<Vec<String>>,
}

#[async_trait]
impl Maintenance for CountingMaintenance {
    async fn run(&self, _store: &DefaultGraph, source: &str) -> anyhow::Result<()> {
        self.runs.fetch_add(1, Ordering::SeqCst);
        self.sources.lock().unwrap().push(source.to_owned());
        Ok(())
    }
}

/// Scores honestly, except that once the probe set file exists (the baseline is
/// taken) it scores zero, in any process.
pub(super) struct Probes {
    pub(super) regress_once_present: Option<PathBuf>,
    pub(super) first_queries: Mutex<Vec<String>>,
}

#[async_trait]
impl ProbeRunner for Probes {
    async fn run(&self, store: &DefaultGraph, probes: &[Probe]) -> Result<ProbeReport, ProbeError> {
        {
            let mut first = self.first_queries.lock().unwrap();
            if first.is_empty() {
                first.extend(probes.iter().map(|probe| probe.query.clone()));
            }
        }
        let mut report = run_probes(store, probes).await?;
        if self
            .regress_once_present
            .as_ref()
            .is_some_and(|p| p.exists())
        {
            report
                .scores
                .values_mut()
                .for_each(|score| score.recall = 0.0);
        }
        Ok(report)
    }
}

pub(super) fn honest() -> Arc<Probes> {
    Arc::new(Probes {
        regress_once_present: None,
        first_queries: Default::default(),
    })
}

pub(super) struct FailingTier;

#[async_trait]
impl TierHook for FailingTier {
    async fn tier(&self, _ctx: &TierCtx<'_>) -> anyhow::Result<TierReport> {
        anyhow::bail!("tier part failed")
    }
}

/// Reports it did only part of its work.
struct PartialExtraction;

#[async_trait]
impl ExtractionHook for PartialExtraction {
    async fn extract(
        &self,
        _ctx: &ExtractCtx<'_>,
    ) -> anyhow::Result<crate::consolidation::hooks::ExtractionReport> {
        Ok(crate::consolidation::hooks::ExtractionReport {
            partial: true,
            ..Default::default()
        })
    }
}

const REPORTED_MODEL: &str = "reported-model";

fn extraction_model(model_id: &str) -> crate::consolidation::manifest::ExtractionModel {
    crate::consolidation::manifest::ExtractionModel {
        model_id: model_id.into(),
        model_sha256: "abc123".into(),
        prompt_version: "1".into(),
    }
}

/// Reports the model it ran.
struct ModelExtraction(&'static str);

#[async_trait]
impl ExtractionHook for ModelExtraction {
    async fn extract(
        &self,
        _ctx: &ExtractCtx<'_>,
    ) -> anyhow::Result<crate::consolidation::hooks::ExtractionReport> {
        Ok(crate::consolidation::hooks::ExtractionReport {
            partial: false,
            model: Some(extraction_model(self.0)),
        })
    }

    async fn model(&self) -> Option<crate::consolidation::manifest::ExtractionModel> {
        Some(extraction_model(self.0))
    }
}

/// Knows its model up front but reports none, and keeps the model the manifest
/// on disk named when the pass began.
struct QuietModelExtraction {
    manifest_path: PathBuf,
    seen: Mutex<Option<crate::consolidation::manifest::ExtractionModel>>,
}

#[async_trait]
impl ExtractionHook for QuietModelExtraction {
    async fn extract(
        &self,
        _ctx: &ExtractCtx<'_>,
    ) -> anyhow::Result<crate::consolidation::hooks::ExtractionReport> {
        let on_disk = RunManifest::load(&self.manifest_path).unwrap().unwrap();
        *self.seen.lock().unwrap() = on_disk.extraction_model;
        Ok(Default::default())
    }

    async fn model(&self) -> Option<crate::consolidation::manifest::ExtractionModel> {
        Some(extraction_model(REPORTED_MODEL))
    }
}

/// Keeps the source the run gave it.
struct RecordingExtraction(Arc<Mutex<Vec<String>>>);

#[async_trait]
impl ExtractionHook for RecordingExtraction {
    async fn extract(
        &self,
        ctx: &ExtractCtx<'_>,
    ) -> anyhow::Result<crate::consolidation::hooks::ExtractionReport> {
        self.0.lock().unwrap().push(ctx.source.clone());
        Ok(Default::default())
    }
}

/// A writer that refuses to append the rollback marker while `marker_fails` is
/// set, and reports itself poisoned on any append while `poisoned` is set.
struct FlakyWriter {
    inner: WalWriter<SystemClock>,
    marker_fails: Arc<AtomicBool>,
    poisoned: Arc<AtomicBool>,
}

impl LogWriter for FlakyWriter {
    fn append(&mut self, event: &LogEvent) -> Result<LogOffset, WalError> {
        if self.poisoned.load(Ordering::SeqCst) {
            return Err(WalError::Poisoned);
        }
        let marker = matches!(event.payload, LogPayload::RunRolledBack { .. });
        if marker && self.marker_fails.load(Ordering::SeqCst) {
            return Err(WalError::Io(std::io::Error::other(
                "injected append failure",
            )));
        }
        self.inner.append(event)
    }

    fn log_id(&self) -> uuid::Uuid {
        self.inner.log_id()
    }

    fn head(&self) -> Option<LogOffset> {
        self.inner.head()
    }
}

/// Reopens the store, failing first, or poisoning the log afterwards, when told to.
pub(super) struct Reopen {
    database_path: PathBuf,
    pub(super) log: SharedLog,
    embedder: Arc<dyn ContentEmbedder>,
    reopen_fails: Arc<AtomicBool>,
    poison_on_reopen: Arc<AtomicBool>,
    writer_poisoned: Arc<AtomicBool>,
}

#[async_trait]
impl StoreReopener for Reopen {
    async fn reopen(&self) -> anyhow::Result<DefaultGraph> {
        anyhow::ensure!(
            !self.reopen_fails.load(Ordering::SeqCst),
            "injected reopen failure"
        );
        let store = open_on(&self.database_path, &self.log, &self.embedder).await?;
        if self.poison_on_reopen.load(Ordering::SeqCst) {
            self.writer_poisoned.store(true, Ordering::SeqCst);
            // The failed append leaves the log poisoned, which a replay refuses.
            store
                .insert(note("written to poison the log"))
                .await
                .unwrap_err();
        }
        Ok(store)
    }
}

pub(super) async fn open_on(
    database_path: &Path,
    log: &SharedLog,
    embedder: &Arc<dyn ContentEmbedder>,
) -> anyhow::Result<DefaultGraph> {
    let store = DefaultGraph::open(database_path.to_str().unwrap(), GraphConfig::new(DIMS))
        .await?
        .with_log(log.clone())
        .await?
        .with_embedder(embedder.clone());
    if store.needs_backfill().await? {
        store.backfill_log_from_projection().await?;
    }
    Ok(store)
}

pub(super) struct Env {
    pub(super) dir: tempfile::TempDir,
    pub(super) log: SharedLog,
    pub(super) embedder: Arc<dyn ContentEmbedder>,
    pub(super) marker_fails: Arc<AtomicBool>,
    pub(super) reopen_fails: Arc<AtomicBool>,
    pub(super) poison_on_reopen: Arc<AtomicBool>,
    writer_poisoned: Arc<AtomicBool>,
}

impl Env {
    pub(super) fn new() -> Self {
        Self::with_embedder(Arc::new(TopicEmbedder))
    }

    pub(super) fn with_embedder(embedder: Arc<dyn ContentEmbedder>) -> Self {
        let dir = tempfile::tempdir().unwrap();
        let log_dir = dir.path().join("events");
        let marker_fails = Arc::new(AtomicBool::new(false));
        let writer_poisoned = Arc::new(AtomicBool::new(false));
        let writer = FlakyWriter {
            inner: event_log::open_writer(&log_dir, WAL).unwrap(),
            marker_fails: marker_fails.clone(),
            poisoned: writer_poisoned.clone(),
        };
        let log =
            event_log::shared_log(writer, &log_dir, BloomConfig::default(), None, None).unwrap();
        Self {
            dir,
            log,
            embedder,
            marker_fails,
            reopen_fails: Default::default(),
            poison_on_reopen: Default::default(),
            writer_poisoned,
        }
    }

    pub(super) fn database_path(&self) -> PathBuf {
        self.dir.path().join("liam.db")
    }

    /// The store as the daemon opens it: attached to the log and caught up.
    pub(super) async fn open(&self) -> SharedStore {
        let store = open_on(&self.database_path(), &self.log, &self.embedder)
            .await
            .unwrap();
        store.catch_up().await.unwrap();
        SharedStore::new(store)
    }

    pub(super) async fn seeded(&self) -> SharedStore {
        let shared = self.open().await;
        let store = shared.get().await.unwrap();
        for i in 0..TOPICS {
            store.insert(note(&topic(i))).await.unwrap();
        }
        store.insert(note(DUPLICATE)).await.unwrap();
        drop(store);
        shared
    }

    /// A probe runner that fails the run once the baseline is taken.
    pub(super) fn regressing(&self) -> Arc<Probes> {
        Arc::new(Probes {
            regress_once_present: Some(probe_set_path_for(&self.database_path())),
            first_queries: Default::default(),
        })
    }

    pub(super) fn consolidator(
        &self,
        maintenance: Arc<dyn Maintenance>,
        probes: Arc<dyn ProbeRunner>,
    ) -> Consolidator {
        self.consolidator_with(maintenance, probes, ConsolidationHookSet::default())
    }

    pub(super) fn consolidator_with(
        &self,
        maintenance: Arc<dyn Maintenance>,
        probes: Arc<dyn ProbeRunner>,
        hooks: ConsolidationHookSet,
    ) -> Consolidator {
        self.consolidator_drawing(maintenance, probes, hooks, PROBE_COUNT)
    }

    /// A consolidator that draws up to `probe_count` probes.
    pub(super) fn consolidator_drawing(
        &self,
        maintenance: Arc<dyn Maintenance>,
        probes: Arc<dyn ProbeRunner>,
        hooks: ConsolidationHookSet,
        probe_count: usize,
    ) -> Consolidator {
        let settings = RunSettings {
            probe_recall_margin: MARGIN,
            dedup_similarity_threshold: THRESHOLD,
            snapshot_dir: self.dir.path().join("snapshots"),
            probe_count,
            tier_cooldown_runs: COOLDOWN_RUNS,
        };
        let identity = Identity {
            embedder: fingerprint(),
        };
        let parts = Parts {
            embedder: self.embedder.clone(),
            hooks,
            maintenance,
            reopener: Arc::new(Reopen {
                database_path: self.database_path(),
                log: self.log.clone(),
                embedder: self.embedder.clone(),
                reopen_fails: self.reopen_fails.clone(),
                poison_on_reopen: self.poison_on_reopen.clone(),
                writer_poisoned: self.writer_poisoned.clone(),
            }),
            probes,
        };
        Consolidator::new(self.database_path(), settings, identity, parts).with_seed(SEED)
    }

    pub(super) fn manifest(&self) -> RunManifest {
        RunManifest::load(&manifest_path_for(&self.database_path()))
            .unwrap()
            .unwrap()
    }

    /// Files left under the snapshot directory, in any run's subdirectory.
    pub(super) fn snapshot_files(&self) -> usize {
        fn count(dir: &Path) -> usize {
            std::fs::read_dir(dir)
                .map(|entries| {
                    entries
                        .flatten()
                        .map(|entry| {
                            if entry.path().is_dir() {
                                count(&entry.path())
                            } else {
                                1
                            }
                        })
                        .sum()
                })
                .unwrap_or(0)
        }
        count(&self.dir.path().join("snapshots"))
    }
}

pub(super) fn note(content: &str) -> NewNode {
    NewNode::now("fact", content, content).with_producer("client:mcp")
}

pub(super) fn fingerprint() -> EmbedderFingerprint {
    EmbedderFingerprint {
        provider: "mock".into(),
        model: "topics".into(),
        dims: DIMS,
        prompt_scheme: 1,
    }
}

pub(super) type Links = BTreeSet<(String, String)>;

/// What the store holds, by content: its live nodes and the pairs the edges link.
pub(super) async fn state(shared: &SharedStore) -> (BTreeSet<String>, Links) {
    let store = shared.get().await.unwrap();
    let mut contents = BTreeSet::new();
    let mut links = BTreeSet::new();
    let changes = store.changes_since(BEGINNING).await.unwrap();
    for change in changes.iter().filter(|change| !change.closed) {
        let Some(node) = store.get(&change.id, ALL_LIVE).await.unwrap() else {
            continue;
        };
        contents.insert(node.retrieved.as_text().to_string());
        for other in store.neighbors(&change.id, ALL_LIVE).await.unwrap() {
            let Some(other) = store.get(&other, ALL_LIVE).await.unwrap() else {
                continue;
            };
            links.insert((
                node.retrieved.as_text().to_string(),
                other.retrieved.as_text().to_string(),
            ));
        }
    }
    (contents, links)
}

pub(super) fn maintenance() -> Arc<CountingMaintenance> {
    Arc::new(CountingMaintenance::default())
}

pub(super) fn duplicate_links() -> Links {
    BTreeSet::from([
        (DUPLICATE.to_owned(), topic(0)),
        (topic(0), DUPLICATE.to_owned()),
    ])
}

#[test]
fn the_forward_steps_run_in_this_order() {
    // Assert
    assert_eq!(
        STEPS,
        [
            "snapshot",
            "baseline",
            "dedup",
            "maintenance",
            "extract",
            "summarize",
            "tier",
            "probes"
        ]
    );
}

#[tokio::test]
async fn a_run_whose_probes_hold_is_committed() {
    // Arrange
    let env = Env::new();
    let shared = env.seeded().await;
    let steps = maintenance();
    let run = env.consolidator(steps.clone(), honest());

    // Act
    let manifest = run.consolidate(&shared).await.unwrap();

    // Assert
    assert_eq!(manifest.outcome, Some(RunOutcome::Committed));
    assert_eq!(steps.runs.load(Ordering::SeqCst), 1);
    let finished: Vec<&str> = manifest
        .completed_steps
        .iter()
        .map(String::as_str)
        .filter(|step| !step.ends_with(":skipped"))
        .collect();
    assert_eq!(finished, STEPS);
    let (contents, links) = state(&shared).await;
    assert_eq!(contents.len(), TOPICS + 1);
    assert_eq!(links, duplicate_links());
    assert_eq!(env.snapshot_files(), 0);
    assert_eq!(env.manifest(), manifest);
}

#[tokio::test]
async fn maintenance_and_hooks_are_given_the_runs_write_source() {
    // Arrange
    let env = Env::new();
    let shared = env.seeded().await;
    let steps = maintenance();
    let extracted = Arc::new(Mutex::new(Vec::new()));
    let hooks = ConsolidationHookSet {
        extraction: Some(Arc::new(RecordingExtraction(extracted.clone()))),
        ..Default::default()
    };
    let run = env.consolidator_with(steps.clone(), honest(), hooks);

    // Act
    let manifest = run.consolidate(&shared).await.unwrap();

    // Assert
    let source = manifest.write_source();
    assert_eq!(
        *steps.sources.lock().unwrap(),
        std::slice::from_ref(&source)
    );
    assert_eq!(*extracted.lock().unwrap(), [source]);
}

#[tokio::test]
async fn a_store_with_no_live_node_is_committed_without_the_gate() {
    // Arrange
    let env = Env::new();
    let shared = env.open().await;
    let run = env.consolidator(maintenance(), env.regressing());

    // Act
    let manifest = run.consolidate(&shared).await.unwrap();

    // Assert
    assert_eq!(manifest.outcome, Some(RunOutcome::Committed));
}

#[tokio::test]
async fn a_probe_count_of_zero_is_refused_before_anything_is_written() {
    // Arrange
    let env = Env::new();
    let shared = env.seeded().await;
    let mut run = env.consolidator(maintenance(), honest());
    run.settings.probe_count = 0;

    // Act
    let result = run.consolidate(&shared).await;

    // Assert
    assert!(result.is_err());
    assert!(!manifest_path_for(&env.database_path()).exists());
    assert_eq!(env.snapshot_files(), 0);
}

#[tokio::test]
async fn hook_steps_record_skipped_when_unconfigured_and_partial_when_they_fail() {
    // Arrange
    let env = Env::new();
    let shared = env.seeded().await;
    let hooks = ConsolidationHookSet {
        tiering: Some(Arc::new(FailingTier)),
        ..Default::default()
    };
    let run = env.consolidator_with(maintenance(), honest(), hooks);

    // Act
    let manifest = run.consolidate(&shared).await.unwrap();

    // Assert
    assert_eq!(manifest.outcome, Some(RunOutcome::Committed));
    assert!(manifest.is_complete("extract:skipped"));
    assert!(manifest.is_complete("summarize:skipped"));
    assert!(manifest.is_complete("tier:partial"));
    assert!(!manifest.is_complete("tier:skipped"));
}

#[tokio::test]
async fn an_extraction_part_that_reports_partial_work_is_recorded_as_partial() {
    // Arrange
    let env = Env::new();
    let shared = env.seeded().await;
    let hooks = ConsolidationHookSet {
        extraction: Some(Arc::new(PartialExtraction)),
        ..Default::default()
    };
    let run = env.consolidator_with(maintenance(), honest(), hooks);

    // Act
    let manifest = run.consolidate(&shared).await.unwrap();

    // Assert
    assert_eq!(manifest.outcome, Some(RunOutcome::Committed));
    assert!(manifest.is_complete("extract:partial"));
    assert!(!manifest.is_complete("extract:skipped"));
}

#[tokio::test]
async fn the_model_an_extraction_part_reports_is_recorded_in_the_saved_manifest() {
    // Arrange
    let env = Env::new();
    let shared = env.seeded().await;
    let hooks = ConsolidationHookSet {
        extraction: Some(Arc::new(ModelExtraction(REPORTED_MODEL))),
        ..Default::default()
    };
    let run = env.consolidator_with(maintenance(), honest(), hooks);

    // Act
    run.consolidate(&shared).await.unwrap();

    // Assert
    let recorded = env
        .manifest()
        .extraction_model
        .expect("a model was recorded");
    assert_eq!(recorded.model_id, REPORTED_MODEL);
    assert_eq!(recorded.model_sha256, "abc123");
}

#[tokio::test]
async fn the_model_is_in_the_manifest_before_the_pass_starts_and_stays_when_none_is_reported() {
    // Arrange
    let env = Env::new();
    let shared = env.seeded().await;
    let hook = Arc::new(QuietModelExtraction {
        manifest_path: manifest_path_for(&env.database_path()),
        seen: Mutex::new(None),
    });
    let hooks = ConsolidationHookSet {
        extraction: Some(hook.clone()),
        ..Default::default()
    };
    let run = env.consolidator_with(maintenance(), honest(), hooks);

    // Act
    run.consolidate(&shared).await.unwrap();

    // Assert
    let expected = Some(extraction_model(REPORTED_MODEL));
    assert_eq!(*hook.seen.lock().unwrap(), expected);
    assert_eq!(env.manifest().extraction_model, expected);
}

async fn crash_after_extracting_with(env: &Env, model_id: &'static str) -> SharedStore {
    let shared = env.seeded().await;
    let hooks = ConsolidationHookSet {
        extraction: Some(Arc::new(ModelExtraction(model_id))),
        ..Default::default()
    };
    let mut crashing = env.consolidator_with(maintenance(), honest(), hooks);
    crashing.crash_after = Some("extract");
    assert!(crashing.consolidate(&shared).await.is_err());
    drop(shared);
    env.open().await
}

#[tokio::test]
async fn a_run_resumes_under_the_extraction_model_it_began_with() {
    // Arrange
    let env = Env::new();
    let reopened = crash_after_extracting_with(&env, REPORTED_MODEL).await;
    let hooks = ConsolidationHookSet {
        extraction: Some(Arc::new(ModelExtraction(REPORTED_MODEL))),
        ..Default::default()
    };

    // Act
    let resumed = env
        .consolidator_with(maintenance(), honest(), hooks)
        .consolidate(&reopened)
        .await
        .unwrap();

    // Assert
    assert_eq!(resumed.outcome, Some(RunOutcome::Committed));
}

#[tokio::test]
async fn a_run_is_rolled_back_when_the_extraction_model_changed_since_the_crash() {
    // Arrange
    let env = Env::new();
    let reopened = crash_after_extracting_with(&env, REPORTED_MODEL).await;
    let hooks = ConsolidationHookSet {
        extraction: Some(Arc::new(ModelExtraction("another-model"))),
        ..Default::default()
    };

    // Act
    let resumed = env
        .consolidator_with(maintenance(), honest(), hooks)
        .consolidate(&reopened)
        .await
        .unwrap();

    // Assert
    assert_eq!(resumed.outcome, Some(RunOutcome::RolledBack));
}

#[tokio::test]
async fn a_committed_run_saved_in_the_previous_layout_does_not_block_the_next_run() {
    // Arrange
    let env = Env::new();
    let shared = env.seeded().await;
    let first = env
        .consolidator(maintenance(), honest())
        .consolidate(&shared)
        .await
        .unwrap();
    let path = manifest_path_for(&env.database_path());
    let text = std::fs::read_to_string(&path).unwrap();
    let previous_layout: String = text
        .lines()
        .filter(|line| !line.contains("extraction_model"))
        .map(|line| line.replace("\"version\": 4", "\"version\": 3") + "\n")
        .collect();
    assert_ne!(previous_layout, text);
    std::fs::write(&path, previous_layout).unwrap();

    // Act
    let next = env
        .consolidator(maintenance(), honest())
        .consolidate(&shared)
        .await
        .unwrap();

    // Assert
    assert_eq!(next.outcome, Some(RunOutcome::Committed));
    assert_ne!(next.run_id, first.run_id);
}

#[tokio::test]
async fn a_crash_after_any_forward_step_resumes_to_the_same_committed_store() {
    // Arrange
    let reference = Env::new();
    let seeded = reference.seeded().await;
    reference
        .consolidator(maintenance(), honest())
        .consolidate(&seeded)
        .await
        .unwrap();
    let expected = state(&seeded).await;

    for point in STEPS {
        let env = Env::new();
        let steps = maintenance();
        let mut crashing = env.consolidator(steps.clone(), honest());
        crashing.crash_after = Some(point);

        // Act
        let crashed = crashing.consolidate(&env.seeded().await).await;
        let reopened = env.open().await;
        let resumed = env
            .consolidator(steps.clone(), honest())
            .consolidate(&reopened)
            .await
            .unwrap_or_else(|error| panic!("after {point}: {error:#}"));

        // Assert
        assert!(crashed.is_err(), "crash after {point}");
        assert_eq!(
            resumed.outcome,
            Some(RunOutcome::Committed),
            "after {point}"
        );
        assert_eq!(state(&reopened).await, expected, "after {point}");
        assert_eq!(steps.runs.load(Ordering::SeqCst), 1, "after {point}");
    }
}

#[tokio::test]
async fn a_crash_after_the_snapshot_is_published_leaves_nothing_behind_once_resumed() {
    // Arrange
    let env = Env::new();
    let mut crashing = env.consolidator(maintenance(), honest());
    crashing.crash_after = Some("snapshot:published");
    assert!(crashing.consolidate(&env.seeded().await).await.is_err());
    let orphaned = env.snapshot_files();
    let reopened = env.open().await;

    // Act
    let resumed = env
        .consolidator(maintenance(), honest())
        .consolidate(&reopened)
        .await
        .unwrap();

    // Assert
    assert!(orphaned > 0, "the crash left a published snapshot");
    assert_eq!(resumed.outcome, Some(RunOutcome::Committed));
    assert_eq!(env.snapshot_files(), 0);
}

#[tokio::test]
async fn a_fresh_run_removes_the_snapshots_of_runs_that_can_no_longer_resume() {
    // Arrange
    let env = Env::new();
    let dead = env.dir.path().join("snapshots").join(DEAD_RUN);
    run_dirs::claim(&dead, &env.database_path()).unwrap();
    std::fs::write(
        dead.join(format!("{DEAD_RUN}.db")),
        b"nothing can resume it",
    )
    .unwrap();
    let shared = env.seeded().await;

    // Act
    env.consolidator(maintenance(), honest())
        .consolidate(&shared)
        .await
        .unwrap();

    // Assert
    assert_eq!(env.snapshot_files(), 0);
}

#[tokio::test]
async fn the_dedup_pass_continues_where_the_last_committed_run_stopped() {
    // Arrange: more nodes than one pass scans, with the only duplicate pair last.
    let env = Env::with_embedder(Arc::new(ManyEmbedder));
    let shared = env.open().await;
    {
        let store = shared.get().await.unwrap();
        for i in 0..MANY_NODES {
            store.insert(note(&format!("x{i}"))).await.unwrap();
        }
        store
            .insert(note(&format!("y{}", MANY_NODES - 1)))
            .await
            .unwrap();
    }
    let linked = || async { state(&shared).await.1 };
    let mut first = env.consolidator(maintenance(), honest());
    first.settings.dedup_similarity_threshold = NEARLY_EXACT;
    let mut second = env.consolidator(maintenance(), honest());
    second.settings.dedup_similarity_threshold = NEARLY_EXACT;

    // Act
    first.consolidate(&shared).await.unwrap();
    let after_first = linked().await;
    second.consolidate(&shared).await.unwrap();
    let after_second = linked().await;

    // Assert
    assert!(after_first.is_empty(), "the pair is past the first pass");
    let last = format!("x{}", MANY_NODES - 1);
    let twin = format!("y{}", MANY_NODES - 1);
    assert_eq!(
        after_second,
        BTreeSet::from([(last.clone(), twin.clone()), (twin, last)])
    );
}

/// An embedder with nothing loaded: every call fails.
struct EmptySlot;

#[async_trait]
impl ContentEmbedder for EmptySlot {
    async fn embed(&self, _text: &str) -> Result<Vec<f32>, EmbedError> {
        Err("the embedder is not loaded yet".into())
    }
}

#[tokio::test]
async fn a_run_with_no_embedder_commits_and_leaves_the_dedup_cursor_where_it_was() {
    // Arrange
    let env = Env::with_embedder(Arc::new(EmptySlot));
    let shared = env.seeded().await;

    // Act
    let manifest = env
        .consolidator(maintenance(), honest())
        .consolidate(&shared)
        .await
        .unwrap();

    // Assert
    assert_eq!(manifest.outcome, Some(RunOutcome::Committed));
    let cursor = dedup_cursor::cursor_path_for(&env.database_path());
    assert_eq!(dedup_cursor::load(&cursor).unwrap(), None);
}

#[tokio::test]
async fn nodes_a_run_could_not_embed_are_deduplicated_once_the_embedder_is_loaded() {
    // Arrange: a first run with nothing loaded, then one with the model
    let env = Env::with_embedder(Arc::new(EmptySlot));
    let shared = env.seeded().await;
    env.consolidator(maintenance(), honest())
        .consolidate(&shared)
        .await
        .unwrap();
    let mut loaded = env.consolidator(maintenance(), honest());
    loaded.parts.embedder = Arc::new(TopicEmbedder);

    // Act
    loaded.consolidate(&shared).await.unwrap();

    // Assert
    assert!(
        !state(&shared).await.1.is_empty(),
        "the duplicate is linked"
    );
}

/// Counts every embed call, then answers like the embedder it wraps.
struct CountingEmbedder {
    inner: Arc<dyn ContentEmbedder>,
    calls: AtomicUsize,
}

impl CountingEmbedder {
    fn over(inner: Arc<dyn ContentEmbedder>) -> Arc<Self> {
        Arc::new(Self {
            inner,
            calls: AtomicUsize::new(0),
        })
    }

    fn calls(&self) -> usize {
        self.calls.load(Ordering::SeqCst)
    }
}

#[async_trait]
impl ContentEmbedder for CountingEmbedder {
    async fn embed(&self, text: &str) -> Result<Vec<f32>, EmbedError> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        self.inner.embed(text).await
    }
}

/// The embedder of a store whose provider is none.
struct AbsentEmbedder;

#[async_trait]
impl ContentEmbedder for AbsentEmbedder {
    async fn embed(&self, _text: &str) -> Result<Vec<f32>, EmbedError> {
        Err(Box::new(ModelError::Absent))
    }
}

#[tokio::test]
async fn an_absent_embedder_skips_dedup_with_one_info_line_and_one_embed_call() {
    // Arrange: a run that moved the cursor, then many new nodes
    let env = Env::new();
    let shared = env.seeded().await;
    env.consolidator(maintenance(), honest())
        .consolidate(&shared)
        .await
        .unwrap();
    let cursor_path = dedup_cursor::cursor_path_for(&env.database_path());
    let cursor_before = dedup_cursor::load(&cursor_path).unwrap();
    {
        let store = shared.get().await.unwrap();
        for i in 0..ABSENT_RUN_NODES {
            store.insert(note(&format!("x{i}"))).await.unwrap();
        }
    }
    let absent = CountingEmbedder::over(Arc::new(AbsentEmbedder));
    let mut run = env.consolidator(maintenance(), honest());
    run.parts.embedder = absent.clone();
    let (events, _guard) = count_events(DEDUP_TARGET);

    // Act
    let manifest = run.consolidate(&shared).await.unwrap();

    // Assert
    assert!(cursor_before.is_some(), "the first run moved the cursor");
    assert_eq!(manifest.outcome, Some(RunOutcome::Committed));
    assert_eq!(absent.calls(), 1);
    assert_eq!(dedup_cursor::load(&cursor_path).unwrap(), cursor_before);
    assert_eq!(events.at(Level::INFO), 1);
    assert_eq!(events.at(Level::WARN), 0);
}

/// Counts loads and fails them: a dormant slot must never ask for one.
struct RefusingLoader(AtomicUsize);

impl crate::models::EmbedderLoader for RefusingLoader {
    fn load(&self) -> anyhow::Result<Arc<dyn liam_model::Embedder>> {
        self.0.fetch_add(1, Ordering::SeqCst);
        anyhow::bail!("a consolidation run must not load the model")
    }
}

struct NoRelief;

impl crate::memory_relief::FreedMemory for NoRelief {
    fn release(&self) {}
}

#[tokio::test(start_paused = true)]
async fn a_dormant_embedder_skips_dedup_with_no_load_and_the_cursor_unchanged() {
    // Arrange: a run that moved the cursor, then many new nodes
    let env = Env::new();
    let shared = env.seeded().await;
    env.consolidator(maintenance(), honest())
        .consolidate(&shared)
        .await
        .unwrap();
    let cursor_path = dedup_cursor::cursor_path_for(&env.database_path());
    let cursor_before = dedup_cursor::load(&cursor_path).unwrap();
    {
        let store = shared.get().await.unwrap();
        for i in 0..ABSENT_RUN_NODES {
            store.insert(note(&format!("x{i}"))).await.unwrap();
        }
    }
    let loader = Arc::new(RefusingLoader(AtomicUsize::new(0)));
    let slot = Arc::new(crate::models::EmbedderSlot::on_demand(
        loader.clone(),
        std::time::Duration::from_secs(60),
        Arc::new(NoRelief),
        tokio_util::sync::CancellationToken::new(),
    ));
    let mut run = env.consolidator(maintenance(), honest());
    run.parts.embedder = Arc::new(crate::models::StoreEmbedder(Arc::new(
        crate::models::SlotEmbedder::new(slot, 8),
    )));

    // Act
    let manifest = run.consolidate(&shared).await.unwrap();

    // Assert
    assert!(cursor_before.is_some(), "the first run moved the cursor");
    assert_eq!(manifest.outcome, Some(RunOutcome::Committed));
    assert_eq!(loader.0.load(Ordering::SeqCst), 0);
    assert_eq!(dedup_cursor::load(&cursor_path).unwrap(), cursor_before);
}

#[tokio::test]
async fn an_absent_embedder_leaves_the_resume_position_where_the_caller_passed_it() {
    // Arrange
    let env = Env::new();
    let shared = env.seeded().await;
    let store = shared.get().await.unwrap();
    store.insert(note("x")).await.unwrap();
    let after = Some(crate::consolidation::dedup::ScanPosition {
        tx_from: Millis(0),
        rowid: 0,
    });

    // Act
    let report = crate::consolidation::dedup::merge_near_duplicates(
        &store,
        &AbsentEmbedder,
        after,
        ALL_LIVE,
        THRESHOLD,
        "consolidation:run-1",
    )
    .await
    .unwrap();

    // Assert
    assert!(report.embedder_absent);
    assert_eq!(report.resume_from, after);
}

#[tokio::test]
async fn a_store_left_by_an_absent_run_is_deduplicated_by_a_working_embedder() {
    // Arrange
    let env = Env::new();
    let shared = env.seeded().await;
    let mut absent = env.consolidator(maintenance(), honest());
    absent.parts.embedder = Arc::new(AbsentEmbedder);
    absent.consolidate(&shared).await.unwrap();
    let mut run = env.consolidator(maintenance(), honest());
    run.parts.embedder = Arc::new(TopicEmbedder);

    // Act
    run.consolidate(&shared).await.unwrap();

    // Assert
    assert_eq!(state(&shared).await.1, duplicate_links());
}

const LOCAL_MODEL: &str = "snowflake-arctic-embed";

fn fingerprint_of(provider: &str, model: &str) -> EmbedderFingerprint {
    EmbedderFingerprint {
        provider: provider.to_owned(),
        model: model.to_owned(),
        dims: DIMS,
        prompt_scheme: 1,
    }
}

/// A consolidator that runs as `provider` would, with the embedder it would have.
fn consolidator_under(
    env: &Env,
    fingerprint: EmbedderFingerprint,
    embedder: Arc<dyn ContentEmbedder>,
) -> Consolidator {
    let mut run = env.consolidator(maintenance(), honest());
    run.identity.embedder = fingerprint;
    run.parts.embedder = embedder;
    run
}

fn under_none(env: &Env) -> Consolidator {
    consolidator_under(
        env,
        fingerprint_of(NONE_PROVIDER, ""),
        Arc::new(AbsentEmbedder),
    )
}

fn under_local(env: &Env) -> Consolidator {
    consolidator_under(
        env,
        fingerprint_of(LOCAL_PROVIDER, LOCAL_MODEL),
        Arc::new(TopicEmbedder),
    )
}

async fn crash_after_extract(run: &mut Consolidator, shared: &SharedStore) {
    run.crash_after = Some("extract");
    assert!(run.consolidate(shared).await.is_err());
}

#[tokio::test]
async fn a_run_that_crashed_under_none_resumes_and_commits_under_none() {
    // Arrange
    let env = Env::new();
    let shared = env.seeded().await;
    crash_after_extract(&mut under_none(&env), &shared).await;
    drop(shared);
    let reopened = env.open().await;
    let crashed_run = env.manifest().run_id;

    // Act
    let resumed = under_none(&env).consolidate(&reopened).await.unwrap();

    // Assert
    assert_eq!(resumed.run_id, crashed_run);
    assert_eq!(resumed.outcome, Some(RunOutcome::Committed));
}

#[tokio::test]
async fn a_run_that_crashed_under_local_is_rolled_back_under_none_and_the_next_run_commits() {
    // Arrange
    let env = Env::new();
    let shared = env.seeded().await;
    crash_after_extract(&mut under_local(&env), &shared).await;
    drop(shared);
    let reopened = env.open().await;

    // Act
    let restarted = under_none(&env).consolidate(&reopened).await.unwrap();
    let next = under_none(&env).consolidate(&reopened).await.unwrap();

    // Assert
    assert_eq!(restarted.outcome, Some(RunOutcome::RolledBack));
    assert_eq!(next.outcome, Some(RunOutcome::Committed));
    assert_ne!(next.run_id, restarted.run_id);
}

#[test]
fn a_leftover_that_cannot_be_removed_is_left_in_place_and_does_not_stop_the_run() {
    // Arrange
    let dir = tempfile::tempdir().unwrap();
    let a_directory_named_as_a_file = dir.path().join("leftover.db");
    let unreadable_parent = dir.path().join("not-a-dir");
    let below_a_file = unreadable_parent.join("leftover-dir");
    std::fs::create_dir(&a_directory_named_as_a_file).unwrap();
    std::fs::write(&unreadable_parent, b"x").unwrap();
    let missing = dir.path().join("never-made");

    // Act
    remove_if_present(&a_directory_named_as_a_file);
    remove_run_dir(&below_a_file);
    remove_if_present(&missing);
    remove_run_dir(&missing);

    // Assert
    assert!(a_directory_named_as_a_file.is_dir());
    assert!(unreadable_parent.is_file());
}

const SWEEP_KIND: &str = "scrap";
const SWEEP_CONTENT: &str = "scrap";
const SWEEP_PRODUCER: &str = "client:mcp";
/// Lets a node pass the 1 ms age a sweep needs on the real clock.
const SWEEP_AGE_WAIT: std::time::Duration = std::time::Duration::from_millis(5);
const OTHER_LOG_ID: uuid::Uuid = uuid::Uuid::from_u128(7);

fn offset(index: u64) -> LogOffset {
    LogOffset { segment: 0, index }
}

fn meta_with_log(log: Option<SnapshotLog>) -> SnapshotMeta {
    SnapshotMeta {
        snapshot_id: "snapshot".to_owned(),
        created_at: Millis(0),
        log,
        sha256: String::new(),
        bytes: 0,
    }
}

fn log_at(log_id: uuid::Uuid, head: Option<LogOffset>) -> SnapshotLog {
    SnapshotLog {
        log_id,
        cursor: None,
        head,
    }
}

#[test]
fn a_snapshot_of_the_same_log_with_a_head_starts_the_sweep_scan_there() {
    // Arrange
    let log_id = uuid::Uuid::from_u128(1);
    let meta = meta_with_log(Some(log_at(log_id, Some(offset(4)))));

    // Act
    let start = sweep_start(Some(&meta), Some(log_id));

    // Assert
    assert_eq!(start, Some(offset(4)));
}

#[test]
fn a_snapshot_that_cannot_vouch_for_the_log_starts_the_sweep_scan_at_the_beginning() {
    // Arrange
    let log_id = uuid::Uuid::from_u128(1);
    let cases = [
        ("no meta", None, Some(log_id)),
        ("no log recorded", Some(meta_with_log(None)), Some(log_id)),
        (
            "no head recorded",
            Some(meta_with_log(Some(log_at(log_id, None)))),
            Some(log_id),
        ),
        (
            "another log",
            Some(meta_with_log(Some(log_at(OTHER_LOG_ID, Some(offset(4)))))),
            Some(log_id),
        ),
        (
            "the store has no log id",
            Some(meta_with_log(Some(log_at(log_id, Some(offset(4)))))),
            None,
        ),
    ];

    for (name, meta, stored) in cases {
        // Act
        let start = sweep_start(meta.as_ref(), stored);

        // Assert
        assert_eq!(start, None, "{name}");
    }
}

/// Q swept, a snapshot taken, then R swept, all under the manifest's source.
struct SweepsAroundASnapshot {
    shared: SharedStore,
    manifest: RunManifest,
    q: NodeId,
    r: NodeId,
}

async fn sweeps_around_a_snapshot(env: &Env) -> SweepsAroundASnapshot {
    let shared = env.open().await;
    let manifest = RunManifest::new("run-1".to_owned(), SEED, fingerprint(), Millis(0));
    let source = manifest.write_source();
    let policy = RetentionPolicy::keep(SWEEP_KIND, Millis(1)).without_reclaim();
    let store = shared.get().await.unwrap();
    let node =
        || NewNode::now(SWEEP_KIND, SWEEP_CONTENT, SWEEP_CONTENT).with_producer(SWEEP_PRODUCER);
    let q = store.insert(node()).await.unwrap();
    tokio::time::sleep(SWEEP_AGE_WAIT).await;
    store.gc_from(&policy, &source).await.unwrap();
    let snapshot = store
        .snapshot(&env.dir.path().join("snapshots"))
        .await
        .unwrap();
    let r = store.insert(node()).await.unwrap();
    tokio::time::sleep(SWEEP_AGE_WAIT).await;
    store.gc_from(&policy, &source).await.unwrap();
    drop(store);
    let mut manifest = manifest;
    manifest.snapshot_meta_path = Some(snapshot.meta_path);
    SweepsAroundASnapshot {
        shared,
        manifest,
        q,
        r,
    }
}

#[tokio::test]
async fn the_sweeps_before_the_snapshot_are_not_scanned_again() {
    // Arrange
    let env = Env::new();
    let fixture = sweeps_around_a_snapshot(&env).await;
    let store = fixture.shared.get().await.unwrap();

    // Act
    let swept = swept_since_snapshot(&store, &fixture.manifest)
        .await
        .unwrap();

    // Assert
    assert_eq!(swept, HashSet::from([fixture.r]));
}

/// Rewrites the snapshot's metadata file as `edit` changes its JSON.
fn edit_meta(manifest: &RunManifest, edit: impl FnOnce(&mut serde_json::Value)) {
    let path = manifest.snapshot_meta_path.as_ref().unwrap();
    let mut meta: serde_json::Value =
        serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
    edit(&mut meta);
    std::fs::write(path, serde_json::to_vec(&meta).unwrap()).unwrap();
}

#[tokio::test]
async fn a_snapshot_that_cannot_be_used_leaves_every_sweep_of_the_run_in_view() {
    type Break = fn(&mut RunManifest);
    let breaks: [(&str, Break); 4] = [
        ("no meta path", |manifest| {
            manifest.snapshot_meta_path = None
        }),
        ("missing meta file", |manifest| {
            std::fs::remove_file(manifest.snapshot_meta_path.as_ref().unwrap()).unwrap();
        }),
        ("no head", |manifest| {
            edit_meta(manifest, |meta| {
                meta["log"]["head"] = serde_json::Value::Null
            });
        }),
        ("another log", |manifest| {
            edit_meta(manifest, |meta| {
                meta["log"]["log_id"] = OTHER_LOG_ID.to_string().into();
            });
        }),
    ];

    for (name, break_it) in breaks {
        // Arrange
        let env = Env::new();
        let mut fixture = sweeps_around_a_snapshot(&env).await;
        break_it(&mut fixture.manifest);
        let store = fixture.shared.get().await.unwrap();

        // Act
        let swept = swept_since_snapshot(&store, &fixture.manifest)
            .await
            .unwrap();

        // Assert
        assert_eq!(swept, HashSet::from([fixture.q, fixture.r]), "{name}");
    }
}

#[tokio::test]
async fn a_new_run_leaves_the_folders_it_did_not_create_in_the_snapshot_directory() {
    // Arrange
    let env = Env::new();
    let foreign = env.dir.path().join("snapshots").join("photos");
    std::fs::create_dir_all(&foreign).unwrap();
    std::fs::write(foreign.join("cat.jpg"), b"mine").unwrap();
    let shared = env.seeded().await;

    // Act
    env.consolidator(maintenance(), honest())
        .consolidate(&shared)
        .await
        .unwrap();

    // Assert
    assert_eq!(std::fs::read(foreign.join("cat.jpg")).unwrap(), b"mine");
}

#[tokio::test]
async fn a_new_run_leaves_the_run_folder_of_another_database() {
    // Arrange
    let env = Env::new();
    let other = env.dir.path().join("other.db");
    std::fs::write(&other, b"live").unwrap();
    let theirs = env.dir.path().join("snapshots").join(DEAD_RUN);
    run_dirs::claim(&theirs, &other).unwrap();
    let snapshot = theirs.join(format!("{DEAD_RUN}.db"));
    std::fs::write(&snapshot, b"theirs").unwrap();
    let shared = env.seeded().await;

    // Act
    env.consolidator(maintenance(), honest())
        .consolidate(&shared)
        .await
        .unwrap();

    // Assert
    assert_eq!(std::fs::read(&snapshot).unwrap(), b"theirs");
}
