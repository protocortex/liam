// SPDX-License-Identifier: Apache-2.0
//! The job over real database files and a real log: the tick's regression
//! tests now run through `consolidate()`, a rolled back run is undone while
//! the server keeps serving, and a crash's leftovers are reconciled.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;

use crate::mcp::MemoryServer;
use async_trait::async_trait;
use liam_daemon::config::Config;
use liam_daemon::consolidation::maintenance::refresh_clusters;
use liam_daemon::consolidation::manifest::{manifest_path_for, RunManifest, RunOutcome};
use liam_daemon::consolidation::probes::{run_probes, Probe, ProbeError, ProbeReport};
use liam_daemon::consolidation::run::{ProbeRunner, StoreReopener};
use liam_daemon::consolidation::settings::identity;
use liam_daemon::store_open::{open_database, open_store_on_log};
use liam_store::{DefaultGraph, FixedClock, GraphConfig, Millis, NewEdge, NewNode};

use super::*;
use crate::log_startup::test_support::{
    config_in, database_in, embedder, log_dir_in, log_over, standalone_log, ToggledWriter, DIMS,
};
use liam_daemon::memory_relief::FreedMemory;

const POLL: std::time::Duration = std::time::Duration::from_millis(5);
const WAIT_POLLS: usize = 2_000;
const DAY: i64 = 86_400_000;
/// The step name a manifest records once a rollback is committed to.
const ROLLBACK_PENDING: &str = "rollback:pending";

struct Harness {
    /// Owns the directory when the harness made it.
    _dir: Option<tempfile::TempDir>,
    root: PathBuf,
    config: Config,
    log: SharedLog,
    shutdown: Shutdown,
}

/// Frees nothing, for the tests that do not look at the release.
struct NoRelief;

impl FreedMemory for NoRelief {
    fn release(&self) {}
}

impl Harness {
    fn new() -> Self {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().to_path_buf();
        let log = standalone_log(&log_dir_in(&root));
        let mut harness = Self::over(&root, log);
        harness._dir = Some(dir);
        harness
    }

    /// A harness over files that already exist, with the given log.
    fn over(root: &Path, log: SharedLog) -> Self {
        let mut config = config_in(root);
        config.gc.episode_retention_days = 30;
        Self {
            _dir: None,
            root: root.to_path_buf(),
            config,
            log,
            shutdown: Shutdown::default(),
        }
    }

    async fn store_at(&self, now: Millis) -> (DefaultGraph, Arc<FixedClock>) {
        let clock = Arc::new(FixedClock::new(now));
        let store = DefaultGraph::open_with_clock(
            database_in(&self.root).to_str().unwrap(),
            GraphConfig::new(DIMS),
            clock.clone(),
        )
        .await
        .unwrap()
        .with_log(self.log.clone())
        .await
        .unwrap();
        (store, clock)
    }

    fn server(&self, store: DefaultGraph) -> MemoryServer {
        MemoryServer::new(store, embedder(), 30).with_shutdown(self.shutdown.token())
    }

    /// A server over `store` that embeds with `embedder`, for the tests that
    /// need one which is gated or counts.
    fn server_embedding(&self, store: DefaultGraph, embedder: Arc<dyn Embedder>) -> MemoryServer {
        MemoryServer::new(store, embedder, 30).with_shutdown(self.shutdown.token())
    }

    fn job(&self, server: &MemoryServer, probes: Arc<dyn ProbeRunner>) -> ConsolidationJob {
        self.job_reopening(server, probes, None)
    }

    fn job_reopening(
        &self,
        server: &MemoryServer,
        probes: Arc<dyn ProbeRunner>,
        reopener: Option<Arc<dyn StoreReopener>>,
    ) -> ConsolidationJob {
        self.job_with_hooks(server, probes, reopener, ConsolidationHookSet::default())
    }

    fn job_with_hooks(
        &self,
        server: &MemoryServer,
        probes: Arc<dyn ProbeRunner>,
        reopener: Option<Arc<dyn StoreReopener>>,
        hooks: ConsolidationHookSet,
    ) -> ConsolidationJob {
        self.job_measured(server, probes, reopener, hooks, None)
    }

    fn job_measured(
        &self,
        server: &MemoryServer,
        probes: Arc<dyn ProbeRunner>,
        reopener: Option<Arc<dyn StoreReopener>>,
        hooks: ConsolidationHookSet,
        metrics: Option<Arc<Metrics>>,
    ) -> ConsolidationJob {
        self.job_relieving(server, probes, reopener, hooks, metrics, Arc::new(NoRelief))
    }

    fn job_relieving(
        &self,
        server: &MemoryServer,
        probes: Arc<dyn ProbeRunner>,
        reopener: Option<Arc<dyn StoreReopener>>,
        hooks: ConsolidationHookSet,
        metrics: Option<Arc<Metrics>>,
        relief: Arc<dyn FreedMemory>,
    ) -> ConsolidationJob {
        ConsolidationJob::with_parts(
            JobSetup {
                keys: None,
                config: &self.config,
                database_path: &database_in(&self.root),
                log_dir: &log_dir_in(&self.root),
                log: self.log.clone(),
                embedder: embedder(),
                store: server.shared_store(),
                tick: server.tick_deps(),
                shutdown: &self.shutdown,
                metrics,
                relief,
            },
            probes,
            reopener,
            hooks,
        )
        .unwrap()
    }

    fn manifest_path(&self) -> std::path::PathBuf {
        manifest_path_for(&database_in(&self.root))
    }
}

fn honest() -> Arc<dyn ProbeRunner> {
    Arc::new(StoreProbes)
}

/// Scores the baseline honestly and every later run as a total loss.
struct RegressesAfterBaseline {
    calls: AtomicUsize,
}

#[async_trait]
impl ProbeRunner for RegressesAfterBaseline {
    async fn run(&self, store: &DefaultGraph, probes: &[Probe]) -> Result<ProbeReport, ProbeError> {
        let mut report = run_probes(store, probes).await?;
        if self.calls.fetch_add(1, Ordering::SeqCst) > 0 {
            report.scores.values_mut().for_each(|s| s.recall = 0.0);
        }
        Ok(report)
    }
}

fn regresses() -> Arc<dyn ProbeRunner> {
    Arc::new(RegressesAfterBaseline {
        calls: AtomicUsize::new(0),
    })
}

/// A node the retention rule leaves alone, so the run still has a probe.
async fn keep_one_fact(store: &DefaultGraph) {
    store
        .insert(NewNode::now("fact", "kept", "a fact that stays"))
        .await
        .unwrap();
}

async fn linked_pair(store: &DefaultGraph, kind: &str) {
    let a = store.insert(NewNode::now(kind, "a", "x")).await.unwrap();
    let b = store.insert(NewNode::now(kind, "b", "x")).await.unwrap();
    store.link(NewEdge::new(&a, &b, "mentions")).await.unwrap();
}

mod metrics;
mod relief;

#[tokio::test]
async fn the_tick_refreshes_clusters_after_the_sweep_through_a_consolidation_run() {
    // Arrange: nothing is old enough to sweep, which isolates the refresh
    let harness = Harness::new();
    let (store, _clock) = harness.store_at(Millis(1000)).await;
    linked_pair(&store, "fact").await;
    let server = harness.server(store);
    let job = harness.job(&server, honest());

    // Act
    let outcome = job.tick().await;

    // Assert
    let store = server.take_store().await;
    assert_eq!(outcome, Some(RunOutcome::Committed));
    assert!(
        !store.refresh_communities().await.unwrap(),
        "the run must have already refreshed; a second call finds nothing to do"
    );
}

#[tokio::test]
async fn the_refresh_runs_after_the_sweep_not_before_through_a_consolidation_run() {
    // Arrange: a refresh before the sweep would fingerprint an edge the sweep
    // is about to delete, and leave work behind
    let harness = Harness::new();
    let (store, clock) = harness.store_at(Millis(10 * DAY)).await;
    linked_pair(&store, "episode").await;
    keep_one_fact(&store).await;
    clock.set(Millis(100 * DAY));
    let server = harness.server(store);
    let job = harness.job(&server, honest());

    // Act
    let outcome = job.tick().await;

    // Assert
    let store = server.take_store().await;
    assert_eq!(outcome, Some(RunOutcome::Committed));
    assert!(
        !store.refresh_communities().await.unwrap(),
        "a refresh that ran before the sweep would leave more work behind"
    );
}

#[tokio::test]
async fn refresh_clusters_reports_no_work_on_an_idle_store_through_a_consolidation_run() {
    // Arrange
    let harness = Harness::new();
    let (store, _clock) = harness.store_at(Millis(1000)).await;
    linked_pair(&store, "fact").await;
    let server = harness.server(store);
    let job = harness.job(&server, honest());
    {
        let store = server.store().await.unwrap();
        assert!(refresh_clusters(&store).await, "first call always has work");
        store
            .insert(NewNode::now("fact", "c", "a fact the run must refresh for"))
            .await
            .unwrap();
    }

    // Act
    let outcome = job.tick().await;
    let did_work = refresh_clusters(&server.store().await.unwrap()).await;

    // Assert
    assert_eq!(outcome, Some(RunOutcome::Committed));
    assert!(!did_work, "the run left the store with nothing to refresh");
}

/// Counts the embeds page builds make and blocks each until released.
struct GatedEmbedder {
    release: Arc<tokio::sync::Notify>,
    in_flight: AtomicUsize,
    peak: AtomicUsize,
}

#[async_trait]
impl Embedder for GatedEmbedder {
    fn dims(&self) -> usize {
        DIMS
    }
    async fn embed(
        &self,
        _text: &str,
        _kind: liam_model::TextKind,
    ) -> liam_model::Result<Vec<f32>> {
        let now = self.in_flight.fetch_add(1, Ordering::SeqCst) + 1;
        self.peak.fetch_max(now, Ordering::SeqCst);
        self.release.notified().await;
        self.in_flight.fetch_sub(1, Ordering::SeqCst);
        Ok(vec![1.0; DIMS])
    }
}

/// Inserts `name` with one mention that has no vector, so a page build for it
/// makes one embed call, for the mention.
async fn entity_with_a_mention(store: &DefaultGraph, name: &str) {
    let entity = store.insert(NewNode::entity("person", name)).await.unwrap();
    let fact = store
        .insert(NewNode::now("fact", "fact", format!("{name} likes tea")))
        .await
        .unwrap();
    store
        .relate(&entity, &fact, liam_store::relation::MENTIONS)
        .await
        .unwrap();
}

/// Polls until `condition` holds, long enough for the run's file work.
async fn until(mut condition: impl FnMut() -> bool) {
    for _ in 0..WAIT_POLLS {
        if condition() {
            return;
        }
        tokio::time::sleep(POLL).await;
    }
    panic!("the condition never held");
}

#[tokio::test]
async fn page_builds_run_one_at_a_time_through_a_consolidation_run() {
    // Arrange: two stale entities, a cap covering both, and a gated embedder
    let mut harness = Harness::new();
    harness.config.gc.max_resynth_per_tick = 2;
    let (store, _clock) = harness.store_at(Millis(1000)).await;
    entity_with_a_mention(&store, "Gated One").await;
    entity_with_a_mention(&store, "Gated Two").await;
    let release = Arc::new(tokio::sync::Notify::new());
    let embedder = Arc::new(GatedEmbedder {
        release: release.clone(),
        in_flight: AtomicUsize::new(0),
        peak: AtomicUsize::new(0),
    });
    let server = harness.server_embedding(store, embedder.clone());
    let job = Arc::new(harness.job(&server, honest()));

    // Act: spawned, since the gated embedder blocks until released
    let running = tokio::spawn({
        let job = job.clone();
        async move { job.tick().await }
    });
    until(|| embedder.in_flight.load(Ordering::SeqCst) == 1).await;
    release.notify_one();
    until(|| embedder.in_flight.load(Ordering::SeqCst) == 1).await;
    release.notify_one();
    let outcome = running.await.unwrap();

    // Assert
    assert_eq!(outcome, Some(RunOutcome::Committed));
    assert_eq!(embedder.peak.load(Ordering::SeqCst), 1);
}

#[tokio::test]
async fn the_first_run_after_start_builds_the_stale_pages_like_any_other() {
    // Arrange: a server with a stale entity
    let harness = Harness::new();
    let (store, _clock) = harness.store_at(Millis(1000)).await;
    entity_with_a_mention(&store, "Kim").await;
    let server = harness.server(store);
    let job = harness.job(&server, honest());

    // Act
    let run_now = job.start(true).await.unwrap();
    job.tick().await;

    // Assert: the page was written, so the entity is no longer stale
    let store = server.take_store().await;
    assert!(run_now);
    let stale = store.stale_entities(10, Millis::now()).await.unwrap();
    assert!(stale.is_empty(), "{stale:?}");
}

#[tokio::test]
async fn a_start_with_nothing_to_do_runs_nothing() {
    // Arrange
    let harness = Harness::new();
    let (store, _clock) = harness.store_at(Millis(1000)).await;
    let server = harness.server(store);
    let job = harness.job(&server, honest());

    // Act
    let run_now = job.start(false).await.unwrap();

    // Assert
    assert!(!run_now);
}

#[tokio::test]
async fn a_crashed_run_waiting_to_resume_asks_for_a_run_at_start() {
    // Arrange: nothing asks for a run on start, but a crashed run is waiting
    let harness = Harness::new();
    let (store, _clock) = harness.store_at(Millis(1000)).await;
    let server = harness.server(store);
    let job = harness.job(&server, honest());
    interrupted_manifest(&harness, &[]);

    // Act
    let run_now = job.start(false).await.unwrap();

    // Assert
    assert!(run_now);
}

#[tokio::test]
async fn a_rolled_back_run_undoes_its_sweep_and_the_server_keeps_serving() {
    // Arrange: an old episode the run's sweep would remove, and probes that
    // fail the run after the sweep
    let harness = Harness::new();
    let (store, clock) = harness.store_at(Millis(10 * DAY)).await;
    let old = NewNode::now("episode", "old", "kept by the rollback");
    let old = store.insert(old).await.unwrap();
    store
        .insert(NewNode::now("fact", "f", "a live fact"))
        .await
        .unwrap();
    clock.set(Millis(100 * DAY));
    let server = harness.server(store);
    let job = harness.job(&server, regresses());

    // Act
    let outcome = job.tick().await;

    // Assert
    assert_eq!(outcome, Some(RunOutcome::RolledBack));
    let store = server
        .store()
        .await
        .expect("the slot holds the reopened store");
    let restored = store.get(&old, Millis::now()).await.unwrap();
    assert!(restored.is_some(), "the sweep was cancelled with the run");
}

#[tokio::test]
async fn a_committed_run_keeps_its_sweep() {
    // Arrange
    let harness = Harness::new();
    let (store, clock) = harness.store_at(Millis(10 * DAY)).await;
    let old = NewNode::now("episode", "old", "past retention");
    let old = store.insert(old).await.unwrap();
    clock.set(Millis(100 * DAY));
    store
        .insert(NewNode::now("fact", "f", "a live fact"))
        .await
        .unwrap();
    let server = harness.server(store);
    let job = harness.job(&server, honest());

    // Act
    let outcome = job.tick().await;

    // Assert
    assert_eq!(outcome, Some(RunOutcome::Committed));
    let store = server.store().await.unwrap();
    assert!(store.get(&old, Millis::now()).await.unwrap().is_none());
}

fn interrupted_manifest(harness: &Harness, steps: &[&str]) {
    let mut manifest = RunManifest::new(
        "01HZZZZZZZZZZZZZZZZZZZZZZZ".to_owned(),
        7,
        identity(&harness.config).embedder,
        Millis(1),
    );
    manifest.save(&harness.manifest_path()).unwrap();
    for step in steps {
        manifest
            .mark_step_complete(step, &harness.manifest_path())
            .unwrap();
    }
}

/// Scores the baseline honestly, then fails the run and makes the log refuse
/// writes, so the rollback's marker cannot be appended.
struct FailsThenBreaksTheLog {
    log_refuses: Arc<AtomicBool>,
    calls: AtomicUsize,
}

#[async_trait]
impl ProbeRunner for FailsThenBreaksTheLog {
    async fn run(&self, store: &DefaultGraph, probes: &[Probe]) -> Result<ProbeReport, ProbeError> {
        let mut report = run_probes(store, probes).await?;
        if self.calls.fetch_add(1, Ordering::SeqCst) > 0 {
            report.scores.values_mut().for_each(|s| s.recall = 0.0);
            self.log_refuses.store(true, Ordering::SeqCst);
        }
        Ok(report)
    }
}

#[tokio::test]
async fn startup_finishes_a_rollback_a_real_crash_left_pending() {
    // Arrange: a run decides to roll back, commits to it, then cannot append
    // its marker, as a crash at that point would leave it
    let dir = tempfile::tempdir().unwrap();
    let log_dir = log_dir_in(dir.path());
    let edges_before_the_run;
    {
        let (writer, refuses) = ToggledWriter::open(&log_dir, false);
        let reader = Arc::new(liam_log::reader::SequentialScanReader::local(&log_dir).unwrap());
        let harness = Harness::over(dir.path(), log_over(writer, reader, None));
        let (store, _clock) = harness.store_at(Millis(1000)).await;
        linked_pair(&store, "fact").await;
        edges_before_the_run = store.edge_fingerprint().await.unwrap().edge_count;
        let server = harness.server(store);
        let probes = Arc::new(FailsThenBreaksTheLog {
            log_refuses: refuses,
            calls: AtomicUsize::new(0),
        });
        let job = harness.job(&server, probes);

        let outcome = job.tick().await;

        assert_eq!(outcome, None, "the run died before a verdict");
        let left = RunManifest::load(&harness.manifest_path())
            .unwrap()
            .unwrap();
        assert!(left.completed_steps.iter().any(|s| s == ROLLBACK_PENDING));
        assert!(left.outcome.is_none());
        let linked = server.store().await.unwrap();
        assert!(
            linked.edge_fingerprint().await.unwrap().edge_count > edges_before_the_run,
            "the run's merge is still in the store"
        );
    }
    let restarted = Harness::over(dir.path(), standalone_log(&log_dir));
    let store = open_database(&restarted.config, &database_in(dir.path()))
        .await
        .unwrap();
    let store = open_store_on_log(
        store,
        &database_in(dir.path()),
        &log_dir,
        restarted.log.clone(),
        Some(embedder()),
    )
    .await
    .unwrap();
    let server = restarted.server(store);
    let job = restarted.job(&server, honest());

    // Act
    let run_now = job.start(false).await.unwrap();

    // Assert
    assert!(!run_now, "nothing is left to resume");
    let ended = RunManifest::load(&restarted.manifest_path())
        .unwrap()
        .unwrap();
    assert_eq!(ended.outcome, Some(RunOutcome::RolledBack));
    let store = server.store().await.unwrap();
    assert_eq!(
        store.edge_fingerprint().await.unwrap().edge_count,
        edges_before_the_run,
        "the run's merge was rolled back"
    );
}

#[tokio::test]
async fn startup_leaves_a_forward_run_for_the_first_tick_to_resume() {
    // Arrange
    let harness = Harness::new();
    let (store, _clock) = harness.store_at(Millis(1000)).await;
    store
        .insert(NewNode::now("fact", "f", "a live fact"))
        .await
        .unwrap();
    let server = harness.server(store);
    let job = harness.job(&server, honest());
    interrupted_manifest(&harness, &[]);

    // Act
    let resumed = job.start(false).await.unwrap();
    let outcome = job.tick().await;

    // Assert
    assert!(resumed, "the forward run was not touched at startup");
    assert_eq!(outcome, Some(RunOutcome::Committed));
}

#[tokio::test]
async fn a_tick_after_the_daemon_began_stopping_runs_nothing() {
    // Arrange
    let harness = Harness::new();
    let (store, _clock) = harness.store_at(Millis(1000)).await;
    let server = harness.server(store);
    let job = harness.job(&server, honest());
    job.stopping().cancel();

    // Act
    let outcome = job.tick().await;

    // Assert
    assert_eq!(outcome, None);
    assert!(!harness.manifest_path().exists(), "no run was started");
}

/// Two old episodes linked by an edge, with the clock moved past retention.
async fn swept_pair(harness: &Harness) -> (MemoryServer, ConsolidationJob) {
    let (store, clock) = harness.store_at(Millis(10 * DAY)).await;
    linked_pair(&store, "episode").await;
    keep_one_fact(&store).await;
    clock.set(Millis(100 * DAY));
    let server = harness.server(store);
    let job = harness.job(&server, honest());
    (server, job)
}

#[tokio::test]
async fn a_run_sweeps_a_node_that_still_has_an_edge_pointing_at_it() {
    // Arrange: libSQL enforces foreign keys, so a sweep must remove the edge first
    let harness = Harness::new();
    let (server, job) = swept_pair(&harness).await;

    // Act
    let outcome = job.tick().await;

    // Assert
    let store = server.take_store().await;
    assert_eq!(outcome, Some(RunOutcome::Committed));
    assert_eq!(store.edge_fingerprint().await.unwrap().edge_count, 0);
    let live = store.changes_since(liam_store::BEGINNING).await.unwrap();
    assert_eq!(
        live.iter().filter(|change| !change.closed).count(),
        1,
        "only the kept fact is left"
    );
}

#[tokio::test]
async fn a_run_sweeps_a_node_that_still_has_a_community_assignment() {
    // Arrange
    let harness = Harness::new();
    let (server, job) = swept_pair(&harness).await;
    {
        let store = server.store().await.unwrap();
        store.recompute_communities().await.unwrap();
        assert!(
            !store.communities().await.unwrap().is_empty(),
            "assignment seeded"
        );
    }

    // Act
    let outcome = job.tick().await;

    // Assert
    let store = server.take_store().await;
    assert_eq!(outcome, Some(RunOutcome::Committed));
    assert!(store.communities().await.unwrap().is_empty());
}

#[tokio::test]
async fn the_fingerprint_falls_when_a_run_sweeps_an_edge() {
    // Arrange
    let harness = Harness::new();
    let (server, job) = swept_pair(&harness).await;
    let before = server
        .store()
        .await
        .unwrap()
        .edge_fingerprint()
        .await
        .unwrap();
    assert_eq!(before.edge_count, 1);

    // Act
    let outcome = job.tick().await;

    // Assert
    let store = server.take_store().await;
    assert_eq!(outcome, Some(RunOutcome::Committed));
    let after = store.edge_fingerprint().await.unwrap();
    assert_eq!(after.edge_count, 0, "a swept edge must lower the count");
    assert_ne!(before, after, "the fingerprint must notice a deletion");
}

/// A reopener that cannot open the database, as after a lost file.
struct BrokenReopener;

#[async_trait]
impl StoreReopener for BrokenReopener {
    async fn reopen(&self) -> anyhow::Result<DefaultGraph> {
        anyhow::bail!("injected reopen failure")
    }
}

#[tokio::test]
async fn a_rollback_that_cannot_reopen_the_store_stops_the_daemon_with_a_failure() {
    // Arrange
    let harness = Harness::new();
    let (store, _clock) = harness.store_at(Millis(1000)).await;
    store
        .insert(NewNode::now("fact", "f", "a live fact"))
        .await
        .unwrap();
    let server = harness.server(store);
    let job = harness.job_reopening(&server, regresses(), Some(Arc::new(BrokenReopener)));

    // Act
    let outcome = job.tick().await;

    // Assert
    assert_eq!(outcome, None);
    assert!(server.store().await.is_err(), "the slot is empty");
    assert!(
        harness.shutdown.token().is_cancelled(),
        "the supervisor must start the daemon again"
    );
    assert!(harness.shutdown.failure().is_some());
}

#[tokio::test]
async fn a_run_that_fails_with_the_store_in_place_does_not_stop_the_daemon() {
    // Arrange: a failure that leaves the slot full, here a refused new run
    let harness = Harness::new();
    let (store, _clock) = harness.store_at(Millis(1000)).await;
    let server = harness.server(store);
    let job = harness.job(&server, honest());
    restore_failed_manifest(&harness);

    // Act
    let outcome = job.tick().await;

    // Assert
    assert_eq!(outcome, None);
    assert!(!harness.shutdown.token().is_cancelled());
}

fn restore_failed_manifest(harness: &Harness) -> RunManifest {
    let mut manifest = RunManifest::new(
        "01HZZZZZZZZZZZZZZZZZZZZZZZ".to_owned(),
        7,
        identity(&harness.config).embedder,
        Millis(1),
    );
    manifest.outcome = Some(RunOutcome::RestoreFailed);
    manifest.save(&harness.manifest_path()).unwrap();
    manifest
}

#[tokio::test]
async fn a_new_run_is_refused_while_the_last_one_ended_restore_failed_and_its_snapshot_stays() {
    // Arrange
    let harness = Harness::new();
    let (store, _clock) = harness.store_at(Millis(1000)).await;
    let server = harness.server(store);
    let job = harness.job(&server, honest());
    let failed = restore_failed_manifest(&harness);
    let kept = harness
        .config
        .consolidation
        .snapshot_dir
        .clone()
        .map(PathBuf::from)
        .unwrap_or_else(|| liam_daemon_snapshot_dir(&harness))
        .join(&failed.run_id);
    std::fs::create_dir_all(&kept).unwrap();
    std::fs::write(kept.join("snapshot.db"), b"kept for inspection").unwrap();

    // Act
    let refused = job.consolidator.consolidate(&job.store).await.unwrap_err();
    let outcome = job.tick().await;

    // Assert
    let message = format!("{refused:#}");
    assert!(message.contains("failed restore"), "{message}");
    assert!(message.contains("manual inspection"), "{message}");
    assert_eq!(outcome, None);
    assert!(kept.join("snapshot.db").exists(), "the snapshot is kept");
    let after = RunManifest::load(&harness.manifest_path())
        .unwrap()
        .unwrap();
    assert_eq!(after, failed, "no new run replaced the record");
}

fn liam_daemon_snapshot_dir(harness: &Harness) -> PathBuf {
    liam_daemon::models::resolve_snapshot_dir(&harness.config, &database_in(&harness.root)).unwrap()
}

#[tokio::test]
async fn the_maintenance_step_reports_a_stopping_daemon_so_it_is_not_recorded_done() {
    // Arrange
    let harness = Harness::new();
    let (store, _clock) = harness.store_at(Millis(1000)).await;
    let server = harness.server(store);
    let maintenance = DaemonMaintenance {
        deps: server.tick_deps(),
        policy: harness.config.gc_policy(),
        resynthesis: Resynthesis::from_config(&harness.config),
    };
    harness.shutdown.token().cancel();

    // Act
    let result = maintenance
        .run(&server.store().await.unwrap(), "consolidation:test")
        .await;

    // Assert
    let error = result.unwrap_err();
    assert!(error.to_string().contains("stopping"), "{error}");
}

#[tokio::test]
async fn the_maintenance_step_is_done_when_the_daemon_keeps_running() {
    let harness = Harness::new();
    let (store, _clock) = harness.store_at(Millis(1000)).await;
    let server = harness.server(store);
    let maintenance = DaemonMaintenance {
        deps: server.tick_deps(),
        policy: harness.config.gc_policy(),
        resynthesis: Resynthesis::from_config(&harness.config),
    };

    let result = maintenance
        .run(&server.store().await.unwrap(), "consolidation:test")
        .await;

    assert!(result.is_ok());
}

mod extraction;
mod hook_setup;
mod summary;
mod tiering;

const ADMIN: &str = "ops";

/// A server the admin may call `consolidate` on, over a store with one live fact.
async fn admin_server(harness: &Harness) -> (MemoryServer, Arc<ConsolidationJob>) {
    let (store, _clock) = harness.store_at(Millis(100 * DAY)).await;
    keep_one_fact(&store).await;
    let server = harness.server(store);
    let job = Arc::new(harness.job(&server, honest()));
    let admin = server
        .with_admin(crate::config::AdminConfig {
            producers: vec![ADMIN.to_owned()],
        })
        .with_consolidator(Arc::clone(&job));
    admin.set_producer(ADMIN);
    (admin, job)
}

#[tokio::test]
async fn the_consolidate_tool_runs_one_run_and_reports_how_it_ended() {
    // Arrange
    let harness = Harness::new();
    let (admin, _job) = admin_server(&harness).await;

    // Act
    let report = admin.consolidate().await;

    // Assert
    assert!(report.contains("committed"), "{report}");
    assert!(report.contains("steps completed"), "{report}");
}

#[tokio::test]
async fn the_consolidate_tool_sets_is_error_only_when_the_call_fails() {
    // Arrange
    let harness = Harness::new();
    let (admin, job) = admin_server(&harness).await;

    // Act
    let succeeded = admin.consolidate_tool().await;
    let running = job.running.try_lock().expect("the lock is free");
    let failed = admin.consolidate_tool().await;
    drop(running);

    // Assert
    assert_eq!(succeeded.is_error, Some(false));
    assert_eq!(failed.is_error, Some(true));
}

#[tokio::test]
async fn a_second_consolidate_while_a_run_holds_the_lock_is_busy_and_leaves_the_lock_alone() {
    // Arrange
    let harness = Harness::new();
    let (admin, job) = admin_server(&harness).await;
    let running = job.running.try_lock().expect("the lock is free");

    // Act
    let refused = admin.consolidate().await;
    let tick = job.tick().await;
    let run_started = harness.manifest_path().exists();
    drop(running);
    let after = admin.consolidate().await;

    // Assert
    assert!(refused.contains("already in progress"), "{refused}");
    assert_eq!(tick, None, "a scheduled tick yields to the run in progress");
    assert!(!run_started, "neither call started a run");
    assert!(
        after.contains("committed"),
        "the lock was still usable: {after}"
    );
}

/// Row content that must never appear in an archived file.
const SEALED_SECRET: &str = "sealed-secret-content";
const ARCHIVE_NOW: i64 = 100 * DAY;
/// Digits in the file name of a log segment.
const SEQUENCE_DIGITS: usize = 20;

/// The Parquet file of the first segment, whatever the directory.
fn first_parquet(dir: &Path) -> PathBuf {
    let stem = format!("{:0width$}", 0, width = SEQUENCE_DIGITS);
    dir.join(format!("{stem}.parquet"))
}

/// Three events ingested 50 days before `ARCHIVE_NOW`, one to a segment, with the
/// two closed segments compacted to Parquet.
async fn old_partitions(log_dir: &Path) {
    use liam_log::compactor::Compactor;
    use liam_log::event::{
        LogEvent, LogPayload, TombstoneTable, TombstoneTarget, CURRENT_SCHEMA_VERSION,
    };
    use liam_log::wal::{WalConfig, WalWriter};
    use liam_log::LogWriter;

    let mut writer = WalWriter::open_with_system_clock(
        log_dir,
        WalConfig {
            segment_max_bytes: 1,
            rotate_interval_secs: u64::MAX,
        },
    )
    .unwrap();
    for index in 0..3 {
        let event = LogEvent {
            event_id: format!("event-{index}"),
            content_hash: [index; 32],
            source: "test".into(),
            trust_score: 1.0,
            observed_at: 0,
            ingested_at: ARCHIVE_NOW - 50 * DAY,
            encryption_key_id: None,
            schema_version: CURRENT_SCHEMA_VERSION,
            payload: LogPayload::Tombstone(vec![TombstoneTarget {
                table: TombstoneTable::Nodes,
                id: format!("node-{index}"),
            }]),
        };
        writer.append(&event).unwrap();
    }
    drop(writer);
    let compactor = Compactor::local(log_dir).unwrap();
    let mut wals: Vec<_> = std::fs::read_dir(log_dir)
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .filter(|path| path.extension().is_some_and(|ext| ext == "wal"))
        .collect();
    wals.sort();
    // The last segment is the open one.
    wals.pop();
    for wal in wals {
        compactor.compact_segment(&wal).await.unwrap();
    }
}

/// A job whose log is `log_dir` and whose config archives to `archive`, when
/// given, else to the default directory.
fn archiving_job(
    harness: &Harness,
    server: &MemoryServer,
    log_dir: &Path,
    archive: Option<&Path>,
) -> ConsolidationJob {
    let mut config = harness.config.clone();
    config.archive.after_days = 30;
    if let Some(dir) = archive {
        config.archive.dir = dir.to_str().unwrap().to_owned();
    }
    ConsolidationJob::with_parts(
        JobSetup {
            keys: None,
            config: &config,
            database_path: &database_in(&harness.root),
            log_dir,
            log: harness.log.clone(),
            embedder: embedder(),
            store: server.shared_store(),
            tick: server.tick_deps(),
            shutdown: &harness.shutdown,
            metrics: None,
            relief: Arc::new(NoRelief),
        },
        honest(),
        None,
        ConsolidationHookSet::default(),
    )
    .unwrap()
}

async fn archiving_fixture() -> (
    Harness,
    MemoryServer,
    tempfile::TempDir,
    tempfile::TempDir,
    ConsolidationJob,
) {
    let harness = Harness::new();
    let (store, _clock) = harness.store_at(Millis(DAY)).await;
    let server = harness.server(store);
    let log = tempfile::tempdir().unwrap();
    let archive = tempfile::tempdir().unwrap();
    old_partitions(log.path()).await;
    let job = archiving_job(&harness, &server, log.path(), Some(archive.path()));
    (harness, server, log, archive, job)
}

#[tokio::test]
async fn a_default_config_archives_closed_partitions_to_a_directory_it_creates() {
    // Arrange
    let harness = Harness::new();
    let (store, _clock) = harness.store_at(Millis(DAY)).await;
    let server = harness.server(store);
    let log = tempfile::tempdir().unwrap();
    old_partitions(log.path()).await;
    let job = archiving_job(&harness, &server, log.path(), None);
    let default_dir = harness.root.join(Config::default().archive.dir);
    assert!(!default_dir.exists());

    // Act
    let report = job.archive_at(ARCHIVE_NOW).await.expect("archive");

    // Assert
    assert_eq!(report.archived, vec![0, 1, 2]);
    assert!(first_parquet(&default_dir).exists());
    assert!(!first_parquet(log.path()).exists());
}

#[tokio::test]
async fn the_archive_moves_old_closed_partitions_when_it_is_on() {
    // Arrange
    let (_harness, _server, log, archive, job) = archiving_fixture().await;

    // Act
    let report = job.archive_at(ARCHIVE_NOW).await.expect("archive");

    // Assert
    assert_eq!(report.archived, vec![0, 1, 2]);
    assert!(first_parquet(archive.path()).exists());
    assert!(!first_parquet(log.path()).exists());
}

#[tokio::test]
async fn an_archive_directory_that_cannot_be_created_fails_the_run_and_moves_nothing() {
    // Arrange
    let (harness, server, log, archive, _job) = archiving_fixture().await;
    let blocked = archive.path().join("a-file");
    std::fs::write(&blocked, b"x").unwrap();
    let gone = blocked.join("under");
    let job = archiving_job(&harness, &server, log.path(), Some(&gone));

    // Act
    let result = job.archive_at(ARCHIVE_NOW).await;

    // Assert
    let Err(RunNowError::Failed(error)) = result else {
        panic!("{result:?}");
    };
    assert!(
        format!("{error:#}").contains("archive io failed"),
        "{error:#}"
    );
    assert!(first_parquet(log.path()).exists());
}

#[tokio::test]
async fn an_archive_run_finds_the_lock_held_by_a_consolidation_and_is_busy() {
    // Arrange
    let (_harness, _server, _log, _archive, job) = archiving_fixture().await;
    let running = job.running.try_lock().expect("the lock is free");

    // Act
    let result = job.archive_now().await;
    drop(running);

    // Assert
    assert!(matches!(result, Err(RunNowError::Busy)), "{result:?}");
}

/// Stops an archive run at its first step until the test lets it go.
struct Gate {
    first: std::sync::atomic::AtomicBool,
    reached: std::sync::mpsc::Sender<()>,
    go: std::sync::Mutex<std::sync::mpsc::Receiver<()>>,
}

impl liam_log::archive::ArchiveFault for Gate {
    fn reached(
        &self,
        _step: liam_log::archive::ArchiveStep,
        _sequence: u64,
    ) -> std::io::Result<()> {
        if self.first.swap(false, Ordering::SeqCst) {
            let _ = self.reached.send(());
            let _ = self.go.lock().unwrap().recv();
        }
        Ok(())
    }
}

#[tokio::test]
async fn consolidate_is_busy_while_an_archive_run_is_in_progress() {
    // Arrange
    let (harness, server, log, archive, _job) = archiving_fixture().await;
    let (reached_tx, reached) = std::sync::mpsc::channel();
    let (go_tx, go) = std::sync::mpsc::channel();
    let mut job = archiving_job(&harness, &server, log.path(), Some(archive.path()));
    job.archive.fault = Arc::new(Gate {
        first: AtomicBool::new(true),
        reached: reached_tx,
        go: std::sync::Mutex::new(go),
    });
    let job = Arc::new(job);
    let admin = server
        .with_admin(crate::config::AdminConfig {
            producers: vec![ADMIN.to_owned()],
        })
        .with_consolidator(Arc::clone(&job));
    admin.set_producer(ADMIN);
    let archiving = tokio::spawn({
        let job = Arc::clone(&job);
        async move { job.archive_at_locked(ARCHIVE_NOW).await }
    });
    tokio::task::spawn_blocking(move || reached.recv().unwrap())
        .await
        .unwrap();

    // Act
    let refused = admin.consolidate().await;
    go_tx.send(()).unwrap();
    let archived = archiving.await.unwrap();

    // Assert
    assert!(refused.contains("already in progress"), "{refused}");
    assert!(archived.is_ok(), "{archived:?}");
}

#[test]
fn an_archive_run_takes_a_relative_dir_from_the_database_directory() {
    // Arrange
    let mut config = Config::default();
    config.archive.dir = "archive".to_owned();
    let database = Path::new("/data/liam.db");
    let log_dir = Path::new("/data/liam.log");

    // Act
    let run = ArchiveRun::from_config(&config, database, log_dir);

    // Assert
    assert_eq!(run.dir, PathBuf::from("/data/archive"));
}

#[tokio::test]
async fn an_archived_partition_of_a_sealed_log_stays_sealed_and_reads_back_open() {
    use futures_util::StreamExt;
    use liam_log::compactor::Compactor;
    use liam_log::envelope::{KeyHints, OpeningReader, Sealer};
    use liam_log::event::{LogEvent, LogPayload, NodeRow, CURRENT_SCHEMA_VERSION};
    use liam_log::reader::{LogReader, SequentialScanReader};
    use liam_log::wal::{WalConfig, WalWriter};
    use liam_log::LogWriter;

    // Arrange: three sealed events, one to a segment, the closed ones compacted
    let harness = Harness::new();
    let (store, _clock) = harness.store_at(Millis(DAY)).await;
    let server = harness.server(store);
    let log = tempfile::tempdir().unwrap();
    let archive = tempfile::tempdir().unwrap();
    let encryption = liam_daemon::config::EncryptionConfig {
        master_key: Some(liam_daemon::config::MasterKeySource::File),
        key_file: Some(log.path().join("master.key").to_str().unwrap().to_owned()),
    };
    let registry = liam_daemon::event_log::open_key_registry(log.path(), &encryption)
        .unwrap()
        .unwrap();
    let sealer = Sealer::new(Arc::clone(&registry));
    let mut writer = WalWriter::open_with_system_clock(
        log.path(),
        WalConfig {
            segment_max_bytes: 1,
            rotate_interval_secs: u64::MAX,
        },
    )
    .unwrap();
    for index in 0..3 {
        let plain = LogEvent {
            event_id: format!("event-{index}"),
            content_hash: [index; 32],
            source: "test".into(),
            trust_score: 1.0,
            observed_at: 0,
            ingested_at: ARCHIVE_NOW - 50 * DAY,
            encryption_key_id: None,
            schema_version: CURRENT_SCHEMA_VERSION,
            payload: LogPayload::NodeWrite(NodeRow {
                id: format!("node-{index}"),
                kind: "fact".into(),
                label: "label".into(),
                content: format!("{SEALED_SECRET}-{index}"),
                producer: "p".into(),
                attributes: "{}".into(),
                scope: None,
                subject: Some("alice".into()),
                confidence: 1.0,
                valid_from: 1,
                valid_from_supplied: true,
                valid_until: 2,
                tx_from: 1,
                tx_to: 2,
                derivation: None,
                basis: Vec::new(),
            }),
        };
        writer
            .append(&sealer.seal(&plain, &KeyHints::default()).unwrap())
            .unwrap();
    }
    drop(writer);
    let mut wals: Vec<_> = std::fs::read_dir(log.path())
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .filter(|path| path.extension().is_some_and(|ext| ext == "wal"))
        .collect();
    wals.sort();
    wals.pop();
    let compactor = Compactor::local(log.path()).unwrap();
    for wal in wals {
        compactor.compact_segment(&wal).await.unwrap();
    }
    let job = archiving_job(&harness, &server, log.path(), Some(archive.path()));

    // Act
    let report = job.archive_at(ARCHIVE_NOW).await.expect("archive");

    // Assert
    assert_eq!(report.archived, vec![0, 1, 2]);
    let archived_bytes = std::fs::read(first_parquet(archive.path())).unwrap();
    assert!(!String::from_utf8_lossy(&archived_bytes).contains(SEALED_SECRET));
    let reader = OpeningReader::new(SequentialScanReader::local(log.path()).unwrap(), registry);
    let records: Vec<_> = reader.scan(None).collect().await;
    let contents: Vec<String> = records
        .into_iter()
        .map(|record| match record.unwrap().event.payload {
            LogPayload::NodeWrite(row) => row.content,
            other => panic!("{other:?}"),
        })
        .collect();
    assert_eq!(
        contents,
        (0..3)
            .map(|i| format!("{SEALED_SECRET}-{i}"))
            .collect::<Vec<_>>()
    );
}
