// SPDX-License-Identifier: Apache-2.0
//! The daemon's side of the consolidation job: the maintenance steps it runs
//! inside a snapshot, the reopen after a rollback, and the scheduled tick.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use async_trait::async_trait;
use liam_daemon::config::{Config, EmbedderConfig, EmbedderProfile};
use liam_daemon::consolidation::hooks::{
    ConsolidationHookSet, ExtractionHook, SummaryHook, TierHook,
};
use liam_daemon::consolidation::manifest::{RunManifest, RunOutcome};
use liam_daemon::consolidation::probes::{Probe, ProbeError, ProbeReport};
use liam_daemon::consolidation::run::{
    Consolidator, Maintenance, Parts, ProbeRunner, StoreProbes, StoreReopener,
};
use liam_daemon::consolidation::settings::{identity, run_settings};
use liam_daemon::consolidation::shared_store::SharedStore;
use liam_daemon::memory_relief::{release_off_thread, FreedMemory};
use liam_daemon::models::{store_embedder, StoreEmbedder};
use liam_daemon::store_open::LogReopener;
use liam_log::archive::{
    archive_partitions, ArchiveError, ArchiveFault, ArchivePolicy, ArchiveReport, NoFault,
};
use liam_model::Embedder;
use liam_store::{Clock, DefaultGraph, RetentionPolicy, SharedLog, SystemClock};
use tokio::sync::Semaphore;
use tokio_util::sync::CancellationToken;

use liam_log::crypto::KeyRegistry;

use crate::extraction::setup::{self as extraction_setup, DaemonFiles};
use crate::maintenance::steps::{maintenance_steps, Resynthesis, TickDeps};
use crate::metrics::recorder::Metrics;
use crate::metrics::sources::RunSources;
use crate::shutdown::Shutdown;
use crate::summary::hooks::SummaryHooks;
use crate::summary::tree::SummaryBasis;
use crate::system_ram::SystemRam;
use crate::tiering::hooks::TierHooks;

/// Runs the tick's steps over the store the run guards, stamping every log
/// write with the run's source so a rollback cancels them.
struct DaemonMaintenance {
    deps: TickDeps,
    policy: RetentionPolicy,
    resynthesis: Resynthesis,
}

#[async_trait]
impl Maintenance for DaemonMaintenance {
    async fn run(&self, store: &DefaultGraph, source: &str) -> anyhow::Result<()> {
        let finished = maintenance_steps(
            &self.deps,
            store,
            &self.policy,
            Some(self.resynthesis),
            Some(source),
        )
        .await;
        // A step cut short must not be recorded as done: the run resumes at it.
        anyhow::ensure!(
            finished,
            "the daemon is stopping, so the maintenance step did not finish"
        );
        Ok(())
    }
}

/// What the daemon needs to run the job: where the database and its log are,
/// and the embedder both use.
pub struct JobSetup<'a> {
    pub config: &'a Config,
    pub database_path: &'a Path,
    pub log_dir: &'a Path,
    pub log: SharedLog,
    /// The key registry of a sealed log, so the extraction pass reads it open.
    pub keys: Option<Arc<KeyRegistry>>,
    pub embedder: Arc<dyn Embedder>,
    /// The store slot the run guards and measures.
    pub store: Arc<SharedStore>,
    /// What the tick's steps need besides the store.
    pub tick: TickDeps,
    pub shutdown: &'a Shutdown,
    /// Where the run reports its measurements, when metrics are on.
    pub metrics: Option<Arc<Metrics>>,
    /// Hands memory a run freed back to the system once the run ends.
    pub relief: Arc<dyn FreedMemory>,
}

/// Model calls the hooks may have in flight at once.
const MODEL_CALL_PERMITS: usize = 1;

/// The hook parts a run calls: extraction, summaries and tiering, each when the config
/// turns it on.
fn hooks_for(setup: &JobSetup<'_>) -> anyhow::Result<ConsolidationHookSet> {
    let permits = Arc::new(Semaphore::new(MODEL_CALL_PERMITS));
    Ok(ConsolidationHookSet {
        extraction: extraction_hook(setup)?,
        summary: summary_hook(setup),
        tiering: tiering_hook(setup, &permits),
    })
}

fn tiering_hook(setup: &JobSetup<'_>, permits: &Arc<Semaphore>) -> Option<Arc<dyn TierHook>> {
    let config = &setup.config.tiering;
    config.enabled.then(|| {
        Arc::new(TierHooks {
            config: config.clone(),
            extraction: setup.config.extraction.clone(),
            unknown_producer: setup.config.producers.unknown_id.clone(),
            embedder: setup.embedder.clone(),
            permits: permits.clone(),
            free_ram: Arc::new(SystemRam),
            clock: Arc::new(SystemClock),
            metrics: setup.metrics.clone(),
        }) as Arc<dyn TierHook>
    })
}

fn extraction_hook(setup: &JobSetup<'_>) -> anyhow::Result<Option<Arc<dyn ExtractionHook>>> {
    let config = &setup.config.extraction;
    if !config.enabled {
        return Ok(None);
    }
    let files = DaemonFiles {
        log_dir: setup.log_dir,
        keys: setup.keys.clone(),
    };
    Ok(Some(Arc::new(extraction_setup::build(config, files)?)))
}

/// Summaries compare items by their words where the profile has no model.
fn summary_basis(embedder: &EmbedderConfig) -> SummaryBasis {
    match embedder.resolved_profile() {
        EmbedderProfile::ModelFree => SummaryBasis::Words,
        EmbedderProfile::Hybrid | EmbedderProfile::Adaptive => SummaryBasis::Vectors,
    }
}

fn summary_hook(setup: &JobSetup<'_>) -> Option<Arc<dyn SummaryHook>> {
    let config = &setup.config.summary;
    config.enabled.then(|| {
        Arc::new(SummaryHooks {
            config: config.clone(),
            embedder: Arc::new(StoreEmbedder(setup.embedder.clone())),
            basis: summary_basis(&setup.config.embedder),
        }) as Arc<dyn SummaryHook>
    })
}

/// Why a run asked for by hand did not finish.
#[derive(Debug)]
pub enum RunNowError {
    /// Another consolidation or archive run holds the in-process lock.
    Busy,
    Failed(anyhow::Error),
}

/// Where and how old closed partitions of the log move.
struct ArchiveRun {
    log_dir: PathBuf,
    dir: PathBuf,
    policy: ArchivePolicy,
    fault: Arc<dyn ArchiveFault>,
}

impl ArchiveRun {
    /// A relative `dir` is taken from the database's directory, as the log
    /// directory is.
    fn from_config(config: &Config, database_path: &Path, log_dir: &Path) -> Self {
        let archive = &config.archive;
        let dir = liam_daemon::models::resolve_archive_dir(&archive.dir, database_path);
        Self {
            log_dir: log_dir.to_path_buf(),
            dir,
            policy: ArchivePolicy {
                after_days: archive.after_days,
                zstd_level: archive.zstd_level,
            },
            fault: Arc::new(NoFault),
        }
    }
}

/// The consolidation job as the daemon runs it, on a schedule and at start.
pub struct ConsolidationJob {
    /// Held for the length of a consolidation or archive run, so a scheduled
    /// tick and a run asked for by hand never overlap.
    running: tokio::sync::Mutex<()>,
    archive: ArchiveRun,
    consolidator: Consolidator,
    store: Arc<SharedStore>,
    shutdown: Shutdown,
    metrics: Option<RunMetrics>,
    relief: Arc<dyn FreedMemory>,
}

/// Where a run reports to, and what it reads at its end.
struct RunMetrics {
    metrics: Arc<Metrics>,
    sources: RunSources,
}

/// Scores probes with `inner` and reports each score to the metrics.
struct MeteredProbes {
    inner: Arc<dyn ProbeRunner>,
    metrics: Arc<Metrics>,
}

#[async_trait]
impl ProbeRunner for MeteredProbes {
    async fn run(&self, store: &DefaultGraph, probes: &[Probe]) -> Result<ProbeReport, ProbeError> {
        let report = self.inner.run(store, probes).await?;
        self.metrics.probe_report(&report);
        Ok(report)
    }
}

impl ConsolidationJob {
    /// # Errors
    ///
    /// Fails when the snapshot directory cannot be resolved, or when extraction
    /// is on and its response cache or the event log cannot be opened.
    pub fn new(setup: JobSetup<'_>) -> anyhow::Result<Self> {
        let hooks = hooks_for(&setup)?;
        Self::with_parts(setup, Arc::new(StoreProbes), None, hooks)
    }

    /// The job over the given probe runner, hooks and, when given, reopener,
    /// which tests use to make a run regress or a reopen fail.
    fn with_parts(
        setup: JobSetup<'_>,
        probes: Arc<dyn ProbeRunner>,
        reopener: Option<Arc<dyn StoreReopener>>,
        hooks: ConsolidationHookSet,
    ) -> anyhow::Result<Self> {
        let JobSetup {
            config,
            database_path,
            log_dir,
            log,
            keys: _,
            embedder,
            store,
            tick,
            shutdown,
            metrics,
            relief,
        } = setup;
        let maintenance = DaemonMaintenance {
            deps: tick,
            policy: config.gc_policy(),
            resynthesis: Resynthesis::from_config(config),
        };
        let reopener = reopener.unwrap_or_else(|| {
            Arc::new(LogReopener {
                config: config.clone(),
                database_path: database_path.to_path_buf(),
                log_dir: log_dir.to_path_buf(),
                log,
                embedder: store_embedder(config, embedder.clone()),
            })
        });
        let extraction = hooks.extraction.clone();
        let probes: Arc<dyn ProbeRunner> = match &metrics {
            Some(metrics) => Arc::new(MeteredProbes {
                inner: probes,
                metrics: Arc::clone(metrics),
            }),
            None => probes,
        };
        let archive = ArchiveRun::from_config(config, database_path, log_dir);
        let metrics = metrics.map(|metrics| RunMetrics {
            sources: RunSources::new(
                Arc::clone(&store),
                database_path.to_path_buf(),
                log_dir.to_path_buf(),
                Some(archive.dir.clone()),
                extraction,
                Arc::new(SystemClock),
            ),
            metrics,
        });
        let parts = Parts {
            embedder: Arc::new(StoreEmbedder(embedder.clone())),
            hooks,
            maintenance: Arc::new(maintenance),
            reopener,
            probes,
        };
        let consolidator = Consolidator::new(
            database_path.to_path_buf(),
            run_settings(config, database_path)?,
            identity(config),
            parts,
        );
        Ok(Self {
            running: tokio::sync::Mutex::new(()),
            archive,
            consolidator,
            store,
            shutdown: shutdown.clone(),
            metrics,
            relief,
        })
    }

    pub fn stopping(&self) -> CancellationToken {
        self.shutdown.token()
    }

    /// What the daemon does before it serves: finishes a rollback a crash cut
    /// short, then says whether a run should start now, which it should when
    /// the config asks for one at start or a crashed run is waiting to resume.
    ///
    /// # Errors
    ///
    /// Fails when the rollback cannot be finished, which leaves the manifest as
    /// the next start's resume point.
    pub async fn start(&self, run_on_start: bool) -> anyhow::Result<bool> {
        self.finish_pending_rollback().await?;
        Ok(run_on_start || self.has_unfinished_run())
    }

    async fn finish_pending_rollback(&self) -> anyhow::Result<()> {
        if let Some(run) = self
            .consolidator
            .finish_pending_rollback(&self.store)
            .await?
        {
            report(&run.run_id, run.outcome);
        }
        Ok(())
    }

    /// True when a run is waiting to be resumed, so it should not wait a full
    /// interval for the next tick.
    fn has_unfinished_run(&self) -> bool {
        match self.consolidator.unfinished_run() {
            Ok(run) => run.is_some(),
            Err(error) => {
                tracing::warn!(error = %format!("{error:#}"), "could not read the consolidation manifest");
                false
            }
        }
    }

    /// One scheduled run. A failure is logged and left for the next tick, which
    /// resumes the run from the step it stopped at. A tick that meets a run in
    /// progress is skipped. The archive runs after the consolidation.
    pub async fn tick(&self) -> Option<RunOutcome> {
        if self.shutdown.token().is_cancelled() {
            return None;
        }
        let outcome = {
            let Ok(_running) = self.running.try_lock() else {
                tracing::info!("a run is in progress, so this tick is skipped");
                return None;
            };
            self.consolidate().await.ok().and_then(|run| run.outcome)
        };
        match self.archive_now().await {
            Ok(_) | Err(RunNowError::Busy) => {}
            Err(RunNowError::Failed(error)) => {
                tracing::error!(error = %format!("{error:#}"), "the archive run did not finish");
            }
        }
        outcome
    }

    /// One archive run now: the closed partitions old enough move to the
    /// archive directory, which is created when it is missing.
    ///
    /// # Errors
    ///
    /// `Busy` when a consolidation or archive run holds the lock.
    pub async fn archive_now(&self) -> Result<ArchiveReport, RunNowError> {
        let _running = self.running.try_lock().map_err(|_| RunNowError::Busy)?;
        self.archive_at(SystemClock.now().0).await
    }

    /// `archive_at` under the lock, at the time given.
    #[cfg(test)]
    async fn archive_at_locked(&self, now_ms: i64) -> Result<ArchiveReport, RunNowError> {
        let _running = self.running.try_lock().map_err(|_| RunNowError::Busy)?;
        self.archive_at(now_ms).await
    }

    /// The archive run, for a caller that holds the lock.
    async fn archive_at(&self, now_ms: i64) -> Result<ArchiveReport, RunNowError> {
        let run = &self.archive;
        let (log_dir, dir, policy) = (run.log_dir.clone(), run.dir.clone(), run.policy);
        let fault = Arc::clone(&run.fault);
        let report = tokio::task::spawn_blocking(move || {
            std::fs::create_dir_all(&dir).map_err(ArchiveError::Io)?;
            archive_partitions(&log_dir, &dir, policy, now_ms, fault.as_ref())
        })
        .await
        .map_err(|error| RunNowError::Failed(error.into()))?
        .map_err(|error| RunNowError::Failed(error.into()))?;
        if !report.archived.is_empty() || !report.finished.is_empty() {
            tracing::info!(archived = ?report.archived, finished = ?report.finished, "log partitions archived");
        }
        Ok(report)
    }

    /// One run now, for the `consolidate` tool.
    ///
    /// # Errors
    ///
    /// `Busy` when a run is in progress, and `Failed` when the run did not
    /// finish; the next call resumes it.
    pub async fn run_now(&self) -> Result<RunManifest, RunNowError> {
        let _running = self.running.try_lock().map_err(|_| RunNowError::Busy)?;
        self.consolidate().await.map_err(RunNowError::Failed)
    }

    async fn consolidate(&self) -> anyhow::Result<RunManifest> {
        let started = std::time::Instant::now();
        let run = self.consolidator.consolidate(&self.store).await;
        release_off_thread(Arc::clone(&self.relief)).await;
        match &run {
            Ok(run) => {
                report(&run.run_id, run.outcome);
                if let Some(run_metrics) = &self.metrics {
                    let readings = run_metrics.sources.read().await;
                    run_metrics
                        .metrics
                        .finish_run(run.outcome, started.elapsed(), readings)
                        .await;
                }
            }
            Err(error) => {
                tracing::error!(error = %format!("{error:#}"), "the consolidation run did not finish");
                // A rollback that could not reopen the store leaves nothing to serve.
                if self.store.get().await.is_err() {
                    self.shutdown.store_lost();
                }
            }
        }
        run
    }
}

fn report(run_id: &str, outcome: Option<RunOutcome>) {
    match outcome {
        Some(RunOutcome::Committed) => tracing::info!(run_id, "consolidation committed"),
        Some(RunOutcome::RolledBack) => {
            tracing::error!(run_id, "consolidation rolled back; the store is as it was")
        }
        Some(RunOutcome::RestoreFailed) => {
            tracing::error!(
                run_id,
                "consolidation could not restore the store; it needs manual inspection"
            )
        }
        None => tracing::warn!(run_id, "consolidation ended with no outcome"),
    }
}

#[cfg(test)]
mod tests;
