// SPDX-License-Identifier: Apache-2.0
//! Which hooks a job builds from the config, and what stops it building them.

use liam_daemon::config::Provider;
use liam_store::FixedClock;

use super::*;
use crate::metrics::sink::MemorySink;
const MIN_PAIRS: usize = 2;

fn metrics() -> Arc<Metrics> {
    let clock = Arc::new(FixedClock::new(Millis(1_000)));
    let sink = Arc::new(MemorySink::new(clock.clone()));
    Arc::new(Metrics::new(sink, clock, MIN_PAIRS))
}

async fn server_for(harness: &Harness) -> MemoryServer {
    let (store, _clock) = harness.store_at(Millis(1_000)).await;
    harness.server(store)
}

struct Paths {
    database: PathBuf,
    log_dir: PathBuf,
}

impl Paths {
    fn of(harness: &Harness) -> Self {
        Self {
            database: database_in(&harness.root),
            log_dir: log_dir_in(&harness.root),
        }
    }
}

fn setup<'a>(
    harness: &'a Harness,
    paths: &'a Paths,
    config: &'a Config,
    server: &'a MemoryServer,
    metrics: Option<Arc<Metrics>>,
) -> JobSetup<'a> {
    JobSetup {
        config,
        database_path: &paths.database,
        log_dir: &paths.log_dir,
        log: harness.log.clone(),
        keys: None,
        embedder: embedder(),
        server,
        shutdown: &harness.shutdown,
        metrics,
    }
}

#[tokio::test]
async fn the_tiering_hook_exists_only_when_tiering_is_enabled() {
    // Arrange
    let harness = Harness::new();
    let server = server_for(&harness).await;
    let paths = Paths::of(&harness);
    let mut on = harness.config.clone();
    on.tiering.enabled = true;
    let mut off = harness.config.clone();
    off.tiering.enabled = false;

    // Act
    let with_tiering = hooks_for(&setup(&harness, &paths, &on, &server, None)).unwrap();
    let without_tiering = hooks_for(&setup(&harness, &paths, &off, &server, None)).unwrap();

    // Assert
    assert!(with_tiering.tiering.is_some());
    assert!(without_tiering.tiering.is_none());
}

#[tokio::test]
async fn the_removed_local_summary_provider_builds_no_summary_part() {
    // Arrange
    let harness = Harness::new();
    let server = server_for(&harness).await;
    let paths = Paths::of(&harness);
    let mut config = harness.config.clone();
    config.summary.enabled = true;
    config.summary.provider = Provider::Local;

    // Act
    let measured = hooks_for(&setup(&harness, &paths, &config, &server, Some(metrics()))).unwrap();
    let unmeasured = hooks_for(&setup(&harness, &paths, &config, &server, None)).unwrap();

    // Assert
    assert!(measured.summary.is_none());
    assert!(unmeasured.summary.is_none());
}

#[tokio::test]
async fn a_run_with_summaries_enabled_skips_the_summary_step() {
    // Arrange
    let harness = Harness::new();
    let server = server_for(&harness).await;
    let paths = Paths::of(&harness);
    let mut config = harness.config.clone();
    config.summary.enabled = true;
    let hooks = hooks_for(&setup(&harness, &paths, &config, &server, None)).unwrap();
    let job = harness.job_with_hooks(&server, honest(), None, hooks);

    // Act
    let outcome = job.tick().await;

    // Assert
    assert_eq!(outcome, Some(RunOutcome::Committed));
    let manifest = RunManifest::load(&harness.manifest_path())
        .unwrap()
        .unwrap();
    assert!(manifest
        .completed_steps
        .iter()
        .any(|step| step == "summarize:skipped"));
}
