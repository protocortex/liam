// SPDX-License-Identifier: Apache-2.0
//! Which hooks a job builds from the config, and what stops it building them.

use super::*;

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
        store: server.shared_store(),
        tick: server.tick_deps(),
        shutdown: &harness.shutdown,
        metrics,
        relief: Arc::new(NoRelief),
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
async fn summaries_enabled_builds_the_summary_part_and_disabled_builds_none() {
    // Arrange
    let harness = Harness::new();
    let server = server_for(&harness).await;
    let paths = Paths::of(&harness);
    let mut enabled = harness.config.clone();
    enabled.summary.enabled = true;
    let mut disabled = harness.config.clone();
    disabled.summary.enabled = false;

    // Act
    let with_summaries = hooks_for(&setup(&harness, &paths, &enabled, &server, None)).unwrap();
    let without_summaries = hooks_for(&setup(&harness, &paths, &disabled, &server, None)).unwrap();

    // Assert
    assert!(with_summaries.summary.is_some());
    assert!(without_summaries.summary.is_none());
}

#[tokio::test]
async fn a_run_with_summaries_disabled_skips_the_summary_step() {
    // Arrange
    let harness = Harness::new();
    let server = server_for(&harness).await;
    let paths = Paths::of(&harness);
    let mut config = harness.config.clone();
    config.summary.enabled = false;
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

#[test]
fn the_summary_basis_is_words_without_a_model_and_vectors_with_one() {
    for (provider, expected) in [
        ("none", SummaryBasis::Words),
        ("local", SummaryBasis::Vectors),
        ("mock", SummaryBasis::Vectors),
    ] {
        // Arrange
        let mut config = Harness::new().config;
        config.embedder.provider = provider.to_string();

        // Act
        let basis = summary_basis(&config.embedder);

        // Assert
        assert_eq!(basis, expected, "{provider}");
    }
}
