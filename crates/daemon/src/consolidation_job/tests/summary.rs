// SPDX-License-Identifier: Apache-2.0
//! The summary part inside whole runs, on real database and log files,
//! driven through `tick()`.

use liam_daemon::config::SummaryConfig;
use liam_daemon::consolidation::hooks::ConsolidationHookSet;
use liam_store::{ContentEmbedder, EmbedError};

use super::*;
use crate::summary::hooks::SummaryHooks;
use crate::summary::tree::SummaryBasis;

const NOTES: usize = 4;

struct FixedEmbedder;

#[async_trait]
impl ContentEmbedder for FixedEmbedder {
    async fn embed(&self, _text: &str) -> Result<Vec<f32>, EmbedError> {
        let mut vector = vec![0.0; DIMS];
        vector[0] = 1.0;
        Ok(vector)
    }
}

/// An embedder that is down, so no sentence can be embedded.
struct BrokenEmbedder;

#[async_trait]
impl ContentEmbedder for BrokenEmbedder {
    async fn embed(&self, _text: &str) -> Result<Vec<f32>, EmbedError> {
        Err(EmbedError::from("the embedder is down".to_string()))
    }
}

fn note(n: usize) -> NewNode {
    let mut vector = vec![0.0; DIMS];
    vector[0] = 1.0;
    NewNode::now(
        "fact",
        format!("Note {n}"),
        format!("ledger notes number {n} cover quarterly forecasts for the team"),
    )
    .with_embedding(vector)
}

async fn filled(harness: &Harness) -> MemoryServer {
    let (store, _clock) = harness.store_at(Millis(1000)).await;
    for n in 0..NOTES {
        store.insert(note(n)).await.unwrap();
    }
    harness.server(store)
}

fn hooks_over(config: SummaryConfig) -> ConsolidationHookSet {
    hooks_with(config, Arc::new(FixedEmbedder))
}

fn hooks_with(config: SummaryConfig, embedder: Arc<dyn ContentEmbedder>) -> ConsolidationHookSet {
    ConsolidationHookSet {
        summary: Some(Arc::new(SummaryHooks {
            config,
            embedder,
            basis: SummaryBasis::Vectors,
        })),
        ..Default::default()
    }
}

fn enabled() -> SummaryConfig {
    SummaryConfig {
        enabled: true,
        ..SummaryConfig::default()
    }
}

fn manifest_of(harness: &Harness) -> RunManifest {
    RunManifest::load(&harness.manifest_path())
        .unwrap()
        .unwrap()
}

fn done(manifest: &RunManifest, step: &str) -> bool {
    manifest.completed_steps.iter().any(|done| done == step)
}

async fn live_summaries(server: &MemoryServer) -> usize {
    server
        .store()
        .await
        .unwrap()
        .live_summaries(1, "")
        .await
        .unwrap()
        .len()
}

#[tokio::test]
async fn a_committed_run_keeps_the_summaries_it_wrote() {
    // Arrange
    let harness = Harness::new();
    let server = filled(&harness).await;
    let job = harness.job_with_hooks(&server, honest(), None, hooks_over(enabled()));

    // Act
    let outcome = job.tick().await;

    // Assert
    assert_eq!(outcome, Some(RunOutcome::Committed));
    assert_eq!(live_summaries(&server).await, 1);
    let manifest = manifest_of(&harness);
    assert!(done(&manifest, "summarize"));
    assert!(!done(&manifest, "summarize:partial"));
}

#[tokio::test]
async fn a_failed_sentence_embed_makes_the_step_partial_and_the_run_still_commits() {
    // Arrange
    let harness = Harness::new();
    let server = filled(&harness).await;
    let hooks = hooks_with(enabled(), Arc::new(BrokenEmbedder));
    let job = harness.job_with_hooks(&server, honest(), None, hooks);

    // Act
    let outcome = job.tick().await;

    // Assert
    assert_eq!(outcome, Some(RunOutcome::Committed));
    assert_eq!(live_summaries(&server).await, 0);
    assert!(done(&manifest_of(&harness), "summarize:partial"));
}

#[tokio::test]
async fn a_rolled_back_run_leaves_no_summary_and_the_next_run_writes_it() {
    // Arrange
    let harness = Harness::new();
    let server = filled(&harness).await;
    let rolled_back = harness.job_with_hooks(&server, regresses(), None, hooks_over(enabled()));

    // Act
    let first = rolled_back.tick().await;

    // Assert
    assert_eq!(first, Some(RunOutcome::RolledBack));
    assert_eq!(live_summaries(&server).await, 0);

    // Act
    let retry = harness.job_with_hooks(&server, honest(), None, hooks_over(enabled()));
    let second = retry.tick().await;

    // Assert
    assert_eq!(second, Some(RunOutcome::Committed));
    assert_eq!(live_summaries(&server).await, 1);
}

#[tokio::test]
async fn a_run_without_a_summary_part_records_the_step_as_skipped() {
    // Arrange
    let harness = Harness::new();
    let server = filled(&harness).await;
    let job = harness.job(&server, honest());

    // Act
    let outcome = job.tick().await;

    // Assert
    assert_eq!(outcome, Some(RunOutcome::Committed));
    assert!(done(&manifest_of(&harness), "summarize:skipped"));
}
