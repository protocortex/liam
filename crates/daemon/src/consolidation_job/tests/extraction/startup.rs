// SPDX-License-Identifier: Apache-2.0
//! The job as the daemon builds it: what start does and does not do.

use super::rules::{mention_facts, with_ada};
use super::*;

fn started(harness: &Harness, server: &MemoryServer, config: &Config) -> ConsolidationJob {
    ConsolidationJob::new(JobSetup {
        keys: None,
        config,
        database_path: &database_in(&harness.root),
        log_dir: &log_dir_in(&harness.root),
        log: harness.log.clone(),
        embedder: embedder(),
        store: server.shared_store(),
        tick: server.tick_deps(),
        shutdown: &harness.shutdown,
        metrics: None,
        relief: Arc::new(NoRelief),
    })
    .unwrap()
}

fn extraction_config(harness: &Harness, enabled: bool) -> Config {
    let mut config = harness.config.clone();
    config.extraction = ExtractionConfig {
        enabled,
        min_event_chars: SHORT_EVENT_CHARS,
        ..ExtractionConfig::default()
    };
    config
}

#[tokio::test]
async fn extraction_runs_only_when_the_config_turns_it_on() {
    for (enabled, facts) in [(true, 1), (false, 0)] {
        // Arrange
        let harness = Harness::new();
        let server = with_ada(&harness, 1).await;
        let job = started(&harness, &server, &extraction_config(&harness, enabled));

        // Act
        let outcome = job.tick().await;

        // Assert
        assert_eq!(outcome, Some(RunOutcome::Committed), "enabled = {enabled}");
        let store = server.store().await.unwrap();
        assert_eq!(
            mention_facts(&store).await.len(),
            facts,
            "enabled = {enabled}"
        );
    }
}
