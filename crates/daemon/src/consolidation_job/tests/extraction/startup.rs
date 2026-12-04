// SPDX-License-Identifier: Apache-2.0
//! The job as the daemon builds it: what start does and does not do.

use super::rules::{mention_facts, with_ada};
use super::*;
use crate::test_logs::{capture, captured};

/// The name an older daemon gave its model server's pidfile, beside the database.
const LEFTOVER_PIDFILE_SUFFIX: &str = ".sidecar.pid";

fn started(harness: &Harness, server: &MemoryServer, config: &Config) -> ConsolidationJob {
    ConsolidationJob::new(JobSetup {
        keys: None,
        config,
        database_path: &database_in(&harness.root),
        log_dir: &log_dir_in(&harness.root),
        log: harness.log.clone(),
        embedder: embedder(),
        server,
        shutdown: &harness.shutdown,
        metrics: None,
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
async fn start_warns_about_a_leftover_pidfile_and_keeps_it_whether_extraction_is_on_or_off() {
    for enabled in [false, true] {
        // Arrange
        capture();
        let harness = Harness::new();
        let server = seeded(&harness).await;
        let config = extraction_config(&harness, enabled);
        let mut pidfile = database_in(&harness.root).into_os_string();
        pidfile.push(LEFTOVER_PIDFILE_SUFFIX);
        let pidfile = std::path::PathBuf::from(pidfile);
        std::fs::write(&pidfile, "4242 100 8080\n").unwrap();

        // Act
        started(&harness, &server, &config);

        // Assert
        assert!(pidfile.exists(), "enabled = {enabled}");
        let logged = captured();
        assert!(
            logged.contains(&pidfile.display().to_string()),
            "enabled = {enabled}: {logged}"
        );
    }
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
