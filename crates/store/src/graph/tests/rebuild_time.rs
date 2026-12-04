// SPDX-License-Identifier: Apache-2.0
//! Rebuild time against store size. Each ignored test fills a log through the
//! log-first path, rebuilds it into an empty store and prints one
//! `eval-measure` line, which `ci/check-ceiling.sh` compares with the stored
//! ceiling. The smoke test runs on every `cargo test` and checks the rebuild
//! itself at a small size.

use super::support::{fact_at, Env};
use super::*;
use crate::types::{EpisodeEdge, EpisodeRef};
use crate::DefaultBackend;

/// Nodes in each episode batch, which is one durable log append.
const EPISODE_NODES: usize = 100;
const SMOKE_NODES: usize = 200;
const CLOCK_START: i64 = 1000;

/// Nodes of each timed run, with the measure name `ci/eval-ceilings.toml` keys
/// its ceiling by.
const NODES_1K: usize = 1_000;
const NODES_10K: usize = 10_000;
const NODES_100K: usize = 100_000;

/// Writes `nodes` nodes, chained by edges within each episode, then rebuilds the
/// log into a fresh store and returns the report with the rebuild's seconds.
async fn fill_and_rebuild(nodes: usize) -> (RebuildReport, f64) {
    // Arrange
    let env = Env::new();
    let clock = Arc::new(FixedClock::new(Millis(CLOCK_START)));
    let (source, log) = env
        .open::<DefaultBackend>("source.db", Arc::clone(&clock))
        .await;
    for episode in 0..nodes / EPISODE_NODES {
        let batch = (0..EPISODE_NODES)
            .map(|n| fact_at(&format!("episode-{episode}-{n}")))
            .collect();
        let edges = (1..EPISODE_NODES)
            .map(|n| EpisodeEdge {
                from: EpisodeRef::New(n - 1),
                to: EpisodeRef::New(n),
                kind: "mentions".to_owned(),
                attributes: serde_json::json!({}),
            })
            .collect();
        source.ingest_episode(batch, edges).await.unwrap();
    }
    drop(source);
    drop(log);
    let (fresh, fresh_log) = env
        .open::<DefaultBackend>("fresh.db", Arc::clone(&clock))
        .await;

    // Act
    let started = std::time::Instant::now();
    let (_rebuilt, report) = fresh
        .rebuild_from_log(fresh_log, RebuildMode::RequireEmpty)
        .await
        .unwrap();
    (report, started.elapsed().as_secs_f64())
}

/// Runs one timed case and prints the line the ceiling check reads.
async fn record(measure: &str, nodes: usize) {
    let (report, secs) = fill_and_rebuild(nodes).await;

    // Assert
    assert_eq!(report.live_nodes, nodes, "the rebuild lost nodes");
    println!("eval-measure {measure} {secs:.3}");
}

#[tokio::test]
async fn the_smoke_rebuild_restores_every_node() {
    // Act
    let (report, secs) = fill_and_rebuild(SMOKE_NODES).await;

    // Assert
    assert_eq!(report.live_nodes, SMOKE_NODES);
    assert!(secs > 0.0, "the rebuild took no measurable time");
}

#[tokio::test]
#[ignore = "timed eval: run by model-tests.yml"]
async fn rebuild_time_1k() {
    record("rebuild_1k_secs", NODES_1K).await;
}

#[tokio::test]
#[ignore = "timed eval: run by model-tests.yml"]
async fn rebuild_time_10k() {
    record("rebuild_10k_secs", NODES_10K).await;
}

#[tokio::test]
#[ignore = "timed eval: run by model-tests.yml, nightly and by hand only"]
async fn rebuild_time_100k() {
    record("rebuild_100k_secs", NODES_100K).await;
}
