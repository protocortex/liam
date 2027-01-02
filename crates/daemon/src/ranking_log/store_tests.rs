// SPDX-License-Identifier: Apache-2.0
//! The sink and the start-up wiring, over a real store.

use liam_store::{DefaultGraph, GraphConfig, NewNode, Query};

use super::*;
use crate::config::RankingConfig;

const DIMS: usize = 8;
const STOP_DEADLINE: Duration = Duration::from_secs(5);
const OLD_DAYS: i64 = 91;
const NEW_DAYS: i64 = 1;
/// Enough turns of the scheduler for the task to run everything that is ready.
const SETTLE_YIELDS: usize = 20;

async fn shared_store() -> Arc<SharedStore> {
    let store = DefaultGraph::open(":memory:", GraphConfig::new(DIMS))
        .await
        .unwrap();
    Arc::new(SharedStore::new(store))
}

/// The ranked hit of a node saved in `store`.
async fn saved_hit(shared: &SharedStore, text: &str) -> ExplainedHit {
    let store = shared.get().await.unwrap();
    store
        .insert(NewNode::now("fact", text, format!("{text} content")))
        .await
        .unwrap();
    let (hits, _) = store.query_timed(&Query::text(text)).await.unwrap();
    hits.into_iter().next().unwrap()
}

fn days_ago(days: i64) -> Millis {
    Millis(Millis::now().0 - Millis::days(days).0)
}

fn recall_of(id: &str, at: Millis, hit: &ExplainedHit) -> RankingRecall {
    RankingRecall {
        recall_id: id.to_string(),
        at,
        feature_version: FEATURE_VERSION,
        vector_used: false,
        filtered: false,
        query_terms: 1,
        rows: vec![features("query", hit, at)],
    }
}

fn logged(id: &str, hit: ExplainedHit) -> LoggedRecall {
    LoggedRecall {
        recall_id: id.to_string(),
        at: Millis::now(),
        vector_used: false,
        filtered: false,
        query: "query".to_string(),
        shown: 1,
        hits: vec![hit],
    }
}

fn config(log_examples: bool) -> RankingConfig {
    RankingConfig {
        log_examples,
        ..RankingConfig::default()
    }
}

#[tokio::test]
async fn the_shared_store_writes_counts_and_prunes_a_recall() {
    // Arrange
    let shared = shared_store().await;
    let hit = saved_hit(&shared, "zorbnax").await;
    let sink: &dyn RankingSink = shared.as_ref();
    let at = days_ago(NEW_DAYS);

    // Act
    let written = sink
        .put_ranking_recall(&recall_of("recall-1", at, &hit))
        .await
        .unwrap();
    let counted = sink.ranking_log_counts().await.unwrap();
    let removed = sink
        .prune_ranking_log(Millis(at.0 + 1), u64::MAX)
        .await
        .unwrap();

    // Assert
    assert_eq!((written, counted.recalls, counted.rows), (1, 1, 1));
    assert_eq!(removed, 1);
    assert_eq!(sink.ranking_log_counts().await.unwrap().rows, 0);
}

#[tokio::test]
async fn a_store_that_is_unavailable_fails_each_call_with_a_backend_error() {
    // Arrange
    let shared = shared_store().await;
    let hit = saved_hit(&shared, "zorbnax").await;
    *shared.exclusive().await = None;
    let sink: &dyn RankingSink = shared.as_ref();

    // Act
    let put = sink
        .put_ranking_recall(&recall_of("recall-1", Millis::now(), &hit))
        .await;
    let pruned = sink.prune_ranking_log(Millis::now(), 1).await;
    let counted = sink.ranking_log_counts().await;

    // Assert
    assert!(matches!(put, Err(liam_store::Error::Backend(_))));
    assert!(matches!(pruned, Err(liam_store::Error::Backend(_))));
    assert!(matches!(counted, Err(liam_store::Error::Backend(_))));
}

#[tokio::test]
async fn with_the_log_off_the_task_still_prunes_and_the_server_gets_no_log() {
    // Arrange
    let shared = shared_store().await;
    let hit = saved_hit(&shared, "zorbnax").await;
    shared
        .put_ranking_recall(&recall_of("old", days_ago(OLD_DAYS), &hit))
        .await
        .unwrap();
    shared
        .put_ranking_recall(&recall_of("new", days_ago(NEW_DAYS), &hit))
        .await
        .unwrap();
    let (log, task) = start(&config(false), Arc::clone(&shared) as Arc<dyn RankingSink>);
    let stop = CancellationToken::new();
    stop.cancel();

    // Act
    task.run(stop).await;

    // Assert
    let counted = shared.ranking_log_counts().await.unwrap();
    assert!(log.is_none());
    assert_eq!((counted.recalls, counted.rows), (1, 1));
}

#[tokio::test]
async fn with_the_log_off_the_task_keeps_running_until_it_is_stopped() {
    // Arrange
    let shared = shared_store().await;
    let (_log, task) = start(&config(false), Arc::clone(&shared) as Arc<dyn RankingSink>);
    let running = RankingLogRun::start(task);

    // Act
    for _ in 0..SETTLE_YIELDS {
        tokio::task::yield_now().await;
    }

    // Assert
    assert!(!running.is_finished());
    running.stop(STOP_DEADLINE).await;
}

#[tokio::test]
async fn with_the_log_on_a_queued_recall_is_written_when_the_run_stops() {
    // Arrange
    let shared = shared_store().await;
    let hit = saved_hit(&shared, "zorbnax").await;
    let (log, task) = start(&config(true), Arc::clone(&shared) as Arc<dyn RankingSink>);
    let log = log.expect("the log is on");
    let running = RankingLogRun::start(task);
    log.send(logged("recall-1", hit), Instant::now());

    // Act
    running.stop(STOP_DEADLINE).await;

    // Assert
    let counted = shared.ranking_log_counts().await.unwrap();
    assert_eq!((counted.recalls, counted.rows), (1, 1));
}
