// SPDX-License-Identifier: Apache-2.0
//! What `recall` writes to the ranking log, read back from the database file.

use liam_model::{Embedder, TextKind};
use liam_store::{Backend, DefaultBackend, NewNode};
use tokio_util::sync::CancellationToken;

use crate::ranking_log::{
    RankingLimits, RankingLog, RankingLogReport, RankingLogTask, RankingQueue, RankingSink,
    QUEUE_CAPACITY,
};

use super::super::test_doubles::ErroringEmbedder;
use super::*;
use crate::tiering::test_support::shared_test_log;

const DIMS: usize = 8;
const LIMITS: RankingLimits = RankingLimits {
    retention_days: 90,
    max_rows: 50_000,
};
const RECALL_OFFSET_MS: i64 = 60_000;
const LATER_OFFSET_MS: i64 = 3_600_000;
const QUERY: &str = "zorbnax note";
const PER_HOUR: u32 = 100;
const MAX_ISSUED: usize = 100;

/// A server with the log on over a database file, and the queue the task reads.
struct Logged {
    server: MemoryServer,
    /// The same store and embedder, with no log.
    unlogged: MemoryServer,
    queue: Option<RankingQueue>,
    clock: &'static FixedClock,
    base: Millis,
    path: std::path::PathBuf,
    _dir: tempfile::TempDir,
}

async fn open_logged() -> Logged {
    open_logged_with(Arc::new(liam_model::MockEmbedder::new(DIMS))).await
}

async fn open_logged_with(embedder: Arc<dyn Embedder>) -> Logged {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("liam.db");
    // Recent, because the task prunes by the real clock when it starts.
    let base = Millis::now();
    let clock = FixedClock::leak(base);
    let store =
        DefaultGraph::open_with_clock(path.to_str().unwrap(), GraphConfig::new(DIMS), clock)
            .await
            .unwrap()
            // Without an event log a verdict is not kept.
            .with_log(shared_test_log(dir.path()))
            .await
            .unwrap();
    let server = MemoryServer::new(store, embedder, 30).with_feedback(PER_HOUR, MAX_ISSUED);
    let (log, queue) = RankingLog::new(QUEUE_CAPACITY);
    Logged {
        unlogged: server.clone(),
        server: server.with_ranking_log(log),
        queue: Some(queue),
        clock,
        base,
        path,
        _dir: dir,
    }
}

impl Logged {
    /// Runs the task until it has written everything queued, then stops it.
    async fn drain(&mut self) -> RankingLogReport {
        let sink: Arc<dyn RankingSink> = self.server.shared_store();
        let task = RankingLogTask::new(self.queue.take().unwrap(), sink, LIMITS);
        let stop = CancellationToken::new();
        stop.cancel();
        task.run(stop).await
    }

    async fn rows(&self, sql: &str) -> Vec<liam_store::Row> {
        let raw = DefaultBackend::open(self.path.to_str().unwrap(), 1)
            .await
            .unwrap();
        raw.query(sql, &[]).await.unwrap()
    }

    async fn numbers(&self, sql: &str) -> Vec<i64> {
        let rows = self.rows(sql).await;
        rows.iter().map(|row| row.get_i64(0).unwrap()).collect()
    }
}

async fn recall_query(server: &MemoryServer, query: &str) -> String {
    server
        .recall(Parameters(RecallArgs {
            query: query.to_string(),
            ..recall_args()
        }))
        .await
}

#[tokio::test]
async fn a_task_held_back_writes_the_time_of_the_recall_on_each_row() {
    // Arrange
    let mut logged = open_logged().await;
    seed(&logged.server, "fact", "One", "zorbnax note one").await;
    seed(&logged.server, "fact", "Two", "zorbnax note two").await;
    let recalled_at = logged.base.0 + RECALL_OFFSET_MS;
    logged.clock.set(Millis(recalled_at));
    recall_query(&logged.server, QUERY).await;
    logged.clock.set(Millis(logged.base.0 + LATER_OFFSET_MS));

    // Act
    logged.drain().await;

    // Assert
    let times = logged
        .numbers("SELECT DISTINCT at FROM ranking_examples")
        .await;
    assert_eq!(times, vec![recalled_at]);
}

#[tokio::test]
async fn a_recall_of_four_among_twenty_matches_writes_sixteen_rows_and_marks_four_shown() {
    // Arrange
    const MATCHING: usize = 20;
    const K: usize = 4;
    const POOL: i64 = 16;
    let mut logged = open_logged().await;
    for index in 0..MATCHING {
        seed(
            &logged.server,
            "fact",
            &format!("Note {index}"),
            &format!("zorbnax note {index}"),
        )
        .await;
    }

    // Act
    let reply = logged
        .server
        .recall(Parameters(RecallArgs {
            query: QUERY.to_string(),
            k: Some(K),
            ..recall_args()
        }))
        .await;
    logged.drain().await;

    // Assert
    let positions = logged
        .numbers("SELECT position FROM ranking_examples ORDER BY position")
        .await;
    let shown = logged
        .numbers("SELECT shown FROM ranking_examples ORDER BY position")
        .await;
    let mut expected_shown = vec![1; K];
    expected_shown.resize(POOL as usize, 0);
    assert_eq!(positions, (0..POOL).collect::<Vec<_>>());
    assert_eq!(shown, expected_shown);
    let replied: Vec<&str> = reply
        .split("[fact ")
        .skip(1)
        .map(|block| &block[..HANDLE_LEN])
        .collect();
    let logged_shown = logged
        .rows(
            "SELECT l.node_id FROM ranking_examples e
             JOIN node_lineage l ON l.lineage_key = e.lineage_key
             WHERE e.shown = 1 ORDER BY e.position",
        )
        .await;
    let logged_handles: Vec<String> = logged_shown
        .iter()
        .map(|row| row.get_string(0).unwrap()[..HANDLE_LEN].to_string())
        .collect();
    assert_eq!(logged_handles, replied);
}

async fn seed_two(server: &MemoryServer) {
    seed(server, "fact", "One", "zorbnax note one").await;
    seed(server, "fact", "Two", "zorbnax note two").await;
}

impl Logged {
    async fn example_rows(&self) -> Vec<i64> {
        self.numbers("SELECT COUNT(*) FROM ranking_examples").await
    }
}

#[tokio::test]
async fn the_same_store_gives_the_same_reply_with_and_without_the_log() {
    // Arrange
    let mut logged = open_logged().await;
    seed_two(&logged.server).await;

    // Act
    let with_log = recall_query(&logged.server, QUERY).await;
    let without_log = recall_query(&logged.unlogged, QUERY).await;
    logged.drain().await;

    // Assert
    assert_eq!(with_log, without_log);
    assert!(with_log.contains("zorbnax note"), "{with_log}");
}

#[tokio::test]
async fn a_recall_as_of_an_instant_writes_no_row() {
    // Arrange
    let mut logged = open_logged().await;
    seed_two(&logged.server).await;
    let as_of = logged.base.0 + RECALL_OFFSET_MS;

    // Act
    let reply = logged
        .server
        .recall(Parameters(RecallArgs {
            query: QUERY.to_string(),
            as_of: Some(as_of),
            ..recall_args()
        }))
        .await;
    logged.drain().await;

    // Assert
    assert!(reply.contains("zorbnax note"), "{reply}");
    assert_eq!(logged.example_rows().await, vec![0]);
}

#[tokio::test]
async fn a_recall_with_no_match_writes_no_row() {
    // Arrange
    let mut logged = open_logged().await;

    // Act
    let reply = recall_query(&logged.server, QUERY).await;
    logged.drain().await;

    // Assert
    assert_eq!(reply, "no relevant memory");
    assert_eq!(logged.example_rows().await, vec![0]);
}

#[tokio::test]
async fn a_server_with_the_log_off_writes_no_row() {
    // Arrange
    let mut logged = open_logged().await;
    seed_two(&logged.unlogged).await;

    // Act
    let reply = recall_query(&logged.unlogged, QUERY).await;
    logged.drain().await;

    // Assert
    assert!(reply.contains("zorbnax note"), "{reply}");
    assert_eq!(logged.example_rows().await, vec![0]);
}

#[tokio::test]
async fn a_recall_on_a_store_that_fails_the_search_writes_no_row() {
    // Arrange
    let mut logged = open_logged().await;
    seed_two(&logged.server).await;
    let shared = logged.server.shared_store();
    let store = shared.exclusive().await.take();

    // Act
    let reply = recall_query(&logged.server, QUERY).await;
    *shared.exclusive().await = store;
    logged.drain().await;

    // Assert
    assert!(reply.starts_with("recall failed"), "{reply}");
    assert_eq!(logged.example_rows().await, vec![0]);
}

#[tokio::test]
async fn a_recall_cancelled_before_it_starts_writes_no_row() {
    // Arrange
    let mut logged = open_logged().await;
    seed_two(&logged.server).await;
    let cancel = CancellationToken::new();
    cancel.cancel();

    // Act
    let reply = logged
        .server
        .recall_with(recall_args_for(QUERY), cancel)
        .await;
    logged.drain().await;

    // Assert
    assert_eq!(reply.text(), "recall cancelled");
    assert_eq!(logged.example_rows().await, vec![0]);
}

/// Embeds like the mock after sleeping on the tokio clock.
struct SleepingEmbedder(liam_model::MockEmbedder);

#[async_trait::async_trait]
impl Embedder for SleepingEmbedder {
    fn dims(&self) -> usize {
        DIMS
    }
    async fn embed(&self, text: &str, kind: TextKind) -> liam_model::Result<Vec<f32>> {
        tokio::time::sleep(Duration::from_secs(30)).await;
        self.0.embed(text, kind).await
    }
}

#[tokio::test(start_paused = true)]
async fn a_recall_past_its_deadline_writes_no_row() {
    // Arrange
    let mut logged = open_logged_with(Arc::new(SleepingEmbedder(liam_model::MockEmbedder::new(
        DIMS,
    ))))
    .await;
    logged.server = logged.server.with_recall_timeout(1);
    // Seeding embeds each node, so it needs the same sleep: write without a vector.
    seed_without_vector(&logged.server).await;

    // Act
    let reply = logged
        .server
        .recall_with(recall_args_for(QUERY), CancellationToken::new())
        .await;
    logged.drain().await;

    // Assert
    assert!(reply.text().contains("took longer"), "{}", reply.text());
    assert_eq!(logged.example_rows().await, vec![0]);
}

async fn seed_without_vector(server: &MemoryServer) {
    let store = server.store().await.unwrap();
    store
        .insert(NewNode::now("fact", "One", "zorbnax note one"))
        .await
        .unwrap();
}

#[tokio::test]
async fn an_embedder_that_fails_still_logs_the_recall_without_a_vector() {
    // Arrange
    let mut logged = open_logged_with(Arc::new(ErroringEmbedder::new(DIMS))).await;
    seed_without_vector(&logged.server).await;

    // Act
    let reply = recall_query(&logged.server, QUERY).await;
    logged.drain().await;

    // Assert
    assert!(reply.contains("zorbnax note"), "{reply}");
    assert_eq!(
        logged
            .numbers("SELECT DISTINCT vector_used FROM ranking_examples")
            .await,
        vec![0]
    );
}

#[tokio::test]
async fn a_working_embedder_logs_the_recall_with_a_vector() {
    // Arrange
    let mut logged = open_logged().await;
    seed_two(&logged.server).await;

    // Act
    recall_query(&logged.server, QUERY).await;
    logged.drain().await;

    // Assert
    assert_eq!(
        logged
            .numbers("SELECT DISTINCT vector_used FROM ranking_examples")
            .await,
        vec![1]
    );
}

#[tokio::test]
async fn a_recall_through_a_clone_of_the_server_is_logged_to_the_same_queue() {
    // Arrange
    let mut logged = open_logged().await;
    seed_two(&logged.server).await;
    let connection = logged.server.clone();

    // Act
    recall_query(&connection, QUERY).await;
    logged.drain().await;

    // Assert
    assert_eq!(logged.example_rows().await, vec![2]);
}

#[tokio::test]
async fn a_kind_or_a_scope_marks_every_row_filtered_and_neither_does_not() {
    // Arrange
    let mut logged = open_logged().await;
    seed_scoped(
        &logged.server,
        "fact",
        "One",
        "zorbnax note one",
        Some("work"),
    )
    .await;
    seed_scoped(
        &logged.server,
        "fact",
        "Two",
        "zorbnax note two",
        Some("work"),
    )
    .await;
    let recall = |kind: Option<&str>, scope: Option<&str>| RecallArgs {
        query: QUERY.to_string(),
        kind: kind.map(str::to_string),
        scope: scope.map(str::to_string),
        ..recall_args()
    };

    // Act
    for args in [
        recall(None, None),
        recall(Some("fact"), None),
        recall(None, Some("work")),
    ] {
        logged.server.recall(Parameters(args)).await;
    }
    logged.drain().await;

    // Assert: two memories ranked in each of three recalls, one unfiltered
    assert_eq!(
        logged
            .numbers("SELECT COUNT(*) FROM ranking_examples WHERE filtered = 0")
            .await,
        vec![2]
    );
    assert_eq!(
        logged
            .numbers("SELECT COUNT(*) FROM ranking_examples WHERE filtered = 1")
            .await,
        vec![4]
    );
}

#[tokio::test]
async fn a_word_in_the_query_and_in_memory_content_is_in_no_column_of_either_table() {
    // Arrange
    const SENTINEL: &str = "kryptonite";
    let mut logged = open_logged().await;
    seed(
        &logged.server,
        "fact",
        "Rock",
        &format!("{SENTINEL} ore sample"),
    )
    .await;
    seed(
        &logged.server,
        "fact",
        "Dust",
        &format!("{SENTINEL} dust sample"),
    )
    .await;

    // Act
    let reply = recall_query(&logged.server, &format!("{SENTINEL} sample")).await;
    logged
        .server
        .feedback(Parameters(FeedbackArgs {
            result_id: first_handle(&reply),
            correct: true,
        }))
        .await;
    logged.drain().await;

    // Assert
    assert_eq!(logged.example_rows().await, vec![2]);
    assert_eq!(logged.signal_rows().await, vec![1]);
    for table in ["ranking_examples", "ranking_signals"] {
        let columns = logged
            .rows(&format!("SELECT name FROM pragma_table_info('{table}')"))
            .await;
        let any_holds = columns
            .iter()
            .map(|column| format!("{} LIKE '%{SENTINEL}%'", column.get_string(0).unwrap()))
            .collect::<Vec<_>>()
            .join(" OR ");
        let found = logged
            .numbers(&format!("SELECT COUNT(*) FROM {table} WHERE {any_holds}"))
            .await;
        assert_eq!(found, vec![0], "{table}");
    }
}

fn first_handle(reply: &str) -> String {
    let after = reply.split("[fact ").nth(1).expect("a result in the reply");
    after[..HANDLE_LEN].to_string()
}

async fn verdict(server: &MemoryServer, reply: &str, correct: bool) -> String {
    server
        .feedback(Parameters(FeedbackArgs {
            result_id: first_handle(reply),
            correct,
        }))
        .await
}

impl Logged {
    async fn signal_rows(&self) -> Vec<i64> {
        self.numbers("SELECT COUNT(*) FROM ranking_signals").await
    }

    async fn signal_recalls(&self) -> Vec<String> {
        let rows = self.rows("SELECT recall_id FROM ranking_signals").await;
        rows.iter().map(|row| row.get_string(0).unwrap()).collect()
    }
}

async fn verdict_credits_the_recall(correct: bool) {
    // Arrange
    let mut logged = open_logged().await;
    seed(&logged.server, "fact", "One", "zorbnax note one").await;
    let reply = recall_query(&logged.server, QUERY).await;

    // Act
    let said = verdict(&logged.server, &reply, correct).await;
    logged.drain().await;

    // Assert
    assert_eq!(said, "feedback recorded");
    assert_eq!(logged.signal_rows().await, vec![1]);
    let recalls = logged
        .rows("SELECT DISTINCT recall_id FROM ranking_examples")
        .await;
    assert_eq!(
        logged.signal_recalls().await,
        vec![recalls[0].get_string(0).unwrap()]
    );
    assert_eq!(
        logged
            .numbers("SELECT correct FROM ranking_signals WHERE source = 'verdict'")
            .await,
        vec![i64::from(correct)]
    );
}

#[tokio::test]
async fn a_wrong_verdict_on_a_result_stores_one_signal_with_correct_zero_on_that_recall() {
    verdict_credits_the_recall(false).await;
}

#[tokio::test]
async fn a_right_verdict_on_a_result_stores_one_signal_with_correct_one_on_that_recall() {
    verdict_credits_the_recall(true).await;
}

#[tokio::test]
async fn a_verdict_the_throttle_refused_stores_no_signal() {
    // Arrange
    let mut logged = open_logged().await;
    seed(&logged.server, "fact", "One", "zorbnax note one").await;
    let reply = recall_query(&logged.server, QUERY).await;
    let server = logged.server.clone().with_feedback(0, MAX_ISSUED);
    let reply_from_clone = recall_query(&server, QUERY).await;

    // Act
    let said = verdict(&server, &reply_from_clone, true).await;
    logged.drain().await;

    // Assert
    assert!(said.contains("verdicts for this hour"), "{said}");
    assert!(reply.contains("zorbnax"), "{reply}");
    assert_eq!(logged.signal_rows().await, vec![0]);
}

#[tokio::test]
async fn a_verdict_credits_only_the_recall_of_its_own_connection() {
    // Arrange
    let mut logged = open_logged().await;
    seed(&logged.server, "fact", "One", "zorbnax note one").await;
    let own = logged.server.clone();
    let other = logged.server.clone();
    let own_at = logged.base.0 + RECALL_OFFSET_MS;
    logged.clock.set(Millis(own_at));
    let own_reply = recall_query(&own, QUERY).await;
    logged.clock.set(Millis(logged.base.0 + LATER_OFFSET_MS));
    recall_query(&other, QUERY).await;

    // Act
    verdict(&own, &own_reply, false).await;
    logged.drain().await;

    // Assert
    let own_recall = logged
        .rows(&format!(
            "SELECT DISTINCT recall_id FROM ranking_examples WHERE at = {own_at}"
        ))
        .await;
    assert_eq!(
        logged.signal_recalls().await,
        vec![own_recall[0].get_string(0).unwrap()]
    );
}

#[tokio::test]
async fn a_verdict_with_no_recall_in_the_last_30_minutes_succeeds_and_stores_no_signal() {
    // Arrange
    let mut logged = open_logged().await;
    seed(&logged.server, "fact", "One", "zorbnax note one").await;
    // A recall as of an instant is not logged, but it still hands out handles.
    let reply = logged
        .server
        .recall(Parameters(RecallArgs {
            query: QUERY.to_string(),
            as_of: Some(logged.base.0 + RECALL_OFFSET_MS),
            ..recall_args()
        }))
        .await;

    // Act
    let said = verdict(&logged.server, &reply, true).await;
    logged.drain().await;

    // Assert
    assert_eq!(said, "feedback recorded");
    assert_eq!(logged.signal_rows().await, vec![0]);
}

#[tokio::test]
async fn a_verdict_on_a_full_queue_still_succeeds_and_is_kept_as_feedback() {
    // Arrange
    let mut logged = open_logged().await;
    seed(&logged.server, "fact", "One", "zorbnax note one").await;
    let (log, queue) = RankingLog::new(1);
    logged.server = logged.server.with_ranking_log(log);
    logged.queue = Some(queue);
    let reply = recall_query(&logged.server, QUERY).await;

    // Act
    let said = verdict(&logged.server, &reply, true).await;
    let report = logged.drain().await;

    // Assert
    assert_eq!(said, "feedback recorded");
    assert_eq!(
        logged.numbers("SELECT COUNT(*) FROM item_feedback").await,
        vec![1]
    );
    assert_eq!(logged.signal_rows().await, vec![0]);
    assert_eq!(report.dropped, 1);
}

#[tokio::test]
async fn the_feedback_reply_and_rows_are_the_same_with_the_log_on_and_off() {
    // Arrange
    let mut logged = open_logged().await;
    seed(&logged.server, "fact", "One", "zorbnax note one").await;
    let on_reply = recall_query(&logged.server, QUERY).await;
    let off_reply = recall_query(&logged.unlogged, QUERY).await;

    // Act
    let on = verdict(&logged.server, &on_reply, true).await;
    let off = verdict(&logged.unlogged, &off_reply, true).await;
    logged.drain().await;

    // Assert
    assert_eq!(on, off);
    assert_eq!(
        logged
            .numbers("SELECT correct FROM item_feedback ORDER BY event_id")
            .await,
        vec![1, 1]
    );
}
