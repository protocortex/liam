// SPDX-License-Identifier: Apache-2.0
//! The ranking log: what a recall stores, which recall a signal credits, and
//! what pruning removes.

use liam_log::test_support::FailingLogWriter;

use super::support::{count, share};
use super::*;
use crate::types::{RankingLogCounts, RankingRecall, RankingRow, RankingSignal, SignalSource};
use crate::value::Row;

const DIMS: usize = 8;
const EXAMPLES: &str = "ranking_examples";
const SIGNALS: &str = "ranking_signals";
const FIRST_SAVE: i64 = 1000;
const SECOND_SAVE: i64 = 2000;

async fn open() -> (DefaultGraph, &'static FixedClock) {
    let clock = FixedClock::leak(Millis(FIRST_SAVE));
    let g = DefaultGraph::open_with_clock(":memory:", GraphConfig::new(DIMS), clock)
        .await
        .unwrap();
    (g, clock)
}

/// A node of its own lineage, named by `subject`.
async fn fact_node<B: Backend>(g: &Graph<B>, subject: &str) -> NodeId {
    g.upsert_by(
        NewNode::now("fact", subject, format!("text about {subject}"))
            .with_subject(subject)
            .with_producer("agent-a"),
    )
    .await
    .unwrap()
}

fn row(node: &NodeId) -> RankingRow {
    RankingRow {
        node_id: node.clone(),
        shown: true,
        expanded: false,
        lexical_rank: None,
        vector_rank: None,
        cold_rank: None,
        bm25: None,
        vector_similarity: None,
        rrf: 0.5,
        feedback: 0.0,
        confidence: 0.75,
        score: 0.5,
        age_ms: 10,
        content_chars: 20,
        matched_terms: 1,
    }
}

fn recall(recall_id: &str, at: i64, rows: Vec<RankingRow>) -> RankingRecall {
    RankingRecall {
        recall_id: recall_id.to_owned(),
        at: Millis(at),
        feature_version: 1,
        vector_used: false,
        filtered: false,
        query_terms: 2,
        rows,
    }
}

/// A recall of `n` rows that all show `node`.
fn recall_of(recall_id: &str, at: i64, node: &NodeId, n: usize) -> RankingRecall {
    recall(recall_id, at, vec![row(node); n])
}

fn signal(node: &NodeId, source: SignalSource, at: i64, recall_ids: &[&str]) -> RankingSignal {
    RankingSignal {
        node_id: node.clone(),
        source,
        at: Millis(at),
        recall_ids: recall_ids.iter().map(|id| (*id).to_owned()).collect(),
    }
}

fn verdict(node: &NodeId, correct: bool, at: i64, recall_ids: &[&str]) -> RankingSignal {
    signal(node, SignalSource::Verdict { correct }, at, recall_ids)
}

async fn query<B: Backend>(g: &Graph<B>, sql: &str, params: &[Value]) -> Vec<Row> {
    g.backend.query(sql, params).await.unwrap()
}

async fn recall_ids<B: Backend>(g: &Graph<B>, table: &str) -> Vec<String> {
    let sql = format!("SELECT DISTINCT recall_id FROM {table} ORDER BY recall_id");
    let rows = query(g, &sql, &[]).await;
    rows.iter().map(|r| r.get_string(0).unwrap()).collect()
}

/// `(recall_id, source, correct, at)` of every signal.
async fn signals<B: Backend>(g: &Graph<B>) -> Vec<(String, String, Option<i64>, i64)> {
    let rows = query(
        g,
        "SELECT recall_id, source, correct, at FROM ranking_signals ORDER BY recall_id, source",
        &[],
    )
    .await;
    rows.iter()
        .map(|r| {
            let correct = match r.0[2] {
                Value::Null => None,
                _ => Some(r.get_i64(2).unwrap()),
            };
            (
                r.get_string(0).unwrap(),
                r.get_string(1).unwrap(),
                correct,
                r.get_i64(3).unwrap(),
            )
        })
        .collect()
}

fn is_null(row: &Row, column: usize) -> bool {
    matches!(row.0[column], Value::Null)
}

#[tokio::test]
async fn put_ranking_recall_returns_the_rows_left_after_a_deleted_node() {
    // Arrange
    let (g, _clock) = open().await;
    let a = fact_node(&g, "a").await;
    let gone = fact_node(&g, "gone").await;
    let b = fact_node(&g, "b").await;
    let gone_lineage = g.lineage_of(&gone).await.unwrap().unwrap();
    g.backend
        .execute("DELETE FROM nodes WHERE id = ?1", &[gone.as_str().into()])
        .await
        .unwrap();

    // Act
    let written = g
        .put_ranking_recall(&recall("r1", 1000, vec![row(&a), row(&gone), row(&b)]))
        .await
        .unwrap();
    let credited = g
        .put_ranking_signal(&signal(&gone, SignalSource::Linked, 1001, &["r1"]))
        .await
        .unwrap();

    // Assert
    assert_eq!(written, 2);
    assert!(!credited);
    assert_eq!(count(&g, EXAMPLES).await, 2);
    for table in [EXAMPLES, SIGNALS] {
        let sql = format!("SELECT COUNT(*) FROM {table} WHERE lineage_key = ?1");
        let held = query(&g, &sql, &[gone_lineage.as_str().into()]).await;
        assert_eq!(held[0].get_i64(0).unwrap(), 0, "{table}");
    }
}

#[tokio::test]
async fn put_ranking_recall_stores_the_values_it_is_given() {
    // Arrange
    let (g, _clock) = open().await;
    let a = fact_node(&g, "a").await;
    let b = fact_node(&g, "b").await;
    let full = RankingRow {
        shown: false,
        expanded: true,
        lexical_rank: Some(4),
        vector_rank: Some(5),
        cold_rank: Some(6),
        bm25: Some(1.25),
        vector_similarity: Some(0.875),
        rrf: 0.125,
        feedback: 0.0625,
        confidence: 0.5,
        score: 0.1875,
        age_ms: 777,
        content_chars: 88,
        matched_terms: 3,
        ..row(&a)
    };
    let mut call = recall("r1", 4242, vec![full, row(&b)]);
    call.feature_version = 7;
    call.vector_used = true;
    call.filtered = true;
    call.query_terms = 9;

    // Act
    let written = g.put_ranking_recall(&call).await.unwrap();

    // Assert
    assert_eq!(written, 2);
    let rows = query(
        &g,
        "SELECT position, at, feature_version, shown, expanded, vector_used, filtered,
                lexical_rank, vector_rank, cold_rank, bm25, vector_similarity, rrf, feedback,
                confidence, score, age_ms, content_chars, query_terms, matched_terms
         FROM ranking_examples ORDER BY position",
        &[],
    )
    .await;
    let first = &rows[0];
    let ints: Vec<i64> = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
        .iter()
        .map(|i| first.get_i64(*i).unwrap())
        .collect();
    assert_eq!(ints, vec![0, 4242, 7, 0, 1, 1, 1, 4, 5, 6]);
    let reals: Vec<f64> = (10..16).map(|i| first.get_f64(i).unwrap()).collect();
    assert_eq!(reals, vec![1.25, 0.875, 0.125, 0.0625, 0.5, 0.1875]);
    let tail: Vec<i64> = (16..20).map(|i| first.get_i64(i).unwrap()).collect();
    assert_eq!(tail, vec![777, 88, 9, 3]);
    let second = &rows[1];
    assert_eq!(second.get_i64(0).unwrap(), 1);
    assert_eq!(second.get_i64(3).unwrap(), 1, "shown");
    for column in [7, 8, 9, 10, 11] {
        assert!(is_null(second, column), "column {column} stays NULL");
    }
}

#[tokio::test]
async fn a_signal_credits_only_the_newer_of_two_recalls_that_showed_the_memory() {
    // Arrange
    let (g, _clock) = open().await;
    let a = fact_node(&g, "a").await;
    g.put_ranking_recall(&recall_of("r1", 100, &a, 1))
        .await
        .unwrap();
    g.put_ranking_recall(&recall_of("r2", 200, &a, 1))
        .await
        .unwrap();

    // Act
    let credited = g
        .put_ranking_signal(&verdict(&a, true, 300, &["r1", "r2"]))
        .await
        .unwrap();

    // Assert
    assert!(credited);
    assert_eq!(
        signals(&g).await,
        vec![("r2".to_owned(), "verdict".to_owned(), Some(1), 300)]
    );
}

#[tokio::test]
async fn a_signal_credits_nothing_for_a_memory_that_was_logged_but_not_shown() {
    // Arrange
    let (g, _clock) = open().await;
    let a = fact_node(&g, "a").await;
    let hidden = RankingRow {
        shown: false,
        ..row(&a)
    };
    g.put_ranking_recall(&recall("r1", 100, vec![hidden]))
        .await
        .unwrap();

    // Act
    let credited = g
        .put_ranking_signal(&verdict(&a, true, 300, &["r1"]))
        .await
        .unwrap();

    // Assert
    assert!(!credited);
    assert_eq!(count(&g, SIGNALS).await, 0);
}

#[tokio::test]
async fn a_signal_credits_nothing_for_a_recall_id_it_does_not_name() {
    // Arrange
    let (g, _clock) = open().await;
    let a = fact_node(&g, "a").await;
    g.put_ranking_recall(&recall_of("r1", 100, &a, 1))
        .await
        .unwrap();

    // Act
    let other = g
        .put_ranking_signal(&verdict(&a, true, 300, &["r9"]))
        .await
        .unwrap();
    let none = g
        .put_ranking_signal(&verdict(&a, true, 300, &[]))
        .await
        .unwrap();

    // Assert
    assert!(!other);
    assert!(!none);
    assert_eq!(count(&g, SIGNALS).await, 0);
}

/// A shown node `old` that `upsert_by` replaced at `SECOND_SAVE`, with a recall
/// of `old` at `recall_at`. Returns whether a `replaced` signal for the new
/// node, from a save that began at `save_started`, credited the recall.
async fn replaced_credits(recall_at: i64, save_started: i64) -> bool {
    let (g, clock) = open().await;
    let old = fact_node(&g, "price").await;
    g.put_ranking_recall(&recall_of("r1", recall_at, &old, 1))
        .await
        .unwrap();
    clock.set(Millis(SECOND_SAVE));
    let new = g
        .upsert_by(
            NewNode::now("fact", "price", "a different price")
                .with_subject("price")
                .with_producer("agent-a"),
        )
        .await
        .unwrap();
    let replaced = SignalSource::Replaced {
        save_started: Millis(save_started),
    };
    g.put_ranking_signal(&signal(&new, replaced, SECOND_SAVE, &["r1"]))
        .await
        .unwrap()
}

#[tokio::test]
async fn replaced_credits_a_shown_fact_that_upsert_by_replaced() {
    // Arrange, Act
    let credited = replaced_credits(1500, SECOND_SAVE).await;

    // Assert
    assert!(credited);
}

#[tokio::test]
async fn replaced_is_stored_without_a_verdict_value() {
    // Arrange
    let (g, clock) = open().await;
    let old = fact_node(&g, "price").await;
    g.put_ranking_recall(&recall_of("r1", 1500, &old, 1))
        .await
        .unwrap();
    clock.set(Millis(SECOND_SAVE));
    let new = g
        .upsert_by(
            NewNode::now("fact", "price", "a different price")
                .with_subject("price")
                .with_producer("agent-a"),
        )
        .await
        .unwrap();
    let replaced = SignalSource::Replaced {
        save_started: Millis(SECOND_SAVE),
    };

    // Act
    g.put_ranking_signal(&signal(&new, replaced, 2100, &["r1"]))
        .await
        .unwrap();

    // Assert
    assert_eq!(
        signals(&g).await,
        vec![("r1".to_owned(), "replaced".to_owned(), None, 2100)]
    );
}

#[tokio::test]
async fn replaced_credits_nothing_for_the_same_text_saved_again_on_a_logged_store() {
    // Arrange
    let clock = FixedClock::leak(Millis(FIRST_SAVE));
    let g = DefaultGraph::open_with_clock(":memory:", GraphConfig::new(DIMS), clock)
        .await
        .unwrap()
        .with_log(share(FailingLogWriter::fail_after(u64::MAX)))
        .await
        .unwrap();
    let save = || {
        NewNode::now("fact", "price", "the same price")
            .with_subject("price")
            .with_producer("agent-a")
    };
    let first = g.upsert_by(save()).await.unwrap();
    g.put_ranking_recall(&recall_of("r1", 1500, &first, 1))
        .await
        .unwrap();
    clock.set(Millis(SECOND_SAVE));

    // Act
    let second = g.upsert_by(save()).await.unwrap();
    let credited = g
        .put_ranking_signal(&signal(
            &second,
            SignalSource::Replaced {
                save_started: Millis(SECOND_SAVE),
            },
            SECOND_SAVE,
            &["r1"],
        ))
        .await
        .unwrap();

    // Assert
    assert_eq!(second, first, "the duplicate returns the live node");
    assert!(!credited);
}

#[tokio::test]
async fn replaced_credits_nothing_when_the_supersede_is_older_than_the_save() {
    // Arrange, Act
    let credited = replaced_credits(1500, SECOND_SAVE + 1).await;

    // Assert
    assert!(!credited);
}

#[tokio::test]
async fn replaced_credits_nothing_when_the_recall_is_one_millisecond_after_the_supersede() {
    // Arrange, Act
    let credited = replaced_credits(SECOND_SAVE + 1, SECOND_SAVE).await;

    // Assert
    assert!(!credited);
}

#[tokio::test]
async fn replaced_credits_a_recall_made_at_the_same_millisecond_as_the_supersede() {
    // Arrange, Act
    let credited = replaced_credits(SECOND_SAVE, SECOND_SAVE).await;

    // Assert
    assert!(credited);
}

#[tokio::test]
async fn a_second_verdict_with_the_other_value_leaves_one_row_with_the_later_value() {
    // Arrange
    let (g, _clock) = open().await;
    let a = fact_node(&g, "a").await;
    g.put_ranking_recall(&recall_of("r1", 100, &a, 1))
        .await
        .unwrap();
    g.put_ranking_signal(&verdict(&a, true, 300, &["r1"]))
        .await
        .unwrap();

    // Act
    let credited = g
        .put_ranking_signal(&verdict(&a, false, 400, &["r1"]))
        .await
        .unwrap();

    // Assert
    assert!(credited);
    assert_eq!(
        signals(&g).await,
        vec![("r1".to_owned(), "verdict".to_owned(), Some(0), 400)]
    );
}

#[tokio::test]
async fn pruning_by_age_keeps_the_boundary_and_removes_older_recalls_with_their_signals() {
    // Arrange
    let (g, _clock) = open().await;
    let a = fact_node(&g, "a").await;
    for (id, at) in [("r099", 99), ("r100", 100), ("r101", 101)] {
        g.put_ranking_recall(&recall_of(id, at, &a, 1))
            .await
            .unwrap();
    }
    g.put_ranking_signal(&verdict(&a, true, 300, &["r099"]))
        .await
        .unwrap();
    g.put_ranking_signal(&verdict(&a, true, 300, &["r100"]))
        .await
        .unwrap();

    // Act
    let removed = g.prune_ranking_log(Millis(100), 1000).await.unwrap();

    // Assert
    assert_eq!(removed, 1);
    assert_eq!(recall_ids(&g, EXAMPLES).await, vec!["r100", "r101"]);
    assert_eq!(recall_ids(&g, SIGNALS).await, vec!["r100"]);
}

/// Three recalls of two rows each, at times 1, 2 and 3, `r1` with a signal.
async fn three_recalls_the_oldest_with_a_signal() -> DefaultGraph {
    let (g, _clock) = open().await;
    let a = fact_node(&g, "a").await;
    for (id, at) in [("r1", 1), ("r2", 2), ("r3", 3)] {
        g.put_ranking_recall(&recall_of(id, at, &a, 2))
            .await
            .unwrap();
    }
    g.put_ranking_signal(&verdict(&a, true, 300, &["r1"]))
        .await
        .unwrap();
    g
}

#[tokio::test]
async fn pruning_over_the_row_limit_removes_the_oldest_recall_without_a_signal_first() {
    // Arrange
    let g = three_recalls_the_oldest_with_a_signal().await;

    // Act
    let removed = g.prune_ranking_log(Millis(0), 4).await.unwrap();

    // Assert
    assert_eq!(removed, 2);
    assert_eq!(recall_ids(&g, EXAMPLES).await, vec!["r1", "r3"]);
    assert_eq!(count(&g, EXAMPLES).await, 4, "no recall is left in part");
    assert_eq!(recall_ids(&g, SIGNALS).await, vec!["r1"]);
}

#[tokio::test]
async fn pruning_removes_a_recall_with_a_signal_only_after_those_without() {
    // Arrange
    let g = three_recalls_the_oldest_with_a_signal().await;

    // Act
    let removed = g.prune_ranking_log(Millis(0), 2).await.unwrap();

    // Assert
    assert_eq!(removed, 4);
    assert_eq!(recall_ids(&g, EXAMPLES).await, vec!["r1"]);
    assert_eq!(recall_ids(&g, SIGNALS).await, vec!["r1"]);
}

#[tokio::test]
async fn pruning_a_table_with_exactly_the_row_limit_removes_nothing() {
    // Arrange
    let g = three_recalls_the_oldest_with_a_signal().await;

    // Act
    let removed = g.prune_ranking_log(Millis(0), 6).await.unwrap();

    // Assert
    assert_eq!(removed, 0);
    assert_eq!(count(&g, EXAMPLES).await, 6);
    assert_eq!(count(&g, SIGNALS).await, 1);
}

#[tokio::test]
async fn pruning_recalls_with_equal_times_still_leaves_whole_recalls_within_the_limit() {
    // Arrange
    let (g, _clock) = open().await;
    let a = fact_node(&g, "a").await;
    for id in ["r1", "r2", "r3"] {
        g.put_ranking_recall(&recall_of(id, 50, &a, 2))
            .await
            .unwrap();
    }

    // Act
    let removed = g.prune_ranking_log(Millis(0), 5).await.unwrap();

    // Assert
    assert_eq!(removed, 2);
    assert_eq!(recall_ids(&g, EXAMPLES).await, vec!["r2", "r3"]);
    assert_eq!(count(&g, EXAMPLES).await, 4);
}

#[tokio::test]
async fn a_prune_that_fails_part_way_removes_nothing() {
    // Arrange
    let clock = FixedClock::leak(Millis(1000));
    let g = Graph::<FailingBackend>::open_with_clock(":memory:", GraphConfig::new(DIMS), clock)
        .await
        .unwrap();
    let a = fact_node(&g, "a").await;
    for (id, at) in [("r1", 1), ("r2", 2), ("r3", 3)] {
        g.put_ranking_recall(&recall_of(id, at, &a, 2))
            .await
            .unwrap();
    }
    g.put_ranking_signal(&verdict(&a, true, 300, &["r1"]))
        .await
        .unwrap();
    // The third statement of the prune is the one that removes the signals.
    g.backend.set_fail_on_execute(2);

    // Act
    let outcome = g.prune_ranking_log(Millis(2), 2).await;

    // Assert
    assert!(outcome.is_err());
    assert_eq!(count(&g, EXAMPLES).await, 6);
    assert_eq!(count(&g, SIGNALS).await, 1);
}

#[tokio::test]
async fn counts_report_recalls_rows_and_the_recalls_each_kind_of_signal_reached() {
    // Arrange
    let (g, clock) = open().await;
    let a = fact_node(&g, "a").await;
    let b = fact_node(&g, "b").await;
    let price = fact_node(&g, "price").await;
    g.put_ranking_recall(&recall("r1", 100, vec![row(&a), row(&b)]))
        .await
        .unwrap();
    g.put_ranking_recall(&recall_of("r2", 200, &a, 1))
        .await
        .unwrap();
    g.put_ranking_recall(&recall_of("r3", 300, &a, 3))
        .await
        .unwrap();
    g.put_ranking_recall(&recall_of("r4", 400, &b, 1))
        .await
        .unwrap();
    g.put_ranking_recall(&recall_of("r5", 500, &price, 1))
        .await
        .unwrap();
    // r1 gets two verdicts, r2 a link, r4 a verdict and a link, r5 a replacement.
    for node in [&a, &b] {
        g.put_ranking_signal(&verdict(node, true, 600, &["r1"]))
            .await
            .unwrap();
    }
    g.put_ranking_signal(&signal(&a, SignalSource::Linked, 600, &["r2"]))
        .await
        .unwrap();
    g.put_ranking_signal(&verdict(&b, false, 600, &["r4"]))
        .await
        .unwrap();
    g.put_ranking_signal(&signal(&b, SignalSource::Linked, 600, &["r4"]))
        .await
        .unwrap();
    clock.set(Millis(SECOND_SAVE));
    let newer = g
        .upsert_by(
            NewNode::now("fact", "price", "another price")
                .with_subject("price")
                .with_producer("agent-a"),
        )
        .await
        .unwrap();
    let replaced = SignalSource::Replaced {
        save_started: Millis(SECOND_SAVE),
    };
    g.put_ranking_signal(&signal(&newer, replaced, 2100, &["r5"]))
        .await
        .unwrap();

    // Act
    let counts = g.ranking_log_counts().await.unwrap();

    // Assert
    assert_eq!(
        counts,
        RankingLogCounts {
            recalls: 5,
            rows: 8,
            recalls_with_verdict: 2,
            recalls_with_replaced: 1,
            recalls_with_linked: 2,
            recalls_with_signal: 4,
        }
    );
}

#[tokio::test]
async fn counts_of_an_empty_log_are_zero() {
    // Arrange
    let (g, _clock) = open().await;

    // Act
    let counts = g.ranking_log_counts().await.unwrap();

    // Assert
    assert_eq!(counts, RankingLogCounts::default());
}
