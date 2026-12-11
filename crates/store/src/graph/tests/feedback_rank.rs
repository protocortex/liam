// SPDX-License-Identifier: Apache-2.0
//! Counted verdicts move a hit's fused score: a bounded bonus per lineage, none
//! for a hit only expansion found, and none at all when the weight is zero.

use super::support::Env;
use super::*;
use crate::types::{FeedbackEvent, DEFAULT_FEEDBACK_RANK_WEIGHT};
use crate::DefaultBackend;

const DIMS: usize = 8;
const RRF_K: f64 = 60.0;
const WEIGHT: f64 = DEFAULT_FEEDBACK_RANK_WEIGHT;
const TERM: &str = "feedbackterm";
const PRODUCER: &str = "agent-a";
const OTHER_NET_VALUES: [i64; 4] = [1, 2, 10, 1000];
const FEEDBACK_TABLE: &str = "item_feedback";

async fn open_with_weight(weight: f64) -> DefaultGraph {
    let clock = Arc::new(FixedClock::new(Millis(1000)));
    DefaultGraph::open_with_clock(
        ":memory:",
        GraphConfig::new(DIMS).with_feedback_weight(weight),
        clock,
    )
    .await
    .unwrap()
}

/// Two nodes both matching `TERM`, `a` matching it more often so it ranks first.
async fn two_by_keyword(g: &DefaultGraph) -> (NodeId, NodeId) {
    let a = g
        .insert(
            NewNode::now("fact", "a", format!("{TERM} {TERM} {TERM}"))
                .with_subject("a")
                .with_producer(PRODUCER),
        )
        .await
        .unwrap();
    let b = g
        .insert(
            NewNode::now(
                "fact",
                "b",
                format!("{TERM} plus a good many other words that dilute the match"),
            )
            .with_subject("b")
            .with_producer(PRODUCER),
        )
        .await
        .unwrap();
    (a, b)
}

async fn verdict(g: &DefaultGraph, node: &NodeId, event: &str, producer: &str, correct: bool) {
    let lineage_key = g.lineage_of(node).await.unwrap().expect("a lineage");
    let event = FeedbackEvent {
        event_id: event.to_string(),
        lineage_key,
        producer: producer.to_string(),
        at: Millis(1000),
        correct,
    };
    g.apply_feedback(&event).await.unwrap();
}

async fn explained(g: &DefaultGraph) -> Vec<ExplainedHit> {
    g.query_explained(&Query::text(TERM)).await.unwrap()
}

fn labels(hits: &[ExplainedHit]) -> Vec<&str> {
    hits.iter().map(|h| h.hit.label.as_str()).collect()
}

fn score_of(hits: &[ExplainedHit], label: &str) -> f64 {
    hits.iter()
        .find(|h| h.hit.label == label)
        .expect("the hit")
        .hit
        .score
}

#[test]
fn feedback_bonus_is_zero_at_net_zero() {
    // Arrange
    let net = 0;

    // Act
    let bonus = feedback_bonus(WEIGHT, net, RRF_K);

    // Assert
    assert_eq!(bonus, 0.0);
}

#[test]
fn feedback_bonus_is_symmetric_and_bounded_by_weight_over_rrf_k_plus_one() {
    // Arrange
    let ceiling = WEIGHT / (RRF_K + 1.0);

    for net in OTHER_NET_VALUES {
        // Act
        let up = feedback_bonus(WEIGHT, net, RRF_K);
        let down = feedback_bonus(WEIGHT, -net, RRF_K);

        // Assert
        assert_eq!(up, -down);
        assert!(up > 0.0 && up < ceiling, "net {net} gave {up}");
    }
}

#[test]
fn rank_feedback_clamps_a_score_at_zero() {
    // Arrange
    let mut rrf = HashMap::from([("x".to_string(), 0.0)]);
    let nets = HashMap::from([("x".to_string(), -1)]);

    // Act
    let bonuses = rank_feedback(&mut rrf, &nets, WEIGHT, RRF_K, 0.0);

    // Assert
    assert_eq!(rrf["x"], 0.0);
    assert_eq!(bonuses["x"], 0.0);
}

#[tokio::test]
async fn a_correct_verdict_on_the_second_hit_ranks_it_first() {
    // Arrange
    let g = open_with_weight(WEIGHT).await;
    let (_, b) = two_by_keyword(&g).await;
    assert_eq!(labels(&explained(&g).await), ["a", "b"]);

    // Act
    verdict(&g, &b, "e1", "p1", true).await;
    let hits = explained(&g).await;

    // Assert
    assert_eq!(labels(&hits), ["b", "a"]);
    assert!(hits[0].feedback > 0.0);
    assert_eq!(hits[1].feedback, 0.0);
}

#[tokio::test]
async fn a_wrong_verdict_on_the_first_hit_ranks_it_below_the_second() {
    // Arrange
    let g = open_with_weight(WEIGHT).await;
    let (a, _) = two_by_keyword(&g).await;

    // Act
    verdict(&g, &a, "e1", "p1", false).await;
    let hits = explained(&g).await;

    // Assert
    assert_eq!(labels(&hits), ["b", "a"]);
    assert!(hits[1].feedback < 0.0);
}

#[tokio::test]
async fn weight_zero_scores_identically_with_or_without_verdicts() {
    // Arrange
    let g = open_with_weight(0.0).await;
    let (a, b) = two_by_keyword(&g).await;
    let before = explained(&g).await;

    // Act
    verdict(&g, &a, "e1", "p1", false).await;
    verdict(&g, &b, "e2", "p1", true).await;
    let after = explained(&g).await;

    // Assert
    assert_eq!(labels(&after), labels(&before));
    for label in ["a", "b"] {
        assert_eq!(score_of(&after, label), score_of(&before, label));
    }
    assert!(after.iter().all(|h| h.feedback == 0.0));
}

#[tokio::test]
async fn a_second_same_day_verdict_from_one_producer_adds_nothing() {
    // Arrange
    let g = open_with_weight(WEIGHT).await;
    let (_, b) = two_by_keyword(&g).await;
    let before = score_of(&explained(&g).await, "b");
    verdict(&g, &b, "e1", "p1", true).await;
    let once = score_of(&explained(&g).await, "b");

    // Act
    verdict(&g, &b, "e2", "p1", true).await;
    let twice = score_of(&explained(&g).await, "b");

    // Assert
    assert!(once > before);
    assert_eq!(once, twice);
}

#[tokio::test]
async fn wrong_verdicts_never_sink_a_direct_hit_below_an_expansion_only_neighbour() {
    // Arrange
    let clock = Arc::new(FixedClock::new(Millis(1000)));
    let g = DefaultGraph::open_with_clock(
        ":memory:",
        GraphConfig::new(DIMS)
            .with_rrf_k(10.0)
            .with_feedback_weight(1.0),
        clock,
    )
    .await
    .unwrap();
    let (a, b) = two_by_keyword(&g).await;
    let neighbour = g
        .insert(
            NewNode::now("fact", "neighbour", "unrelated words only")
                .with_subject("neighbour")
                .with_producer(PRODUCER),
        )
        .await
        .unwrap();
    g.link(NewEdge::new(&a, &neighbour, relation::MENTIONS))
        .await
        .unwrap();

    // Act
    for (i, producer) in ["p1", "p2", "p3", "p4"].into_iter().enumerate() {
        verdict(&g, &b, &format!("e{i}"), producer, false).await;
    }
    let hits = explained(&g).await;

    // Assert
    assert_eq!(labels(&hits), ["a", "b", "neighbour"]);
    assert!(score_of(&hits, "b") > score_of(&hits, "neighbour"));
}

#[tokio::test]
async fn an_expansion_only_hit_gets_no_bonus() {
    // Arrange
    let g = open_with_weight(WEIGHT).await;
    let (a, _) = two_by_keyword(&g).await;
    let neighbour = g
        .insert(
            NewNode::now("fact", "neighbour", "unrelated words only")
                .with_subject("neighbour")
                .with_producer(PRODUCER),
        )
        .await
        .unwrap();
    g.link(NewEdge::new(&a, &neighbour, relation::MENTIONS))
        .await
        .unwrap();
    let before = score_of(&explained(&g).await, "neighbour");

    // Act
    verdict(&g, &neighbour, "e1", "p1", true).await;
    let hits = explained(&g).await;

    // Assert
    let found = hits.iter().find(|h| h.hit.label == "neighbour").unwrap();
    assert!(found.expanded);
    assert_eq!(found.feedback, 0.0);
    assert_eq!(found.hit.score, before);
}

#[tokio::test]
async fn a_superseding_version_keeps_its_lineages_bonus() {
    // Arrange
    let g = open_with_weight(WEIGHT).await;
    let (_, b) = two_by_keyword(&g).await;
    verdict(&g, &b, "e1", "p1", true).await;
    let replacement = NewNode::now(
        "fact",
        "b",
        format!("{TERM} plus a good many other words that dilute the match"),
    )
    .with_subject("b")
    .with_producer(PRODUCER);

    // Act
    g.supersede(&b, replacement).await.unwrap();
    let hits = explained(&g).await;

    // Assert
    assert_eq!(labels(&hits), ["b", "a"]);
    assert!(hits[0].feedback > 0.0);
}

#[tokio::test]
async fn the_feedback_query_runs_only_when_the_weight_is_above_zero() {
    let _guard = TEST_LOCK.lock().await;
    for (weight, expected) in [(0.0, 0), (WEIGHT, 1)] {
        // Arrange
        let clock = Arc::new(FixedClock::new(Millis(1000)));
        let g: Graph<Interposing> = Graph::open_with_clock(
            ":memory:",
            GraphConfig::new(DIMS).with_feedback_weight(weight),
            clock,
        )
        .await
        .unwrap();
        g.insert(NewNode::now("fact", "a", TERM)).await.unwrap();
        *QUERY_MATCH_COUNT.lock().unwrap() = (FEEDBACK_TABLE.to_string(), 0);

        // Act
        g.query(&Query::text(TERM)).await.unwrap();

        // Assert
        let runs = QUERY_MATCH_COUNT.lock().unwrap().1;
        assert_eq!(runs, expected, "weight {weight}");
    }
}

#[tokio::test]
async fn the_bonus_is_unchanged_after_a_rebuild_from_the_log() {
    // Arrange
    let env = Env::new();
    let clock = Arc::new(FixedClock::new(Millis(1000)));
    let (g, log) = env.open::<DefaultBackend>("live.db", clock).await;
    let (_, b) = two_by_keyword(&g).await;
    let lineage = g.lineage_of(&b).await.unwrap().expect("a lineage");
    g.put_feedback_logged(&lineage, PRODUCER, true)
        .await
        .unwrap();
    let live = g.query_explained(&Query::text(TERM)).await.unwrap();

    // Act
    let (rebuilt, _) = g.rebuild_from_log(log, RebuildMode::Replace).await.unwrap();
    let after = rebuilt.query_explained(&Query::text(TERM)).await.unwrap();

    // Assert
    assert_eq!(labels(&live), ["b", "a"]);
    assert_eq!(labels(&after), labels(&live));
    for label in ["a", "b"] {
        assert_eq!(score_of(&after, label), score_of(&live, label));
    }
}
