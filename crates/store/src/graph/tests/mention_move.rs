// SPDX-License-Identifier: Apache-2.0
//! Superseding an entity page moves its live `mentions` edges to the new page,
//! from the `supersedes` record alone.

use super::log_write::dump_rows;
use super::support::{count, fact, Env};
use super::*;
use crate::types::{relation, EpisodeEdge, EpisodeRef};
use crate::DefaultBackend;

const RUN: &str = "7";
const RUN_SOURCE: &str = "consolidation:7";

fn clock() -> Arc<FixedClock> {
    Arc::new(FixedClock::new(Millis(1000)))
}

fn page(producer: &str) -> NewNode {
    NewNode::entity("person", "Kim").with_producer(producer)
}

/// A client page that mentions two notes.
async fn mentioning_page(g: &DefaultGraph) -> (NodeId, Vec<NodeId>) {
    let entity = g.upsert_by(page("client")).await.unwrap();
    let mut notes = Vec::new();
    for text in ["likes tea", "lives in Lisbon"] {
        let note = g.insert(fact(text)).await.unwrap();
        g.relate(&entity, &note, relation::MENTIONS).await.unwrap();
        notes.push(note);
    }
    (entity, notes)
}

/// Declares the entity again, as an episode does, and returns the new page.
async fn redeclare(g: &DefaultGraph) -> NodeId {
    let written = g.ingest_episode(vec![page("client")], Vec::new()).await;
    written.unwrap().node_ids.remove(0)
}

/// `(src, dst)` of every live `mentions` edge, sorted.
async fn live_mentions(g: &DefaultGraph) -> Vec<(String, String)> {
    g.backend
        .query(
            "SELECT src, dst FROM edges WHERE type = ?1 AND tx_to = ?2 ORDER BY src, dst",
            &[relation::MENTIONS.into(), FOREVER.into()],
        )
        .await
        .unwrap()
        .iter()
        .map(|row| (row.get_string(0).unwrap(), row.get_string(1).unwrap()))
        .collect()
}

fn pairs(src: &NodeId, dsts: &[NodeId]) -> Vec<(String, String)> {
    let mut pairs: Vec<_> = dsts
        .iter()
        .map(|dst| (src.as_str().to_string(), dst.as_str().to_string()))
        .collect();
    pairs.sort();
    pairs
}

#[tokio::test]
async fn redeclaring_an_entity_keeps_the_live_mention_edges_constant() {
    // Arrange
    let env = Env::new();
    let (g, _log) = env.open::<DefaultBackend>("live.db", clock()).await;
    let (_, notes) = mentioning_page(&g).await;

    // Act
    let mut newest = None;
    for _ in 0..3 {
        newest = Some(redeclare(&g).await);
        g.repair_superseded_mentions().await.unwrap();
    }

    // Assert
    assert_eq!(live_mentions(&g).await, pairs(&newest.unwrap(), &notes));
}

#[tokio::test]
async fn a_redeclare_logs_no_record_per_mention() {
    // Arrange
    let env = Env::new();
    let (g, _log) = env.open::<DefaultBackend>("live.db", clock()).await;
    mentioning_page(&g).await;
    let before = env.records().await.len();

    // Act
    redeclare(&g).await;
    g.repair_superseded_mentions().await.unwrap();

    // Assert
    assert_eq!(env.records().await.len(), before + 1);
}

#[tokio::test]
async fn replay_and_rebuild_reproduce_the_moved_mentions() {
    // Arrange
    let env = Env::new();
    let live_rows = {
        let (live, _log) = env.open::<DefaultBackend>("live.db", clock()).await;
        mentioning_page(&live).await;
        redeclare(&live).await;
        redeclare(&live).await;
        dump_rows(&live).await
    };

    // Act
    let replayed_rows = {
        let (replayed, _log) = env.open::<DefaultBackend>("replayed.db", clock()).await;
        replayed.catch_up().await.unwrap();
        dump_rows(&replayed).await
    };
    let (empty, log) = env.open::<DefaultBackend>("rebuilt.db", clock()).await;
    let (rebuilt, _) = empty
        .rebuild_from_log(log, RebuildMode::RequireEmpty)
        .await
        .unwrap();

    // Assert
    assert_eq!(replayed_rows, live_rows);
    assert_eq!(dump_rows(&rebuilt).await, live_rows);
}

#[tokio::test]
async fn an_episode_may_link_a_memory_the_redeclared_entity_already_mentioned() {
    // Arrange
    let env = Env::new();
    let (g, _log) = env.open::<DefaultBackend>("live.db", clock()).await;
    let (_, notes) = mentioning_page(&g).await;
    let edges = [EpisodeEdge {
        from: EpisodeRef::New(0),
        to: EpisodeRef::Existing(notes[0].clone()),
        kind: relation::MENTIONS.to_string(),
        attributes: serde_json::json!({}),
    }];

    // Act
    let written = g
        .ingest_episode(vec![page("client")], edges.to_vec())
        .await
        .unwrap();

    // Assert
    assert_eq!(live_mentions(&g).await, pairs(&written.node_ids[0], &notes));
}

#[tokio::test]
async fn rolling_back_a_runs_page_leaves_the_mentions_on_the_clients_page() {
    // Arrange
    let env = Env::new();
    let (entity, notes) = {
        let (live, _log) = env.open::<DefaultBackend>("live.db", clock()).await;
        let written = mentioning_page(&live).await;
        live.upsert_by(page(RUN_SOURCE)).await.unwrap();
        live.mark_run_rolled_back(RUN).await.unwrap();
        written
    };
    let (replayed, _log) = env.open::<DefaultBackend>("replayed.db", clock()).await;

    // Act
    replayed.catch_up().await.unwrap();

    // Assert
    assert_eq!(live_mentions(&replayed).await, pairs(&entity, &notes));
}

#[tokio::test]
async fn a_client_redeclare_after_a_rolled_back_one_still_takes_the_mentions() {
    // Arrange
    let env = Env::new();
    let (newest, notes) = {
        let (live, _log) = env.open::<DefaultBackend>("live.db", clock()).await;
        let (_, notes) = mentioning_page(&live).await;
        live.upsert_by(page(RUN_SOURCE)).await.unwrap();
        let newest = live.upsert_by(page("client")).await.unwrap();
        live.mark_run_rolled_back(RUN).await.unwrap();
        (newest, notes)
    };
    let (empty, log) = env.open::<DefaultBackend>("rebuilt.db", clock()).await;

    // Act
    let (rebuilt, _) = empty
        .rebuild_from_log(log, RebuildMode::RequireEmpty)
        .await
        .unwrap();

    // Assert
    assert_eq!(live_mentions(&rebuilt).await, pairs(&newest, &notes));
    assert_eq!(count(&rebuilt, "nodes").await, 4);
}
