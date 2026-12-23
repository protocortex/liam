// SPDX-License-Identifier: Apache-2.0
//! The `RunRolledBack` marker: once appended, a replay skips every write of the
//! run whatever its payload, and leaves other runs and client writes alone. Each
//! test uses a real WAL and database file in its own temp directory.

use super::fact_log::replica;
use super::support::{capture_logs, captured_logs, count, fact, fact_at, Env};
use super::*;
use crate::types::relation;
use crate::DefaultBackend;

const RUN: &str = "7";
const RUN_SOURCE: &str = "consolidation:7";
const LONGER_RUN_SOURCE: &str = "consolidation:70";

fn clock() -> Arc<FixedClock> {
    Arc::new(FixedClock::new(Millis(1000)))
}

async fn contents(g: &DefaultGraph) -> Vec<String> {
    g.backend
        .query("SELECT content FROM nodes ORDER BY content", &[])
        .await
        .unwrap()
        .iter()
        .map(|row| row.get_string(0).unwrap())
        .collect()
}

#[tokio::test]
async fn a_replay_skips_the_nodes_and_edges_of_a_marked_run_only() {
    // Arrange
    let env = Env::new();
    {
        let (live, _log) = env.open::<DefaultBackend>("live.db", clock()).await;
        let client = live.insert(fact("client note")).await.unwrap();
        let run_node = live
            .insert(fact("run note").with_producer(RUN_SOURCE))
            .await
            .unwrap();
        let other_run_node = live
            .insert(fact("longer run note").with_producer(LONGER_RUN_SOURCE))
            .await
            .unwrap();
        live.relate_from(&run_node, &client, "near_duplicate_of", RUN_SOURCE)
            .await
            .unwrap();
        live.relate_from(
            &other_run_node,
            &client,
            "near_duplicate_of",
            LONGER_RUN_SOURCE,
        )
        .await
        .unwrap();
        live.mark_run_rolled_back(RUN).await.unwrap();
    }
    let (replayed, _log) = env.open::<DefaultBackend>("replayed.db", clock()).await;

    // Act
    replayed.catch_up().await.unwrap();

    // Assert
    assert_eq!(
        contents(&replayed).await,
        ["client note", "longer run note"]
    );
    assert_eq!(count(&replayed, "edges").await, 1);
}

#[tokio::test]
async fn a_write_after_the_marker_still_lands() {
    // Arrange
    let env = Env::new();
    let (live, _log) = env.open::<DefaultBackend>("live.db", clock()).await;
    live.mark_run_rolled_back(RUN).await.unwrap();

    // Act
    let written = live.insert(fact("after the marker")).await;

    // Assert
    assert!(written.is_ok());
    assert_eq!(count(&live, "nodes").await, 1);
}

#[tokio::test]
async fn marking_without_an_event_log_is_refused() {
    // Arrange
    let g = DefaultGraph::open(":memory:", GraphConfig::new(8))
        .await
        .unwrap();

    // Act
    let result = g.mark_run_rolled_back(RUN).await;

    // Assert
    assert!(matches!(result, Err(Error::NoEventLog)));
}

#[tokio::test]
async fn a_sweep_stamped_with_a_run_is_cancelled_by_its_marker() {
    // Arrange
    let env = Env::new();
    {
        let (live, _log) = env.open::<DefaultBackend>("live.db", clock()).await;
        live.insert(fact_at("old note")).await.unwrap();
        let policy = RetentionPolicy::keep("fact", Millis(1)).without_reclaim();
        let report = live.gc_from(&policy, RUN_SOURCE).await.unwrap();
        assert_eq!(report.nodes_removed, 1);
        live.mark_run_rolled_back(RUN).await.unwrap();
    }
    let (replayed, _log) = env.open::<DefaultBackend>("replayed.db", clock()).await;

    // Act
    replayed.catch_up().await.unwrap();

    // Assert
    assert_eq!(contents(&replayed).await, ["old note"]);
}

#[tokio::test]
async fn a_supersession_by_a_marked_run_is_cancelled_with_its_closing_edge() {
    // Arrange
    let env = Env::new();
    {
        let (live, _log) = env.open::<DefaultBackend>("live.db", clock()).await;
        live.upsert_by(NewNode::entity("person", "Kim").with_producer("client"))
            .await
            .unwrap();
        let mut renewed = NewNode::entity("person", "Kim").with_producer(RUN_SOURCE);
        renewed.content = "written by the run".to_owned();
        live.upsert_by(renewed).await.unwrap();
        live.mark_run_rolled_back(RUN).await.unwrap();
    }
    let (replayed, _log) = env.open::<DefaultBackend>("replayed.db", clock()).await;

    // Act
    replayed.catch_up().await.unwrap();

    // Assert: the original entity is open again and nothing of the run is left.
    let live: Vec<(String, i64)> = replayed
        .backend
        .query("SELECT content, tx_to FROM nodes", &[])
        .await
        .unwrap()
        .iter()
        .map(|row| (row.get_string(0).unwrap(), row.get_i64(1).unwrap()))
        .collect();
    assert_eq!(live, [(String::new(), FOREVER.0)]);
    assert_eq!(count(&replayed, "edges").await, 0);
}

#[tokio::test]
async fn a_repair_stamped_with_a_run_is_cancelled_by_its_marker() {
    // Arrange: a client supersedes an entity that a fact mentions.
    let env = Env::new();
    let before = {
        let (live, _log) = env.open::<DefaultBackend>("live.db", clock()).await;
        let entity = live
            .upsert_by(NewNode::entity("person", "Kim").with_producer("client"))
            .await
            .unwrap();
        let note = live.insert(fact("Kim likes tea")).await.unwrap();
        live.relate(&note, &entity, relation::MENTIONS)
            .await
            .unwrap();
        let mut renewed = NewNode::entity("person", "Kim").with_producer("client");
        renewed.content = "renewed".to_owned();
        live.upsert_by(renewed).await.unwrap();
        let before = count(&live, "edges").await;
        let repaired = live
            .repair_superseded_mentions_from(RUN_SOURCE)
            .await
            .unwrap();
        assert_eq!(repaired, 1);
        assert_eq!(count(&live, "edges").await, before + 1);
        live.mark_run_rolled_back(RUN).await.unwrap();
        before
    };
    let (replayed, _log) = env.open::<DefaultBackend>("replayed.db", clock()).await;

    // Act
    replayed.catch_up().await.unwrap();

    // Assert
    assert_eq!(count(&replayed, "edges").await, before);
}

/// A page of one entity. The run's version differs in producer and attributes,
/// since a page is replaced by a page whatever the producer.
fn page(producer: &str) -> NewNode {
    NewNode::entity("person", "Kim")
        .with_producer(producer)
        .with_attributes(serde_json::json!({ "by": producer }))
}

/// Rebuilds a fresh store from the log, which also checks its rows against what
/// the log says should be live.
async fn rebuild_fresh(env: &Env) -> (DefaultGraph, RebuildReport) {
    let (graph, log) = env.open::<DefaultBackend>("rebuilt.db", clock()).await;
    graph
        .rebuild_from_log(log, RebuildMode::RequireEmpty)
        .await
        .unwrap()
}

/// Every node with whether it is still open, ordered by id.
async fn versions(g: &DefaultGraph) -> Vec<(String, bool)> {
    g.backend
        .query("SELECT id, tx_to FROM nodes ORDER BY id", &[])
        .await
        .unwrap()
        .iter()
        .map(|row| {
            (
                row.get_string(0).unwrap(),
                row.get_i64(1).unwrap() == FOREVER.0,
            )
        })
        .collect()
}

async fn edges(g: &DefaultGraph) -> Vec<(String, String, String)> {
    g.backend
        .query(
            "SELECT src, type, dst FROM edges ORDER BY type, src, dst",
            &[],
        )
        .await
        .unwrap()
        .iter()
        .map(|row| {
            (
                row.get_string(0).unwrap(),
                row.get_string(1).unwrap(),
                row.get_string(2).unwrap(),
            )
        })
        .collect()
}

fn edge(src: &NodeId, kind: &str, dst: &NodeId) -> (String, String, String) {
    (
        src.as_str().to_owned(),
        kind.to_owned(),
        dst.as_str().to_owned(),
    )
}

fn version(id: &NodeId, open: bool) -> (String, bool) {
    (id.as_str().to_owned(), open)
}

#[tokio::test]
async fn a_client_redeclaration_of_a_run_page_closes_what_the_run_had_closed() {
    // Arrange
    let env = Env::new();
    let (original, episode) = {
        let (live, _log) = env.open::<DefaultBackend>("live.db", clock()).await;
        let original = live.upsert_by(page("client")).await.unwrap();
        live.upsert_by(page(RUN_SOURCE)).await.unwrap();
        let mentions = EpisodeEdge {
            from: EpisodeRef::New(0),
            to: EpisodeRef::New(1),
            kind: relation::MENTIONS.to_owned(),
            attributes: serde_json::json!({}),
        };
        let episode = live
            .ingest_episode(vec![fact("Kim likes tea"), page("client")], vec![mentions])
            .await
            .unwrap();
        live.mark_run_rolled_back(RUN).await.unwrap();
        (original, episode)
    };
    let (note, renewed) = (&episode.node_ids[0], &episode.node_ids[1]);

    // Act
    let (rebuilt, report) = rebuild_fresh(&env).await;

    // Assert
    assert_eq!(report.replayed.quarantined, 0);
    let mut expected = [
        version(&original, false),
        version(note, true),
        version(renewed, true),
    ];
    expected.sort();
    assert_eq!(versions(&rebuilt).await, expected);
    assert_eq!(
        edges(&rebuilt).await,
        [
            edge(note, relation::MENTIONS, renewed),
            edge(renewed, relation::SUPERSEDES, &original)
        ]
    );
}

#[tokio::test]
async fn a_client_redeclaration_of_a_page_the_run_created_keeps_the_new_page() {
    // Arrange
    let env = Env::new();
    let renewed = {
        let (live, _log) = env.open::<DefaultBackend>("live.db", clock()).await;
        live.upsert_by(page(RUN_SOURCE)).await.unwrap();
        let renewed = live.upsert_by(page("client")).await.unwrap();
        live.mark_run_rolled_back(RUN).await.unwrap();
        renewed
    };

    // Act
    let (rebuilt, report) = rebuild_fresh(&env).await;

    // Assert
    assert_eq!(report.replayed.quarantined, 0);
    assert_eq!(versions(&rebuilt).await, [version(&renewed, true)]);
    assert_eq!(edges(&rebuilt).await, []);
}

#[tokio::test]
async fn a_client_relation_to_a_run_page_moves_to_the_version_it_replaced() {
    // Arrange
    let env = Env::new();
    let (original, note) = {
        let (live, _log) = env.open::<DefaultBackend>("live.db", clock()).await;
        let original = live.upsert_by(page("client")).await.unwrap();
        let rewritten = live.upsert_by(page(RUN_SOURCE)).await.unwrap();
        let note = live.insert(fact("Kim likes tea")).await.unwrap();
        live.relate(&note, &rewritten, relation::MENTIONS)
            .await
            .unwrap();
        live.mark_run_rolled_back(RUN).await.unwrap();
        (original, note)
    };

    // Act
    let (rebuilt, report) = rebuild_fresh(&env).await;

    // Assert
    assert_eq!(report.replayed.quarantined, 0);
    assert_eq!(
        edges(&rebuilt).await,
        [edge(&note, relation::MENTIONS, &original)]
    );
}

#[tokio::test]
async fn a_moved_relation_the_store_already_holds_is_not_written_twice() {
    // Arrange
    let env = Env::new();
    let (original, note) = {
        let (live, _log) = env.open::<DefaultBackend>("live.db", clock()).await;
        let original = live.upsert_by(page("client")).await.unwrap();
        let note = live.insert(fact("Kim likes tea")).await.unwrap();
        live.relate(&note, &original, relation::MENTIONS)
            .await
            .unwrap();
        let rewritten = live.upsert_by(page(RUN_SOURCE)).await.unwrap();
        live.relate(&note, &rewritten, relation::MENTIONS)
            .await
            .unwrap();
        live.mark_run_rolled_back(RUN).await.unwrap();
        (original, note)
    };

    // Act
    let (rebuilt, report) = rebuild_fresh(&env).await;

    // Assert
    assert_eq!(report.replayed.quarantined, 0);
    assert_eq!(
        edges(&rebuilt).await,
        [edge(&note, relation::MENTIONS, &original)]
    );
}

#[tokio::test]
async fn a_client_relation_to_a_node_only_the_run_made_is_dropped_without_quarantine() {
    // Arrange
    let env = Env::new();
    {
        let (live, _log) = env.open::<DefaultBackend>("live.db", clock()).await;
        let made = live
            .insert(fact("run note").with_producer(RUN_SOURCE))
            .await
            .unwrap();
        let note = live.insert(fact("client note")).await.unwrap();
        live.relate(&note, &made, relation::MENTIONS).await.unwrap();
        live.mark_run_rolled_back(RUN).await.unwrap();
    }

    // Act
    let (rebuilt, report) = rebuild_fresh(&env).await;

    // Assert
    assert_eq!(report.replayed.quarantined, 0);
    assert_eq!(contents(&rebuilt).await, ["client note"]);
    assert_eq!(edges(&rebuilt).await, []);
}

#[tokio::test]
async fn a_replay_resumed_after_a_skipped_run_write_still_moves_the_client_write() {
    // Arrange: the replay dies on the client note, after the run write.
    let env = Env::new();
    let (original, note) = {
        let (live, _log) = env.open::<DefaultBackend>("live.db", clock()).await;
        let original = live.upsert_by(page("client")).await.unwrap();
        let rewritten = live.upsert_by(page(RUN_SOURCE)).await.unwrap();
        let note = live.insert(fact("Kim likes tea")).await.unwrap();
        live.relate(&note, &rewritten, relation::MENTIONS)
            .await
            .unwrap();
        live.mark_run_rolled_back(RUN).await.unwrap();
        (original, note)
    };
    let (resumed, _log) = env.open::<FailingBackend>("resumed.db", clock()).await;
    resumed.backend.set_fail_on_row(Some(note.as_str()));
    resumed.catch_up().await.unwrap_err();
    resumed.backend.set_fail_on_row(None);

    // Act
    let report = resumed.catch_up().await.unwrap();

    // Assert
    assert_eq!(report.quarantined, 0);
    let edge_count = resumed
        .backend
        .query(
            "SELECT 1 FROM edges WHERE src = ?1 AND dst = ?2",
            &[note.as_str().into(), original.as_str().into()],
        )
        .await
        .unwrap()
        .len();
    assert_eq!(edge_count, 1);
}

#[tokio::test]
async fn a_replay_resumed_on_the_unrestored_store_applies_a_client_page_as_logged() {
    // Arrange: the store holds the run's page and dies before it applies the
    // client's page, which the log has after the marker.
    let env = Env::new();
    let (live, log) = env.open::<DefaultBackend>("live.db", clock()).await;
    let original = live.upsert_by(page("client")).await.unwrap();
    let rewritten = live.upsert_by(page(RUN_SOURCE)).await.unwrap();
    let unrestored = replica(&env, &log, "unrestored.db").await;
    unrestored.catch_up().await.unwrap();
    live.mark_run_rolled_back(RUN).await.unwrap();
    let renewed = live.upsert_by(page("client")).await.unwrap();
    drop((live, log));

    // Act
    let report = unrestored.catch_up().await.unwrap();

    // Assert
    assert_eq!(report.quarantined, 0);
    let mut expected = [
        version(&original, false),
        version(&rewritten, false),
        version(&renewed, true),
    ];
    expected.sort();
    assert_eq!(versions(&unrestored).await, expected);
    drop(unrestored);
    let (rebuilt, report) = rebuild_fresh(&env).await;
    assert_eq!(report.replayed.quarantined, 0);
    let mut expected = [version(&original, false), version(&renewed, true)];
    expected.sort();
    assert_eq!(versions(&rebuilt).await, expected);
}

#[tokio::test]
async fn a_client_relation_the_run_had_written_first_survives_the_rollback() {
    // Arrange
    let env = Env::new();
    let (original, note) = {
        let (live, _log) = env.open::<DefaultBackend>("live.db", clock()).await;
        let original = live.upsert_by(page("client")).await.unwrap();
        let note = live.insert(fact("Kim likes tea")).await.unwrap();
        live.relate_from(&note, &original, relation::MENTIONS, RUN_SOURCE)
            .await
            .unwrap();
        live.relate(&note, &original, relation::MENTIONS)
            .await
            .unwrap();
        live.mark_run_rolled_back(RUN).await.unwrap();
        (original, note)
    };

    // Act
    let (rebuilt, report) = rebuild_fresh(&env).await;
    let restored = edges(&rebuilt).await;
    let again = rebuilt.relate(&note, &original, relation::MENTIONS).await;

    // Assert
    assert_eq!(report.replayed.quarantined, 0);
    assert_eq!(restored, [edge(&note, relation::MENTIONS, &original)]);
    assert!(again.is_ok(), "the restored link is indexed: {again:?}");
}

#[tokio::test]
async fn a_client_relation_duplicating_a_run_link_to_a_run_page_moves() {
    // Arrange
    let env = Env::new();
    let (original, note) = {
        let (live, _log) = env.open::<DefaultBackend>("live.db", clock()).await;
        let original = live.upsert_by(page("client")).await.unwrap();
        let rewritten = live.upsert_by(page(RUN_SOURCE)).await.unwrap();
        let note = live.insert(fact("Kim likes tea")).await.unwrap();
        live.relate_from(&note, &rewritten, relation::MENTIONS, RUN_SOURCE)
            .await
            .unwrap();
        live.relate(&note, &rewritten, relation::MENTIONS)
            .await
            .unwrap();
        live.mark_run_rolled_back(RUN).await.unwrap();
        (original, note)
    };

    // Act
    let (rebuilt, report) = rebuild_fresh(&env).await;

    // Assert
    assert_eq!(report.replayed.quarantined, 0);
    assert_eq!(
        edges(&rebuilt).await,
        [edge(&note, relation::MENTIONS, &original)]
    );
}

#[tokio::test]
async fn a_moved_link_lost_to_one_with_other_attributes_is_warned_about() {
    // Arrange
    capture_logs();
    let env = Env::new();
    {
        let (live, _log) = env.open::<DefaultBackend>("live.db", clock()).await;
        let original = live.upsert_by(page("client")).await.unwrap();
        let note = live.insert(fact("Kim likes tea")).await.unwrap();
        live.relate(&note, &original, relation::MENTIONS)
            .await
            .unwrap();
        let rewritten = live.upsert_by(page(RUN_SOURCE)).await.unwrap();
        live.link(NewEdge {
            src: note,
            dst: rewritten,
            kind: relation::MENTIONS.to_owned(),
            attributes: serde_json::json!({ "note": "secret" }),
        })
        .await
        .unwrap();
        live.mark_run_rolled_back(RUN).await.unwrap();
    }

    // Act
    let (rebuilt, _report) = rebuild_fresh(&env).await;

    // Assert
    assert_eq!(count(&rebuilt, "edges").await, 1);
    let logs = captured_logs();
    assert!(logs.contains("moved link left out"), "{logs}");
    assert!(!logs.contains("secret"), "{logs}");
}

#[tokio::test]
async fn a_client_write_on_a_run_page_that_replaced_several_pages_keeps_them_all() {
    // Arrange: two open pages for one entity, which the run's page closes.
    let env = Env::new();
    let (first, second, note, renewed) = {
        let (live, _log) = env.open::<DefaultBackend>("live.db", clock()).await;
        let first = live.insert(page("client")).await.unwrap();
        let second = live.insert(page("other")).await.unwrap();
        let rewritten = live.upsert_by(page(RUN_SOURCE)).await.unwrap();
        let note = live.insert(fact("Kim likes tea")).await.unwrap();
        live.relate(&note, &rewritten, relation::MENTIONS)
            .await
            .unwrap();
        let renewed = live.upsert_by(page("later")).await.unwrap();
        live.mark_run_rolled_back(RUN).await.unwrap();
        (first, second, note, renewed)
    };

    // Act
    let (rebuilt, report) = rebuild_fresh(&env).await;

    // Assert
    assert_eq!(report.replayed.quarantined, 0);
    let mut expected = [
        version(&first, false),
        version(&second, false),
        version(&note, true),
        version(&renewed, true),
    ];
    expected.sort();
    assert_eq!(versions(&rebuilt).await, expected);
    let mentions: Vec<_> = edges(&rebuilt)
        .await
        .into_iter()
        .filter(|(_, kind, _)| kind == relation::MENTIONS)
        .collect();
    assert_eq!(mentions.len(), 1);
    assert!(
        mentions[0].2 == first.as_str() || mentions[0].2 == second.as_str(),
        "{mentions:?}"
    );
}

#[tokio::test]
async fn a_client_link_starting_at_a_run_page_moves_to_the_version_it_replaced() {
    // Arrange
    let env = Env::new();
    let (original, note) = {
        let (live, _log) = env.open::<DefaultBackend>("live.db", clock()).await;
        let original = live.upsert_by(page("client")).await.unwrap();
        let rewritten = live.upsert_by(page(RUN_SOURCE)).await.unwrap();
        let note = live.insert(fact("Kim likes tea")).await.unwrap();
        live.relate(&rewritten, &note, "about").await.unwrap();
        live.mark_run_rolled_back(RUN).await.unwrap();
        (original, note)
    };

    // Act
    let (rebuilt, report) = rebuild_fresh(&env).await;

    // Assert
    assert_eq!(report.replayed.quarantined, 0);
    assert_eq!(edges(&rebuilt).await, [edge(&original, "about", &note)]);
}

#[tokio::test]
async fn a_client_relation_to_the_last_of_two_chained_run_pages_reaches_the_original() {
    // Arrange
    let env = Env::new();
    let (original, note) = {
        let (live, _log) = env.open::<DefaultBackend>("live.db", clock()).await;
        let original = live.upsert_by(page("client")).await.unwrap();
        live.upsert_by(page(RUN_SOURCE)).await.unwrap();
        let second = live
            .upsert_by(page(RUN_SOURCE).with_attributes(serde_json::json!({ "pass": 2 })))
            .await
            .unwrap();
        let note = live.insert(fact("Kim likes tea")).await.unwrap();
        live.relate(&note, &second, relation::MENTIONS)
            .await
            .unwrap();
        live.mark_run_rolled_back(RUN).await.unwrap();
        (original, note)
    };

    // Act
    let (rebuilt, report) = rebuild_fresh(&env).await;

    // Assert
    assert_eq!(report.replayed.quarantined, 0);
    let mut expected = [version(&original, true), version(&note, true)];
    expected.sort();
    assert_eq!(versions(&rebuilt).await, expected);
    assert_eq!(
        edges(&rebuilt).await,
        [edge(&note, relation::MENTIONS, &original)]
    );
}

const BASE_VERSIONS: usize = 500;
const MAX_LOOKUP_GROWTH_RATIO: f64 = 2.5;

/// Builds one subject with `versions` versions and returns how many chain
/// steps one repair pass queried.
async fn lookups_to_repair_chain_of(versions: usize) -> usize {
    let g = DefaultGraph::open(":memory:", GraphConfig::new(8))
        .await
        .unwrap();
    for version in 0..versions {
        let mut node = NewNode::entity("person", "Kim").with_producer("client");
        node.content = format!("version {version}");
        g.upsert_by(node).await.unwrap();
    }
    TERMINAL_LOOKUPS.with(|n| n.set(0));
    g.repair_superseded_mentions().await.unwrap();
    TERMINAL_LOOKUPS.with(std::cell::Cell::get)
}

#[tokio::test]
async fn repairing_a_long_supersession_chain_grows_linearly() {
    // Arrange
    let at_n = lookups_to_repair_chain_of(BASE_VERSIONS).await;

    // Act
    let at_2n = lookups_to_repair_chain_of(2 * BASE_VERSIONS).await;

    // Assert
    #[allow(clippy::cast_precision_loss)]
    let ratio = at_2n as f64 / at_n as f64;
    assert!(
        ratio < MAX_LOOKUP_GROWTH_RATIO,
        "lookups grew {ratio:.2}x ({at_n} -> {at_2n}) when versions doubled"
    );
}

#[tokio::test]
async fn a_cached_terminal_superseded_mid_run_is_not_reused() {
    // Arrange
    let g = DefaultGraph::open(":memory:", GraphConfig::new(8))
        .await
        .unwrap();
    let v1 = g.insert(fact("v1")).await.unwrap();
    let v2 = g.supersede(&v1, fact("v2")).await.unwrap();
    let mut memo = HashMap::from([(v1.clone(), v2.clone())]);
    let v3 = g.supersede(&v2, fact("v3")).await.unwrap();

    // Act
    let terminal = g.terminal_supersession(&v1, &mut memo).await.unwrap();

    // Assert
    assert_eq!(terminal, v3);
    assert_eq!(memo.get(&v1), Some(&v3));
    assert_eq!(memo.get(&v2), Some(&v3));
}
