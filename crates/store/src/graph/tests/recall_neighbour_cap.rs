// SPDX-License-Identifier: Apache-2.0
//! The cap on neighbours one recall seed loads.

use super::*;

const OVER_CAP: usize = RECALL_NEIGHBORS_PER_SEED as usize + 5;
const FIRST_LINK_AT: i64 = 2000;

/// A seed linked to `count` nodes, one edge per millisecond, oldest first.
async fn seed_with_neighbours(count: usize) -> (DefaultGraph, NodeId, Vec<NodeId>, Millis) {
    let (g, clock) = gc_graph().await;
    let seed = g
        .insert(NewNode::now("decision", "Hub", "zorbnax hub"))
        .await
        .unwrap();
    let mut linked = Vec::with_capacity(count);
    for i in 0..count {
        clock.set(Millis(FIRST_LINK_AT + i as i64));
        let n = g
            .insert(NewNode::now("decision", "Spoke", "unrelated notes"))
            .await
            .unwrap();
        g.relate(&seed, &n, "mentions").await.unwrap();
        linked.push(n);
    }
    let as_of = Millis(FIRST_LINK_AT + count as i64);
    clock.set(as_of);
    (g, seed, linked, as_of)
}

#[tokio::test]
async fn a_seed_over_the_cap_loads_only_the_newest_edges() {
    // Arrange
    let (g, seed, linked, as_of) = seed_with_neighbours(OVER_CAP).await;

    // Act
    let loaded = g.recent_neighbors(&seed, as_of, true).await.unwrap();

    // Assert
    let cap = RECALL_NEIGHBORS_PER_SEED as usize;
    assert_eq!(loaded.len(), cap);
    let newest: HashSet<&NodeId> = linked[OVER_CAP - cap..].iter().collect();
    assert!(loaded.iter().all(|id| newest.contains(id)));
}

#[tokio::test]
async fn a_seed_under_the_cap_loads_what_the_uncapped_query_loads() {
    // Arrange
    let (g, seed, _, as_of) = seed_with_neighbours(7).await;

    // Act
    let capped = g.recent_neighbors(&seed, as_of, true).await.unwrap();
    let uncapped = g.neighbors(&seed, as_of).await.unwrap();

    // Assert
    assert_eq!(capped.len(), 7);
    assert_eq!(
        capped.iter().collect::<HashSet<_>>(),
        uncapped.iter().collect::<HashSet<_>>()
    );
}

#[tokio::test]
async fn recall_still_surfaces_neighbours_of_a_seed_over_the_cap() {
    // Arrange
    let (g, _, linked, _) = seed_with_neighbours(OVER_CAP).await;

    // Act
    let hits = g.query(&Query::text("zorbnax hub")).await.unwrap();

    // Assert
    let spokes = hits.iter().filter(|h| h.label == "Spoke").count();
    assert!(spokes > 0 && spokes <= linked.len());
}
