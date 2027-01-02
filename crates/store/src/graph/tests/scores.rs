// SPDX-License-Identifier: Apache-2.0
//! The keyword and vector scores an explained hit carries, and the order and
//! fused score they must leave unchanged.

use super::*;

const DIMS: usize = 4;
const RRF_K: f64 = 60.0;
const POOL: usize = 10;
const SIMILARITY_TOLERANCE: f64 = 1e-5;
const QUERY_VECTOR: [f32; DIMS] = [1.0, 0.0, 0.0, 0.0];
const ORTHOGONAL_VECTOR: [f32; DIMS] = [0.0, 1.0, 0.0, 0.0];
const NO_FILTER: Filter<'static> = Filter {
    kind: None,
    scope: None,
    include_inferred: true,
};

async fn fresh_graph() -> DefaultGraph {
    let clock = FixedClock::leak(Millis(1000));
    DefaultGraph::open_with_clock(":memory:", GraphConfig::new(DIMS), clock)
        .await
        .unwrap()
}

/// A memory whose content and embedding are the only things a query sees.
fn memory(label: &str, content: &str, embedding: [f32; DIMS]) -> NewNode {
    NewNode::now("fact", label, content).with_embedding(embedding.to_vec())
}

fn by_label<'a>(hits: &'a [ExplainedHit], label: &str) -> &'a ExplainedHit {
    hits.iter()
        .find(|h| h.hit.label == label)
        .unwrap_or_else(|| panic!("no hit labelled {label}"))
}

#[tokio::test]
async fn the_better_keyword_match_has_the_higher_bm25_and_a_vector_only_hit_has_none() {
    // Arrange: enough memories without the term for it to be informative
    let g = fresh_graph().await;
    for node in [
        memory("strong", "zebra zebra zebra", ORTHOGONAL_VECTOR),
        memory(
            "weak",
            "zebra among many other words in a much longer sentence",
            ORTHOGONAL_VECTOR,
        ),
        memory("filler one", "alpha", ORTHOGONAL_VECTOR),
        memory("filler two", "beta", ORTHOGONAL_VECTOR),
        memory("filler three", "gamma", ORTHOGONAL_VECTOR),
        memory("filler four", "delta", ORTHOGONAL_VECTOR),
        memory("vector only", "epsilon", QUERY_VECTOR),
    ] {
        g.insert(node).await.unwrap();
    }

    // Act
    let hits = g
        .query_explained(
            &Query::text("zebra")
                .with_embedding(QUERY_VECTOR.to_vec())
                .with_k(POOL),
        )
        .await
        .unwrap();

    // Assert
    let strong = by_label(&hits, "strong").bm25.expect("a keyword score");
    let weak = by_label(&hits, "weak").bm25.expect("a keyword score");
    assert!(strong > weak, "{strong} should beat {weak}");
    assert!(weak > 0.0, "{weak} should be above 0");
    assert_eq!(by_label(&hits, "vector only").bm25, None);
}

#[tokio::test]
async fn a_stored_vector_equal_to_the_query_is_fully_similar_and_an_orthogonal_one_is_not() {
    // Arrange
    let g = fresh_graph().await;
    g.insert(memory("same", "text", QUERY_VECTOR))
        .await
        .unwrap();
    g.insert(memory("orthogonal", "text", ORTHOGONAL_VECTOR))
        .await
        .unwrap();

    // Act
    let hits = g
        .query_explained(&Query::vector(QUERY_VECTOR.to_vec()).with_k(POOL))
        .await
        .unwrap();

    // Assert
    let similarity = |label| {
        by_label(&hits, label)
            .vector_similarity
            .expect("a similarity")
    };
    assert!((similarity("same") - 1.0).abs() < SIMILARITY_TOLERANCE);
    assert!(similarity("orthogonal").abs() < SIMILARITY_TOLERANCE);
}

#[tokio::test]
async fn a_text_only_query_gives_no_vector_similarity() {
    // Arrange
    let g = fresh_graph().await;
    for label in ["one", "two"] {
        g.insert(memory(label, "zebra", QUERY_VECTOR))
            .await
            .unwrap();
    }

    // Act
    let hits = g
        .query_explained(&Query::text("zebra").with_k(POOL))
        .await
        .unwrap();

    // Assert
    assert_eq!(hits.len(), 2);
    for hit in &hits {
        assert_eq!(hit.vector_similarity, None);
        assert!(hit.bm25.is_some());
    }
}

#[tokio::test]
async fn a_neighbour_found_by_expansion_only_has_neither_score() {
    // Arrange
    let g = fresh_graph().await;
    let seed = g
        .insert(memory("seed", "zebra", QUERY_VECTOR))
        .await
        .unwrap();
    let neighbour = g
        .insert(memory("neighbour", "unrelated", ORTHOGONAL_VECTOR))
        .await
        .unwrap();
    g.link(NewEdge::new(&seed, &neighbour, relation::MENTIONS))
        .await
        .unwrap();

    // Act
    let hits = g
        .query_explained(&Query::text("zebra").with_k(2))
        .await
        .unwrap();

    // Assert
    let found = by_label(&hits, "neighbour");
    assert!(found.expanded);
    assert_eq!(found.bm25, None);
    assert_eq!(found.vector_similarity, None);
    assert!(by_label(&hits, "seed").bm25.is_some());
}

#[tokio::test]
async fn equal_scores_keep_insertion_order_in_each_arm() {
    // Arrange
    let g = fresh_graph().await;
    let mut inserted = Vec::new();
    for label in ["first", "second", "third"] {
        inserted.push(
            g.insert(memory(label, "zebra", QUERY_VECTOR))
                .await
                .unwrap(),
        );
    }

    // Act
    let lexical = g
        .lexical("zebra", NO_FILTER, Millis(1000), POOL)
        .await
        .unwrap();
    let vector = g
        .backend
        .vector_search(&QUERY_VECTOR, POOL, None, None, Millis(1000), true)
        .await
        .unwrap();

    // Assert
    for arm in [lexical, vector] {
        assert!(arm.windows(2).all(|pair| pair[0].score == pair[1].score));
        assert!(arm[0].score > 0.0);
        assert_eq!(arm.ids(), inserted);
    }
}

#[tokio::test]
async fn ties_and_distinct_scores_in_both_arms_keep_their_order_and_fused_scores() {
    // Arrange: `a`, `b` and `e` tie as keyword hits, `a` and `b` tie as vector
    // hits. The expected list was recorded before the scores were added.
    let g = fresh_graph().await;
    for node in [
        memory("a", "zebra", [1.0, 0.0, 0.0, 0.0]),
        memory("b", "zebra", [1.0, 0.0, 0.0, 0.0]),
        memory(
            "c",
            "zebra stripes crossing the long road today",
            [0.8, 0.6, 0.0, 0.0],
        ),
        memory("d", "unrelated", [0.0, 1.0, 0.0, 0.0]),
        memory("e", "zebra", [0.6, 0.8, 0.0, 0.0]),
        memory("f", "unrelated words", [0.9, 0.1, 0.0, 0.0]),
    ] {
        g.insert(node).await.unwrap();
    }
    // Keyword ranks: a 0, b 1, e 2, c 3. Vector ranks: a 0, b 1, f 2, c 3, e 4, d 5.
    let expected = [
        ("a", 1.0 / (RRF_K + 1.0) + 1.0 / (RRF_K + 1.0)),
        ("b", 1.0 / (RRF_K + 2.0) + 1.0 / (RRF_K + 2.0)),
        ("e", 1.0 / (RRF_K + 3.0) + 1.0 / (RRF_K + 5.0)),
        ("c", 1.0 / (RRF_K + 4.0) + 1.0 / (RRF_K + 4.0)),
        ("f", 1.0 / (RRF_K + 3.0)),
        ("d", 1.0 / (RRF_K + 6.0)),
    ];

    // Act
    let hits = g
        .query_explained(
            &Query::text("zebra")
                .with_embedding(vec![1.0, 0.0, 0.0, 0.0])
                .with_k(POOL),
        )
        .await
        .unwrap();

    // Assert
    let got: Vec<(&str, f64)> = hits.iter().map(|h| (h.hit.label.as_str(), h.rrf)).collect();
    assert_eq!(got.len(), expected.len());
    for ((got_label, got_rrf), (label, rrf)) in got.iter().zip(expected) {
        assert_eq!(*got_label, label);
        assert!((got_rrf - rrf).abs() < 1e-12, "{label}: {got_rrf} vs {rrf}");
    }
}

#[tokio::test]
async fn a_zero_vector_scores_zero_and_does_not_fail_the_search() {
    // Arrange
    let g = fresh_graph().await;
    let zero = g.insert(memory("zero", "text", [0.0; DIMS])).await.unwrap();
    let same = g
        .insert(memory("same", "text", QUERY_VECTOR))
        .await
        .unwrap();

    // Act
    let hits = g
        .backend
        .vector_search(&QUERY_VECTOR, POOL, None, None, Millis(1000), true)
        .await
        .unwrap();

    // Assert: a missing distance sorts first
    assert_eq!(hits[0].score, 0.0);
    assert!((hits[1].score - 1.0).abs() < SIMILARITY_TOLERANCE);
    assert_eq!(hits.ids(), [zero, same]);
}
