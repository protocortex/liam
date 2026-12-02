// SPDX-License-Identifier: Apache-2.0
//! Each search arm is cut to `k` before fusion, so a memory only the vector
//! arm found at rank 1 is not outvoted by ones deep in both arms.

use super::*;

const DIMS: usize = 8;
const K: usize = 2;
const TERM: &str = "needle";
const DECOYS: usize = 3;

/// A unit-ish vector along axis 0, tilted along axis 1 by `tilt`.
fn tilted(tilt: f32) -> Vec<f32> {
    let mut v = vec![0.0; DIMS];
    v[0] = 1.0;
    v[1] = tilt;
    v
}

#[tokio::test]
async fn a_vector_only_top_hit_keeps_its_place_when_decoys_sit_deep_in_both_arms() {
    // Arrange: the gold memory is the nearest vector but has no text match.
    // Three decoys match the text and are further away in the vector arm.
    // Only decoy0 is within `K` of both arms; decoy1 and decoy2 fall past `K`
    // in the vector arm.
    let clock = Arc::new(FixedClock::new(Millis(1000)));
    let g = DefaultGraph::open_with_clock(":memory:", GraphConfig::new(DIMS), clock)
        .await
        .unwrap();
    for i in 0..DECOYS {
        let tilt = 0.1 * (i + 1) as f32;
        g.insert(NewNode::now("fact", format!("decoy{i}"), TERM).with_embedding(tilted(tilt)))
            .await
            .unwrap();
    }
    g.insert(NewNode::now("fact", "gold", "unrelated").with_embedding(tilted(0.0)))
        .await
        .unwrap();
    let query = Query::text(TERM).with_embedding(tilted(0.0)).with_k(K);

    // Act
    let hits = g.query(&query).await.unwrap();

    // Assert
    let labels: Vec<&str> = hits.iter().map(|h| h.label.as_str()).collect();
    assert_eq!(labels, ["decoy0", "gold"]);
}
