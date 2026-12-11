// SPDX-License-Identifier: Apache-2.0
//! Under the `none` provider the slot never fills, and recall is the store's
//! keyword search alone.

use super::*;
use liam_daemon::models::EmbedderSlot;

const DIMS: usize = 8;

#[tokio::test]
async fn a_memory_written_on_an_absent_slot_is_recalled_by_keyword() {
    // Arrange
    let store = Arc::new(
        DefaultGraph::open(":memory:", GraphConfig::new(DIMS))
            .await
            .expect("open in-memory store"),
    );
    let server =
        MemoryServer::with_embedder_slot(Arc::clone(&store), Arc::new(EmbedderSlot::absent()), 30);
    seed(&server, "fact", "migration", "zebra migration").await;
    seed(&server, "fact", "kitchen", "the kettle is on the shelf").await;

    // Act
    let reply = server
        .recall_with(
            RecallArgs {
                query: "zebra".to_string(),
                kind: None,
                scope: None,
                k: None,
                as_of: None,
                mode: None,
            },
            CancellationToken::new(),
        )
        .await;

    // Assert: the node is listed by the store's keyword rank, with no vector involved
    assert!(reply.text().contains("zebra migration"), "{}", reply.text());
    assert!(!reply.text().contains("kettle"), "{}", reply.text());
}
