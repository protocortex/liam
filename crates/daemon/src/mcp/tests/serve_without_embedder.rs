// SPDX-License-Identifier: Apache-2.0
//! The server answers before the embedder files are fetched.

use super::*;
use liam_daemon::memory_relief::SystemAllocator;
use liam_daemon::models::{spawn_embedder_fetch, EmbedderLoader, EmbedderSlot, Sleeper};
use std::sync::mpsc;
use std::sync::Mutex;

/// Blocks inside `load` until the test drops the gate, so the fetch stays in
/// flight for the whole test. Nothing is downloaded.
struct GatedLoader {
    gate: Mutex<mpsc::Receiver<()>>,
}

impl EmbedderLoader for GatedLoader {
    fn load(&self) -> anyhow::Result<Arc<dyn Embedder>> {
        let _ = self.gate.lock().unwrap().recv();
        Ok(Arc::new(liam_model::MockEmbedder::new(8)))
    }
}

struct NoSleep;

#[async_trait::async_trait]
impl Sleeper for NoSleep {
    async fn sleep(&self, _wait: Duration) {}
}

#[tokio::test]
async fn recall_answers_by_keyword_while_the_embedder_fetch_is_blocked() {
    // Arrange: one memory stored, a server with no embedder, a fetch that blocks
    let store = Arc::new(
        DefaultGraph::open(":memory:", GraphConfig::new(8))
            .await
            .expect("open in-memory store"),
    );
    let seeding = MemoryServer::new(
        Arc::clone(&store),
        Arc::new(liam_model::MockEmbedder::new(8)),
        30,
    );
    seed(&seeding, "fact", "fruit", "the pineapple ripens in autumn").await;
    let slot = Arc::new(EmbedderSlot::empty());
    let server = MemoryServer::with_embedder_slot(Arc::clone(&store), Arc::clone(&slot), 30);
    let (_hold_gate, gate) = mpsc::channel();
    let fetch = spawn_embedder_fetch(
        Arc::clone(&slot),
        Arc::new(GatedLoader {
            gate: Mutex::new(gate),
        }),
        Arc::new(NoSleep),
        Arc::new(SystemAllocator),
    );

    // Act
    let info = ServerHandler::get_info(&server);
    let reply = server
        .recall_with(
            RecallArgs {
                query: "pineapple".to_string(),
                kind: None,
                scope: None,
                k: None,
                as_of: None,
                mode: None,
            },
            CancellationToken::new(),
        )
        .await;

    // Assert
    assert!(info.capabilities.tools.is_some());
    assert!(
        !fetch.is_finished(),
        "the gated fetch must still be running"
    );
    assert!(slot.get().is_none());
    assert_eq!(reply.degraded(), [Degraded::EmbedFailed]);
    assert!(reply.text().contains("pineapple"), "{}", reply.text());
}

async fn server_over_slot(slot: EmbedderSlot) -> MemoryServer {
    let store = Arc::new(
        DefaultGraph::open(":memory:", GraphConfig::new(8))
            .await
            .expect("open in-memory store"),
    );
    let server = MemoryServer::with_embedder_slot(store, Arc::new(slot), 30);
    seed(&server, "fact", "fruit", "the pineapple ripens in autumn").await;
    server
}

fn recall_args() -> RecallArgs {
    RecallArgs {
        query: "pineapple".to_string(),
        kind: None,
        scope: None,
        k: None,
        as_of: None,
        mode: None,
    }
}

fn summaries_args() -> crate::mcp::summaries::SummariesArgs {
    crate::mcp::summaries::SummariesArgs {
        query: Some("pineapple".to_string()),
        level: None,
        scope: None,
        id: None,
        limit: None,
    }
}

#[tokio::test]
async fn recall_under_an_absent_slot_carries_no_degraded_tag() {
    // Arrange
    let server = server_over_slot(EmbedderSlot::absent()).await;

    // Act
    let reply = server
        .recall_with(recall_args(), CancellationToken::new())
        .await;

    // Assert
    assert!(reply.degraded().is_empty(), "{:?}", reply.degraded());
    assert!(reply.text().contains("pineapple"), "{}", reply.text());
}

#[tokio::test]
async fn recall_under_an_empty_slot_is_still_tagged_embed_failed() {
    // Arrange
    let server = server_over_slot(EmbedderSlot::empty()).await;

    // Act
    let reply = server
        .recall_with(recall_args(), CancellationToken::new())
        .await;

    // Assert
    assert_eq!(reply.degraded(), [Degraded::EmbedFailed]);
}

#[tokio::test]
async fn summaries_with_a_query_under_an_absent_slot_carry_no_degraded_tag() {
    // Arrange
    let server = server_over_slot(EmbedderSlot::absent()).await;

    // Act
    let reply = crate::mcp::summaries::read(&server, summaries_args()).await;

    // Assert
    assert!(reply.degraded().is_empty(), "{:?}", reply.degraded());
}

#[tokio::test]
async fn summaries_with_a_query_under_an_empty_slot_are_tagged_embed_failed() {
    // Arrange
    let server = server_over_slot(EmbedderSlot::empty()).await;

    // Act
    let reply = crate::mcp::summaries::read(&server, summaries_args()).await;

    // Assert
    assert_eq!(reply.degraded(), [Degraded::EmbedFailed]);
}
