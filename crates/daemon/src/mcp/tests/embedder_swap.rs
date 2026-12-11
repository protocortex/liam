// SPDX-License-Identifier: Apache-2.0
//! The embedder swapped in after the background fetch, and the backfill after it.

use super::*;
use crate::embedder_backfill::spawn_backfill_after_fetch;
use liam_daemon::memory_relief::SystemAllocator;
use liam_daemon::models::{
    spawn_embedder_fetch, EmbedderLoader, EmbedderSlot, Sleeper, SlotEmbedder, StoreEmbedder,
};
use liam_store::ReembedReport;

/// Loads a mock embedder at once, so nothing is downloaded.
struct InstantLoader;

impl EmbedderLoader for InstantLoader {
    fn load(&self) -> anyhow::Result<Arc<dyn Embedder>> {
        Ok(Arc::new(liam_model::MockEmbedder::new(8)))
    }
}

/// Never loads, so the fetch gives up.
struct FailingLoader;

impl EmbedderLoader for FailingLoader {
    fn load(&self) -> anyhow::Result<Arc<dyn Embedder>> {
        anyhow::bail!("offline")
    }
}

struct NoSleep;

#[async_trait::async_trait]
impl Sleeper for NoSleep {
    async fn sleep(&self, _wait: Duration) {}
}

/// A server whose store embeds through the slot, like the daemon's.
async fn server_with_empty_slot() -> (MemoryServer, Arc<EmbedderSlot>) {
    let slot = Arc::new(EmbedderSlot::empty());
    let embedder: Arc<dyn Embedder> = Arc::new(SlotEmbedder::new(Arc::clone(&slot), 8));
    let store = DefaultGraph::open(":memory:", GraphConfig::new(8))
        .await
        .expect("open in-memory store")
        .with_embedder(Arc::new(StoreEmbedder(embedder)));
    let server = MemoryServer::with_embedder_slot(Arc::new(store), Arc::clone(&slot), 30);
    (server, slot)
}

async fn recall_pineapple(server: &MemoryServer) -> crate::mcp::reply::ToolReply {
    server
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
        .await
}

#[tokio::test]
async fn memories_stored_before_the_swap_get_vectors_and_recall_is_not_degraded() {
    // Arrange: three memories stored while the slot is empty
    let (server, slot) = server_with_empty_slot().await;
    seed(&server, "fact", "a", "the pineapple ripens in autumn").await;
    seed(&server, "fact", "b", "the mango ripens in spring").await;
    seed(&server, "fact", "c", "the fig ripens in summer").await;
    assert_eq!(
        recall_pineapple(&server).await.degraded(),
        [Degraded::EmbedFailed]
    );
    let fetch = spawn_embedder_fetch(
        Arc::clone(&slot),
        Arc::new(InstantLoader),
        Arc::new(NoSleep),
        Arc::new(SystemAllocator),
    );

    // Act
    let report = spawn_backfill_after_fetch(fetch, server.shared_store())
        .await
        .unwrap();

    // Assert
    assert_eq!(
        report,
        Some(ReembedReport {
            re_embedded: 3,
            failed: 0,
            pending: 0
        })
    );
    let left = server
        .store()
        .await
        .unwrap()
        .reembed_missing()
        .await
        .unwrap();
    assert_eq!(left, ReembedReport::default());
    let reply = recall_pineapple(&server).await;
    assert!(reply.degraded().is_empty(), "{:?}", reply.degraded());
    assert!(reply.text().contains("pineapple"), "{}", reply.text());
}

#[tokio::test]
async fn nothing_is_backfilled_when_the_fetch_gives_up() {
    // Arrange
    let (server, slot) = server_with_empty_slot().await;
    seed(&server, "fact", "a", "the pineapple ripens in autumn").await;
    let fetch = spawn_embedder_fetch(
        slot,
        Arc::new(FailingLoader),
        Arc::new(NoSleep),
        Arc::new(SystemAllocator),
    );

    // Act
    let report = spawn_backfill_after_fetch(fetch, server.shared_store())
        .await
        .unwrap();

    // Assert
    assert_eq!(report, None);
}
