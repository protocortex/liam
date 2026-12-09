// SPDX-License-Identifier: Apache-2.0
//! The server answers before the embedder files are fetched.

use super::*;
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
