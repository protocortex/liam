// SPDX-License-Identifier: Apache-2.0
//! The server over an adaptive slot: what a request does with a dormant model,
//! under a paused clock and a counting loader.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Condvar, Mutex};

use liam_daemon::memory_relief::FreedMemory;
use liam_daemon::models::{
    EmbedderLoader, EmbedderMode, EmbedderSlot, SlotEmbedder, StoreEmbedder, FIRST_USE_LOAD_WAIT,
};

use super::*;
use crate::embedder_backfill::BackfillAfterLoad;

const DIMS: usize = 8;
const IDLE: Duration = Duration::from_secs(60);
const JOIN_LIMIT: Duration = Duration::from_secs(3600);
const REMEMBERED: &str = "remembered ";

/// A door a blocking thread waits at until the test opens it.
pub(super) struct Gate {
    open: Mutex<bool>,
    changed: Condvar,
}

impl Gate {
    pub(super) fn closed() -> Arc<Self> {
        Arc::new(Self {
            open: Mutex::new(false),
            changed: Condvar::new(),
        })
    }

    pub(super) fn open(&self) {
        *self.open.lock().unwrap() = true;
        self.changed.notify_all();
    }

    fn wait(&self) {
        let mut open = self.open.lock().unwrap();
        while !*open {
            open = self.changed.wait(open).unwrap();
        }
    }
}

/// Counts loads of a mock embedder, optionally held at a gate.
#[derive(Default)]
pub(super) struct CountingLoader {
    loads: AtomicUsize,
    gate: Option<Arc<Gate>>,
}

impl CountingLoader {
    pub(super) fn gated(gate: Arc<Gate>) -> Self {
        Self {
            loads: AtomicUsize::new(0),
            gate: Some(gate),
        }
    }

    pub(super) fn loads(&self) -> usize {
        self.loads.load(Ordering::SeqCst)
    }
}

impl EmbedderLoader for CountingLoader {
    fn load(&self) -> anyhow::Result<Arc<dyn Embedder>> {
        self.loads.fetch_add(1, Ordering::SeqCst);
        if let Some(gate) = &self.gate {
            gate.wait();
        }
        Ok(Arc::new(liam_model::MockEmbedder::new(DIMS)))
    }
}

#[derive(Default)]
pub(super) struct CountingRelief(AtomicUsize);

impl FreedMemory for CountingRelief {
    fn release(&self) {
        self.0.fetch_add(1, Ordering::SeqCst);
    }
}

/// A server whose store embeds through an adaptive slot, backfilling after each load.
pub(super) async fn adaptive_server(
    loader: &Arc<CountingLoader>,
) -> (MemoryServer, Arc<EmbedderSlot>) {
    let slot = Arc::new(EmbedderSlot::on_demand(
        Arc::clone(loader) as Arc<dyn EmbedderLoader>,
        IDLE,
        Arc::new(CountingRelief::default()),
        CancellationToken::new(),
    ));
    let embedder: Arc<dyn Embedder> = Arc::new(SlotEmbedder::new(Arc::clone(&slot), DIMS));
    let store = DefaultGraph::open(":memory:", GraphConfig::new(DIMS))
        .await
        .expect("open in-memory store")
        .with_embedder(Arc::new(StoreEmbedder(embedder)));
    let server = MemoryServer::with_embedder_slot(Arc::new(store), Arc::clone(&slot), 30);
    slot.set_after_load(Arc::new(BackfillAfterLoad::new(server.shared_store())));
    (server, slot)
}

async fn join_all(tasks: Vec<tokio::task::JoinHandle<()>>) {
    for task in tasks {
        tokio::time::timeout(JOIN_LIMIT, task)
            .await
            .expect("the task did not finish")
            .expect("the task panicked");
    }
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

async fn stored_vector(server: &MemoryServer, reply: &str) -> Option<Vec<f32>> {
    let id = liam_store::NodeId::from_raw(reply.trim_start_matches(REMEMBERED));
    server.store().await.unwrap().embedding(&id).await.unwrap()
}

#[tokio::test(start_paused = true)]
async fn a_slow_loader_degrades_the_first_recall_and_still_completes() {
    // Arrange
    let gate = Gate::closed();
    let loader = Arc::new(CountingLoader::gated(Arc::clone(&gate)));
    let (server, slot) = adaptive_server(&loader).await;
    seed(&server, "fact", "fruit", "the pineapple ripens in autumn").await;

    // Act: the model is still loading when the wait is over
    let (first, ()) = tokio::join!(
        server.recall_with(recall_args(), CancellationToken::new()),
        tokio::time::advance(FIRST_USE_LOAD_WAIT),
    );
    gate.open();
    join_all(slot.take_loads()).await;
    let second = server
        .recall_with(recall_args(), CancellationToken::new())
        .await;

    // Assert
    assert_eq!(first.degraded(), [Degraded::EmbedFailed]);
    assert!(first.text().contains("pineapple"), "{}", first.text());
    assert!(second.degraded().is_empty(), "{:?}", second.degraded());
    assert_eq!(slot.mode(), EmbedderMode::Ready);
    assert_eq!(loader.loads(), 1);
}

#[tokio::test(start_paused = true)]
async fn a_write_after_the_unload_reloads_the_model() {
    // Arrange
    let loader = Arc::new(CountingLoader::default());
    let (server, slot) = adaptive_server(&loader).await;
    seed(&server, "fact", "first", "the first memory").await;
    join_all(slot.take_loads()).await;
    let reapers = slot.take_reapers();
    tokio::time::advance(IDLE).await;
    join_all(reapers).await;
    assert_eq!(slot.mode(), EmbedderMode::Dormant);
    assert_eq!(loader.loads(), 1);

    // Act
    seed(&server, "fact", "second", "the second memory").await;
    join_all(slot.take_loads()).await;

    // Assert
    assert_eq!(loader.loads(), 2);
    assert_eq!(slot.mode(), EmbedderMode::Ready);
}

#[tokio::test(start_paused = true)]
async fn remember_under_dormant_returns_without_waiting_and_the_backfill_embeds_it() {
    // Arrange: the load stays held up until the test lets it go
    let gate = Gate::closed();
    let loader = Arc::new(CountingLoader::gated(Arc::clone(&gate)));
    let (server, slot) = adaptive_server(&loader).await;

    // Act
    let reply = server
        .remember(Parameters(RememberArgs {
            kind: "fact".to_string(),
            label: "fruit".to_string(),
            content: "the pineapple ripens in autumn".to_string(),
            scope: None,
            subject: None,
            attributes: None,
            valid_from: None,
            confidence: None,
            episode: None,
        }))
        .await;

    // Assert: written at once, without a vector
    assert!(reply.starts_with(REMEMBERED), "{reply}");
    assert_eq!(stored_vector(&server, &reply).await, None);

    // Act: the load finishes and the backfill runs
    gate.open();
    join_all(slot.take_loads()).await;

    // Assert
    assert_eq!(loader.loads(), 1);
    let vector = stored_vector(&server, &reply).await;
    assert_eq!(vector.map(|v| v.len()), Some(DIMS));
}
