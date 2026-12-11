// SPDX-License-Identifier: Apache-2.0
//! The adaptive slot under a paused clock, over a counting loader.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Condvar, Mutex};

use liam_model::{MockEmbedder, TextKind};

use super::*;
use crate::models::{skips_quietly, EmbedderMode};

const DIMS: usize = 8;
const IDLE: Duration = Duration::from_secs(60);
/// Passes the executor gets to run tasks that a clock step has just woken.
const SETTLE_PASSES: usize = 8;
/// Virtual time a join may take before the test calls it hung.
const ONE_MS: Duration = Duration::from_millis(1);
const JOIN_LIMIT: Duration = Duration::from_secs(3600);
const OUT_OF_MEMORY: &str = "out of memory while reading the model weights";

/// A door a blocking thread waits at until the test opens it.
struct Gate {
    open: Mutex<bool>,
    changed: Condvar,
}

impl Gate {
    fn closed() -> Arc<Self> {
        Arc::new(Self {
            open: Mutex::new(false),
            changed: Condvar::new(),
        })
    }

    fn open(&self) {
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

/// A mock embedder that counts itself while alive and can hold up its own drop.
struct TrackedEmbedder {
    inner: MockEmbedder,
    live: Arc<AtomicUsize>,
    drop_gate: Option<Arc<Gate>>,
}

impl Drop for TrackedEmbedder {
    fn drop(&mut self) {
        if let Some(gate) = &self.drop_gate {
            gate.wait();
        }
        self.live.fetch_sub(1, Ordering::SeqCst);
    }
}

#[async_trait]
impl Embedder for TrackedEmbedder {
    fn dims(&self) -> usize {
        self.inner.dims()
    }

    async fn embed(&self, text: &str, kind: TextKind) -> liam_model::Result<Vec<f32>> {
        self.inner.embed(text, kind).await
    }
}

/// Counts loads and the models still alive.
#[derive(Default)]
struct CountingLoader {
    loads: AtomicUsize,
    live: Arc<AtomicUsize>,
    first_drop_gate: Mutex<Option<Arc<Gate>>>,
    fail_with: Option<&'static str>,
}

impl CountingLoader {
    fn loads(&self) -> usize {
        self.loads.load(Ordering::SeqCst)
    }

    fn live(&self) -> usize {
        self.live.load(Ordering::SeqCst)
    }
}

impl EmbedderLoader for CountingLoader {
    fn load(&self) -> anyhow::Result<Arc<dyn Embedder>> {
        self.loads.fetch_add(1, Ordering::SeqCst);
        if let Some(reason) = self.fail_with {
            anyhow::bail!(reason);
        }
        self.live.fetch_add(1, Ordering::SeqCst);
        Ok(Arc::new(TrackedEmbedder {
            inner: MockEmbedder::new(DIMS),
            live: Arc::clone(&self.live),
            drop_gate: self.first_drop_gate.lock().unwrap().take(),
        }))
    }
}

#[derive(Default)]
struct CountingRelief(AtomicUsize);

impl CountingRelief {
    fn count(&self) -> usize {
        self.0.load(Ordering::SeqCst)
    }
}

impl FreedMemory for CountingRelief {
    fn release(&self) {
        self.0.fetch_add(1, Ordering::SeqCst);
    }
}

struct Harness {
    slot: EmbedderSlot,
    loader: Arc<CountingLoader>,
    relief: Arc<CountingRelief>,
    shutdown: CancellationToken,
}

fn harness(loader: CountingLoader) -> Harness {
    let loader = Arc::new(loader);
    let relief = Arc::new(CountingRelief::default());
    let shutdown = CancellationToken::new();
    let slot = EmbedderSlot::on_demand(
        Arc::clone(&loader) as Arc<dyn EmbedderLoader>,
        IDLE,
        Arc::clone(&relief) as Arc<dyn FreedMemory>,
        shutdown.clone(),
    );
    Harness {
        slot,
        loader,
        relief,
        shutdown,
    }
}

async fn settle() {
    for _ in 0..SETTLE_PASSES {
        tokio::task::yield_now().await;
    }
}

/// Waits for `tasks`, failing the test when one outlives `JOIN_LIMIT` of virtual time.
async fn join_all(tasks: Vec<JoinHandle<()>>) {
    for task in tasks {
        tokio::time::timeout(JOIN_LIMIT, task)
            .await
            .expect("the task did not finish")
            .expect("the task panicked");
    }
}

/// Loads the model through `acquire` and waits for the load task to finish.
async fn load(harness: &Harness) {
    drop(harness.slot.acquire().await.expect("the model loads"));
    join_all(harness.slot.take_loads()).await;
}

#[tokio::test(start_paused = true)]
async fn start_loads_nothing_and_the_mode_is_dormant() {
    // Arrange
    let h = harness(CountingLoader::default());

    // Act
    tokio::time::advance(IDLE * 10).await;
    settle().await;

    // Assert
    assert_eq!(h.slot.mode(), EmbedderMode::Dormant);
    assert_eq!(h.loader.loads(), 0);
    assert!(h.slot.take_reapers().is_empty());
}

#[tokio::test(start_paused = true)]
async fn three_concurrent_acquires_cause_one_load() {
    // Arrange
    let h = harness(CountingLoader::default());

    // Act
    let (first, second, third) = tokio::join!(h.slot.acquire(), h.slot.acquire(), h.slot.acquire());
    join_all(h.slot.take_loads()).await;

    // Assert
    assert!(first.is_ok() && second.is_ok() && third.is_ok());
    assert_eq!(h.loader.loads(), 1);
    assert_eq!(h.slot.mode(), EmbedderMode::Ready);
    assert_eq!(h.relief.count(), 1);
}

#[tokio::test(start_paused = true)]
async fn idle_unloads_the_model_and_frees_memory_once() {
    // Arrange
    let h = harness(CountingLoader::default());
    load(&h).await;
    let reapers = h.slot.take_reapers();

    // Act
    tokio::time::advance(IDLE - ONE_MS).await;
    settle().await;

    // Assert
    assert_eq!(
        h.slot.mode(),
        EmbedderMode::Ready,
        "not idle long enough yet"
    );

    // Act
    tokio::time::advance(ONE_MS).await;
    join_all(reapers).await;

    // Assert
    assert_eq!(h.slot.mode(), EmbedderMode::Dormant);
    assert_eq!(h.loader.live(), 0);
    assert_eq!(
        h.relief.count(),
        2,
        "one after the load, one after the unload"
    );
}

#[tokio::test(start_paused = true)]
async fn an_in_flight_call_blocks_the_unload() {
    // Arrange
    let h = harness(CountingLoader::default());
    let guard = h.slot.acquire().await.expect("the model loads");
    join_all(h.slot.take_loads()).await;
    let reapers = h.slot.take_reapers();

    // Act
    tokio::time::advance(IDLE).await;
    settle().await;

    // Assert
    assert_eq!(h.slot.mode(), EmbedderMode::Ready);
    assert_eq!(h.loader.live(), 1);
    assert!(guard.embed("still working", TextKind::Query).await.is_ok());

    // Act: the call ends, and the model idles a full period from there
    drop(guard);
    tokio::time::advance(IDLE - ONE_MS).await;
    settle().await;
    assert_eq!(
        h.slot.mode(),
        EmbedderMode::Ready,
        "not idle long enough yet"
    );
    tokio::time::advance(ONE_MS).await;
    join_all(reapers).await;

    // Assert
    assert_eq!(h.slot.mode(), EmbedderMode::Dormant);
    assert_eq!(h.loader.live(), 0);
}

#[tokio::test(start_paused = true)]
async fn a_failing_loader_is_tried_once_within_the_cooldown() {
    // Arrange
    let h = harness(CountingLoader {
        fail_with: Some(OUT_OF_MEMORY),
        ..CountingLoader::default()
    });

    // Act
    let first = h.slot.acquire().await.err().expect("the load fails");
    let second = h.slot.acquire().await.err().expect("the cooldown refuses");
    let third = h.slot.acquire().await.err().expect("the cooldown refuses");

    // Assert
    assert!(first.to_string().contains(OUT_OF_MEMORY), "{first}");
    assert!(second.to_string().contains(OUT_OF_MEMORY), "{second}");
    assert!(third.to_string().contains(OUT_OF_MEMORY), "{third}");
    assert_eq!(h.loader.loads(), 1);
    assert_eq!(h.slot.mode(), EmbedderMode::Dormant);
    assert_eq!(h.relief.count(), 0);

    // Act: the cooldown passes
    tokio::time::advance(LOAD_RETRY_COOLDOWN).await;
    let fourth = h.slot.acquire().await;

    // Assert
    assert!(fourth.is_err());
    assert_eq!(h.loader.loads(), 2);
}

#[tokio::test(start_paused = true)]
async fn an_unload_racing_a_reload_leaves_the_slot_ready_with_one_model() {
    // Arrange: the first model's drop is held up on its blocking thread
    let drop_gate = Gate::closed();
    let h = harness(CountingLoader {
        first_drop_gate: Mutex::new(Some(Arc::clone(&drop_gate))),
        ..CountingLoader::default()
    });
    load(&h).await;
    let old_reapers = h.slot.take_reapers();
    tokio::time::advance(IDLE).await;
    tokio::time::timeout(JOIN_LIMIT, async {
        while h.slot.mode() != EmbedderMode::Dormant {
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("the slot did not go dormant");

    // Act: a request arrives while the old model is still being dropped
    let guard = h.slot.acquire().await.expect("the model reloads");
    join_all(h.slot.take_loads()).await;
    drop_gate.open();
    join_all(old_reapers).await;

    // Assert
    assert_eq!(h.slot.mode(), EmbedderMode::Ready);
    assert_eq!(h.loader.loads(), 2);
    assert_eq!(h.loader.live(), 1);
    assert!(guard.embed("after the race", TextKind::Query).await.is_ok());
    assert_eq!(h.relief.count(), 3, "two loads and one unload");
}

#[tokio::test(start_paused = true)]
async fn shutdown_stops_the_reaper_without_unloading() {
    // Arrange
    let h = harness(CountingLoader::default());
    load(&h).await;
    let reapers = h.slot.take_reapers();

    // Act
    h.shutdown.cancel();
    join_all(reapers).await;
    tokio::time::advance(IDLE * 2).await;
    settle().await;

    // Assert
    assert_eq!(h.slot.mode(), EmbedderMode::Ready);
    assert_eq!(h.loader.live(), 1);
    assert_eq!(h.relief.count(), 1);
}

#[tokio::test(start_paused = true)]
async fn acquire_on_an_absent_slot_refuses_and_starts_no_load() {
    // Arrange
    let slot = EmbedderSlot::absent();

    // Act
    let refused = slot.acquire().await.err().expect("an absent slot refuses");

    // Assert
    assert!(matches!(refused, ModelError::Absent), "{refused}");
    assert!(slot.take_loads().is_empty());
}

#[tokio::test(start_paused = true)]
async fn a_dormant_slot_refuses_the_non_waking_paths_without_loading() {
    // Arrange
    let h = harness(CountingLoader::default());

    // Act
    let acquired = h.slot.try_acquire().err().expect("dormant refuses");
    let required = h.slot.require().err().expect("dormant refuses");

    // Assert
    assert!(matches!(acquired, ModelError::Dormant), "{acquired}");
    assert!(matches!(required, ModelError::Dormant), "{required}");
    assert!(skips_quietly(
        &(Box::new(required) as liam_store::EmbedError)
    ));
    assert_eq!(h.loader.loads(), 0);
}
