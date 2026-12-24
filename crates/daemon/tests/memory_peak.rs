// SPDX-License-Identifier: Apache-2.0
//! Guards the heap peak of opening and of consolidating a model-free store.
//!
//! A counting allocator wraps the system one and records the most bytes the
//! Rust heap held above where each phase began. Unlike resident memory or wall
//! time, that figure does not move with the machine, so a plain `cargo test`
//! can fail on it. SQLite allocates through its own allocator, so the figure
//! covers what liam's own code holds, which is what the memory work targets.
//!
//! The ceilings live in `bench/memory-peak.toml`. Print the measured values
//! with:
//!
//! ```text
//! cargo test --release -p liam-daemon --test memory_peak -- --ignored --nocapture
//! ```

use std::alloc::{GlobalAlloc, Layout, System};
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};

use liam_daemon::config::{Config, EncryptionConfig, MasterKeySource};
use liam_daemon::consolidation::manifest::RunOutcome;
use liam_daemon::consolidation::offline::run_offline;
use liam_daemon::{embedder_fingerprint, event_log, models, store_open};
use liam_store::{DefaultGraph, NewNode};
use serde::Deserialize;

/// Facts in the seeded store, the size the memory work is measured at.
const FACT_COUNT: usize = 10_000;
/// Width of the embedding column. No fact carries a vector, so it only has to be valid.
const DIMS: usize = 8;
/// Distinct topics the generated facts cycle through, so their text is not one repeated line.
const TOPICS: usize = 50;
/// A peak may exceed its stored value by this many percent before the test fails.
const MARGIN_PERCENT: usize = 25;

const COMMITTED: &str = include_str!("../../../bench/memory-peak.toml");

#[derive(Debug, Deserialize)]
struct Ceilings {
    startup_peak_bytes: usize,
    consolidation_peak_bytes: usize,
}

struct Counting;

static CURRENT: AtomicUsize = AtomicUsize::new(0);
static PEAK: AtomicUsize = AtomicUsize::new(0);

fn grow(bytes: usize) {
    let now = CURRENT.fetch_add(bytes, Ordering::Relaxed) + bytes;
    PEAK.fetch_max(now, Ordering::Relaxed);
}

// SAFETY: every call forwards to `System` with the caller's own layout and
// pointer; the counters only observe sizes.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let ptr = unsafe { System.alloc(layout) };
        if !ptr.is_null() {
            grow(layout.size());
        }
        ptr
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        let ptr = unsafe { System.alloc_zeroed(layout) };
        if !ptr.is_null() {
            grow(layout.size());
        }
        ptr
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        CURRENT.fetch_sub(layout.size(), Ordering::Relaxed);
        unsafe { System.dealloc(ptr, layout) };
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let moved = unsafe { System.realloc(ptr, layout, new_size) };
        if !moved.is_null() {
            CURRENT.fetch_sub(layout.size(), Ordering::Relaxed);
            grow(new_size);
        }
        moved
    }
}

#[global_allocator]
static ALLOCATOR: Counting = Counting;

/// Starts a phase: its peak counts from the bytes held right now.
fn begin_phase() -> usize {
    let held = CURRENT.load(Ordering::Relaxed);
    PEAK.store(held, Ordering::Relaxed);
    held
}

fn end_phase(held_at_start: usize) -> usize {
    PEAK.load(Ordering::Relaxed).saturating_sub(held_at_start)
}

fn ceiling(stored: usize) -> usize {
    stored + stored * MARGIN_PERCENT / 100
}

fn config_in(dir: &Path) -> Config {
    let mut config = Config {
        database_path: dir.join("liam.db").to_str().unwrap().into(),
        embedding_dims: DIMS,
        ..Config::default()
    };
    config.embedder.provider = models::NONE_PROVIDER.to_string();
    config.log.dir = Some(dir.join("events").to_str().unwrap().into());
    config.encryption = EncryptionConfig {
        master_key: Some(MasterKeySource::File),
        key_file: Some(dir.join("master.key").to_str().unwrap().into()),
    };
    config
}

/// Opens the database on its log the way `liamd` and `liam consolidate` do.
async fn open_store(config: &Config, database: &Path) -> DefaultGraph {
    let log_dir = models::resolve_log_dir(config, database).unwrap();
    let writer = event_log::open_writer(&log_dir, config.log.wal()).unwrap();
    let keys = event_log::open_key_registry(&log_dir, &config.encryption).unwrap();
    let log =
        event_log::shared_log(writer, &log_dir, config.log.bloom().unwrap(), None, keys).unwrap();
    let pending = embedder_fingerprint::verify_configured(database, config).unwrap();
    let store = store_open::open_database(config, database).await.unwrap();
    let embedder = models::build_embedder(config).unwrap();
    let store = store_open::open_store_on_log(
        store,
        database,
        &log_dir,
        log,
        models::store_embedder(config, embedder),
    )
    .await
    .unwrap();
    if let Some(pending) = pending {
        pending.commit().unwrap();
    }
    store
}

/// The same facts on every run: only the index and a cycling topic vary.
async fn seed(config: &Config, database: &Path) {
    let store = open_store(config, database).await;
    for i in 0..FACT_COUNT {
        let content = format!(
            "fact {i} about topic {}: the team agreed item {i} belongs to area {}",
            i % TOPICS,
            i / TOPICS
        );
        store
            .insert(NewNode::now("fact", &content, &content))
            .await
            .unwrap();
    }
}

#[tokio::test]
#[ignore = "seeds 10k facts through the log, which takes over a minute; runs in model-tests.yml"]
async fn startup_and_consolidation_peaks_stay_under_their_stored_ceilings() {
    // Arrange
    let stored: Ceilings = toml::from_str(COMMITTED).expect("memory-peak.toml parses");
    let dir = tempfile::tempdir().unwrap();
    let config = config_in(dir.path());
    let database = dir.path().join("liam.db");
    let config_path = dir.path().join("liam.toml");
    std::fs::write(&config_path, "").unwrap();
    seed(&config, &database).await;

    // Act
    let held = begin_phase();
    let store = open_store(&config, &database).await;
    let startup = end_phase(held);
    drop(store);

    let held = begin_phase();
    let outcome = run_offline(
        &config,
        &config_path,
        &database,
        models::build_embedder(&config).unwrap(),
        &mut Vec::new(),
    )
    .await
    .unwrap();
    let consolidation = end_phase(held);

    // Assert
    println!("MEMORY_PEAK startup_peak_bytes={startup}");
    println!("MEMORY_PEAK consolidation_peak_bytes={consolidation}");
    assert_eq!(outcome, RunOutcome::Committed);
    assert!(
        startup <= ceiling(stored.startup_peak_bytes),
        "startup peak {startup} bytes is more than {MARGIN_PERCENT}% above the stored {}",
        stored.startup_peak_bytes
    );
    assert!(
        consolidation <= ceiling(stored.consolidation_peak_bytes),
        "consolidation peak {consolidation} bytes is more than {MARGIN_PERCENT}% above the stored {}",
        stored.consolidation_peak_bytes
    );
}
