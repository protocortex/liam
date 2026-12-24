// SPDX-License-Identifier: Apache-2.0
//! Allocations per backend query and per write transaction. This binary owns
//! its global allocator and counts every thread, because libSQL reads run on
//! blocking threads. It holds a single test so nothing else allocates inside
//! a measured window.

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering};

use liam_store::backend::BackendTx;
use liam_store::{Backend, DefaultBackend, Value};

const ROUNDS: usize = 200;
const READ_POOL_SIZE: usize = 1;
// Ceilings measured after boxing was removed from the trait; a rise means a
// per-call allocation came back.
const MAX_PER_QUERY: usize = 21;
const MAX_PER_EXECUTE: usize = 4;
const MAX_PER_WRITE_TX: usize = 14;

static ALLOCATIONS: AtomicUsize = AtomicUsize::new(0);

struct CountingAlloc;

// SAFETY: every call is forwarded unchanged to the system allocator.
unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        ALLOCATIONS.fetch_add(1, Ordering::Relaxed);
        unsafe { System.alloc(layout) }
    }
    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        ALLOCATIONS.fetch_add(1, Ordering::Relaxed);
        unsafe { System.alloc_zeroed(layout) }
    }
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        ALLOCATIONS.fetch_add(1, Ordering::Relaxed);
        unsafe { System.realloc(ptr, layout, new_size) }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static ALLOCATOR: CountingAlloc = CountingAlloc;

fn per_round(before: usize) -> usize {
    (ALLOCATIONS.load(Ordering::Relaxed) - before) / ROUNDS
}

#[test]
fn allocations_per_query_and_per_write() {
    // Arrange
    let runtime = tokio::runtime::Builder::new_current_thread()
        .build()
        .expect("runtime");
    runtime.block_on(async {
        let backend = DefaultBackend::open(":memory:", READ_POOL_SIZE)
            .await
            .expect("open");
        backend
            .execute_batch("CREATE TABLE t (id INTEGER PRIMARY KEY, v TEXT)")
            .await
            .expect("create");
        let params = [Value::Int(1)];

        // Act
        let before = ALLOCATIONS.load(Ordering::Relaxed);
        for _ in 0..ROUNDS {
            backend
                .query("SELECT ?1", &params)
                .await
                .expect("query");
        }
        let per_query = per_round(before);

        let before = ALLOCATIONS.load(Ordering::Relaxed);
        for _ in 0..ROUNDS {
            backend
                .execute("INSERT OR REPLACE INTO t (id, v) VALUES (1, 'a')", &[])
                .await
                .expect("execute");
        }
        let per_execute = per_round(before);

        let before = ALLOCATIONS.load(Ordering::Relaxed);
        for _ in 0..ROUNDS {
            let mut tx = backend.begin().await.expect("begin");
            tx.execute("INSERT OR REPLACE INTO t (id, v) VALUES (1, 'a')", &[])
                .await
                .expect("tx execute");
            tx.commit().await.expect("commit");
        }
        let per_write_tx = per_round(before);

        // Assert
        println!(
            "allocations per query: {per_query}, per execute: {per_execute}, per write transaction: {per_write_tx}"
        );
        assert!(per_query <= MAX_PER_QUERY, "query: {per_query}");
        assert!(per_execute <= MAX_PER_EXECUTE, "execute: {per_execute}");
        assert!(per_write_tx <= MAX_PER_WRITE_TX, "write tx: {per_write_tx}");
    });
}
