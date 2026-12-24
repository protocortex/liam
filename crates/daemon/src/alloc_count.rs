// SPDX-License-Identifier: Apache-2.0
//! A global allocator that counts the allocations of the thread that asks,
//! so a test can state how many one operation makes. Counting is per thread
//! so tests running in parallel do not add to each other's totals.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

thread_local! {
    static COUNT: Cell<usize> = const { Cell::new(0) };
}

pub struct CountingAlloc;

fn bump() {
    // `try_with` because the allocator also runs while a thread is starting
    // or ending, when its thread-local storage is not usable.
    let _ = COUNT.try_with(|count| count.set(count.get() + 1));
}

// SAFETY: every call is forwarded unchanged to the system allocator, so its
// contract holds as the caller gave it.
unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        bump();
        unsafe { System.alloc(layout) }
    }
    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        bump();
        unsafe { System.alloc_zeroed(layout) }
    }
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        bump();
        unsafe { System.realloc(ptr, layout, new_size) }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
}

/// The allocations this thread has made so far.
pub fn allocations() -> usize {
    COUNT.with(Cell::get)
}
