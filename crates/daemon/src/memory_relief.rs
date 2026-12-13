// SPDX-License-Identifier: Apache-2.0
//! Hands memory the daemon has freed back to the operating system.

/// Returns freed heap pages to the OS, behind a trait so a test can record
/// that it ran.
pub trait FreedMemory: Send + Sync + 'static {
    fn release(&self);
}

/// Runs `relief` on a blocking thread, since a release can take long enough to stall a worker.
pub async fn release_off_thread(relief: std::sync::Arc<dyn FreedMemory>) {
    if let Err(error) = tokio::task::spawn_blocking(move || relief.release()).await {
        tracing::warn!(%error, "the memory release ended abnormally");
    }
}

/// Asks the system allocator to give back the pages it holds but no longer uses.
/// A no-op on targets without a call for it.
pub struct SystemAllocator;

/// Release as much as possible, with no pad kept back for later growth.
#[cfg(any(target_os = "macos", all(target_os = "linux", target_env = "gnu")))]
const RELEASE_ALL: usize = 0;

#[cfg(target_os = "macos")]
unsafe extern "C" {
    // libc has no binding for this one. A null zone means every zone.
    fn malloc_zone_pressure_relief(zone: *mut std::ffi::c_void, goal: usize) -> usize;
}

impl FreedMemory for SystemAllocator {
    fn release(&self) {
        #[cfg(target_os = "macos")]
        {
            // SAFETY: a null zone is documented to mean all zones, and no pointer is dereferenced.
            let freed = unsafe { malloc_zone_pressure_relief(std::ptr::null_mut(), RELEASE_ALL) };
            tracing::debug!(freed, "returned freed pages to the system");
        }
        #[cfg(all(target_os = "linux", target_env = "gnu"))]
        {
            // SAFETY: malloc_trim takes only a pad size and is safe to call from any thread.
            let trimmed = unsafe { libc::malloc_trim(RELEASE_ALL) };
            tracing::debug!(trimmed, "returned freed pages to the system");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn releasing_through_the_system_allocator_returns() {
        // Arrange
        let allocator = SystemAllocator;

        // Act
        allocator.release();

        // Assert
        // Reaching this point means the allocator call returned.
    }
}
