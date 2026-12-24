// SPDX-License-Identifier: Apache-2.0
//! Idle and peak resident memory of a store at a fixed size.
//!
//! Each ignored test fills a store with synthetic vectors, then prints one
//! `rss_eval` line that `ci/check-rss.sh` compares with the ceiling stored in
//! `ci/eval-ceilings.toml`. The peak is the process high-water mark, so each
//! measurement needs its own process: CI runs the test three times.
//!
//! ```text
//! cargo test --release -p liam-daemon --lib -- --ignored --exact --nocapture \
//!     retrieval_eval::rss_eval::rss_at_2k
//! ```

use sysinfo::{get_current_pid, ProcessesToUpdate, System};

use super::scale_probe::filled_store;

/// Width of the shipped embedder, so the vectors weigh what real ones do.
const DIMS: usize = 768;

const SIZE_2K: usize = 2_000;
const SIZE_100K: usize = 100_000;

/// Prefix of the line the check script reads. The script and this module
/// must agree on it and on the field names.
const REPORT_PREFIX: &str = "rss_eval";

/// `ru_maxrss` counts bytes on macOS and kilobytes elsewhere.
#[cfg(target_os = "macos")]
const MAXRSS_UNIT_BYTES: u64 = 1;
#[cfg(not(target_os = "macos"))]
const MAXRSS_UNIT_BYTES: u64 = 1_024;

/// Resident memory of this process now, in bytes.
fn current_rss_bytes() -> u64 {
    let pid = get_current_pid().expect("the platform reports the current pid");
    let mut system = System::new().expect("the platform reports system information");
    system.refresh_processes(ProcessesToUpdate::Some(&[pid]), true);
    system
        .process(pid)
        .expect("the current process is listed")
        .memory()
}

/// Highest resident memory of this process so far, in bytes.
fn peak_rss_bytes() -> u64 {
    // SAFETY: `getrusage` writes into the zeroed struct we own and reads
    // nothing else.
    let usage = unsafe {
        let mut usage: libc::rusage = std::mem::zeroed();
        let status = libc::getrusage(libc::RUSAGE_SELF, &mut usage);
        assert_eq!(status, 0, "getrusage failed");
        usage
    };
    u64::try_from(usage.ru_maxrss).expect("ru_maxrss is not negative") * MAXRSS_UNIT_BYTES
}

fn report_line(size: usize, idle: u64, peak: u64) -> String {
    format!("{REPORT_PREFIX} size={size} idle_bytes={idle} peak_bytes={peak}")
}

/// Fills a store, lets it settle, and prints the report line.
async fn measure(size: usize) {
    let dir = tempfile::tempdir().expect("temp dir");
    let database = dir.path().join("rss.db");
    let store = filled_store(&database, DIMS, size, true).await;
    let idle = current_rss_bytes();
    let peak = peak_rss_bytes();
    println!("{}", report_line(size, idle, peak));
    drop(store);
}

#[tokio::test]
#[ignore = "fills a 2k store; gates every pull request through ci/check-rss.sh"]
async fn rss_at_2k() {
    measure(SIZE_2K).await;
}

#[tokio::test]
#[ignore = "fills a 100k store, which takes minutes; runs nightly and by hand"]
async fn rss_at_100k() {
    measure(SIZE_100K).await;
}

#[cfg(test)]
mod tests {
    use super::*;

    const TOUCHED_BYTES: usize = 64 * 1_024 * 1_024;

    #[test]
    fn the_process_reports_non_zero_current_and_peak_memory() {
        // Arrange
        // Act
        let current = current_rss_bytes();
        let peak = peak_rss_bytes();

        // Assert
        assert!(current > 0, "{current}");
        assert!(peak >= current / 2, "peak {peak} current {current}");
    }

    #[test]
    fn touching_memory_never_lowers_the_peak() {
        // Arrange
        let before = peak_rss_bytes();

        // Act
        let buffer = vec![1u8; TOUCHED_BYTES];
        std::hint::black_box(&buffer);
        let after = peak_rss_bytes();

        // Assert
        assert!(after >= before, "before {before} after {after}");
        assert!(current_rss_bytes() >= TOUCHED_BYTES as u64 / 2);
    }

    #[test]
    fn the_report_line_names_size_idle_and_peak() {
        // Arrange
        // Act
        let line = report_line(SIZE_2K, 10, 20);

        // Assert
        assert_eq!(line, "rss_eval size=2000 idle_bytes=10 peak_bytes=20");
    }
}
