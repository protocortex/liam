// SPDX-License-Identifier: Apache-2.0
//! Hands freed memory back to the system once a burst of requests has gone quiet.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Duration;

use tokio::task::JoinHandle;
use tokio::time::{interval_at, Instant};
use tokio_util::sync::CancellationToken;

use crate::memory_relief::{release_off_thread, FreedMemory};

/// How often the task looks for a finished burst.
pub const IDLE_RELEASE_CHECK: Duration = Duration::from_secs(5);

/// How long requests must stop before a burst counts as finished.
pub const IDLE_RELEASE_AFTER: Duration = Duration::from_secs(30);

/// When requests last arrived, kept on two atomics so a request pays no lock.
/// Times are milliseconds since the epoch the value was created at, so the
/// server and the task read one clock.
pub struct Activity {
    epoch: Instant,
    requests: AtomicU64,
    last_request_ms: AtomicU64,
}

impl Activity {
    pub fn new() -> Self {
        Self {
            epoch: Instant::now(),
            requests: AtomicU64::new(0),
            last_request_ms: AtomicU64::new(0),
        }
    }

    /// Notes that a request arrived now. The count is bumped last, with release
    /// ordering, so a reader that sees it also sees this request's time.
    pub fn touch(&self) {
        self.last_request_ms.store(self.now_ms(), Ordering::Relaxed);
        self.requests.fetch_add(1, Ordering::Release);
    }

    /// True when requests have arrived since the last true answer and the most
    /// recent one is at least `quiet` old. A true answer starts a new burst.
    pub fn take_burst(&self, quiet: Duration) -> bool {
        let seen = self.requests.load(Ordering::Acquire);
        if seen == 0 {
            return false;
        }
        let idle_ms = self
            .now_ms()
            .saturating_sub(self.last_request_ms.load(Ordering::Relaxed));
        idle_ms >= duration_ms(quiet) && self.end_burst(seen)
    }

    /// Resets the count only if it is still `seen`, so a request that arrived
    /// after the quiet check keeps its burst open.
    fn end_burst(&self, seen: u64) -> bool {
        self.requests
            .compare_exchange(seen, 0, Ordering::AcqRel, Ordering::Acquire)
            .is_ok()
    }

    pub fn request_count(&self) -> u64 {
        self.requests.load(Ordering::Acquire)
    }

    pub fn last_request_ms(&self) -> u64 {
        self.last_request_ms.load(Ordering::Relaxed)
    }

    fn now_ms(&self) -> u64 {
        duration_ms(self.epoch.elapsed())
    }
}

impl Default for Activity {
    fn default() -> Self {
        Self::new()
    }
}

fn duration_ms(duration: Duration) -> u64 {
    u64::try_from(duration.as_millis()).unwrap_or(u64::MAX)
}

/// Releases freed memory after each burst of requests, until `shutdown` is cancelled.
pub fn spawn_idle_release(
    activity: Arc<Activity>,
    relief: Arc<dyn FreedMemory>,
    shutdown: CancellationToken,
) -> JoinHandle<()> {
    tokio::spawn(async move {
        let mut checks = interval_at(Instant::now() + IDLE_RELEASE_CHECK, IDLE_RELEASE_CHECK);
        loop {
            tokio::select! {
                () = shutdown.cancelled() => break,
                _ = checks.tick() => {
                    if activity.take_burst(IDLE_RELEASE_AFTER) {
                        tracing::debug!("releasing freed memory after a burst of requests");
                        release_off_thread(Arc::clone(&relief)).await;
                    }
                }
            }
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::memory_relief::FreedMemory;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Arc;
    use std::time::Duration;
    use tokio::sync::Notify;
    use tokio::time::{advance, Instant};
    use tokio_util::sync::CancellationToken;

    const SETTLE_ROUNDS: usize = 10;

    #[derive(Default)]
    struct RecordingRelief {
        releases: AtomicUsize,
        released: Notify,
    }

    impl RecordingRelief {
        fn count(&self) -> usize {
            self.releases.load(Ordering::SeqCst)
        }
    }

    impl FreedMemory for RecordingRelief {
        fn release(&self) {
            self.releases.fetch_add(1, Ordering::SeqCst);
            self.released.notify_one();
        }
    }

    struct Running {
        activity: Arc<Activity>,
        relief: Arc<RecordingRelief>,
        shutdown: CancellationToken,
        task: tokio::task::JoinHandle<()>,
    }

    fn start() -> Running {
        let activity = Arc::new(Activity::new());
        let relief = Arc::new(RecordingRelief::default());
        let shutdown = CancellationToken::new();
        let task = spawn_idle_release(activity.clone(), relief.clone(), shutdown.clone());
        Running {
            activity,
            relief,
            shutdown,
            task,
        }
    }

    /// Moves the paused clock forward and lets the task run, for steps where
    /// no release is expected.
    async fn pass(time: Duration) {
        advance(time).await;
        for _ in 0..SETTLE_ROUNDS {
            tokio::task::yield_now().await;
        }
    }

    /// Moves the paused clock forward and waits for the release it triggers.
    async fn pass_until_released(time: Duration, relief: &RecordingRelief) {
        advance(time).await;
        relief.released.notified().await;
    }

    fn secs(n: u64) -> Duration {
        Duration::from_secs(n)
    }

    #[tokio::test(start_paused = true)]
    async fn a_burst_is_released_once_it_has_been_quiet_for_the_full_wait() {
        // Arrange
        let running = start();
        pass(secs(5)).await;
        for _ in 0..3 {
            running.activity.touch();
        }

        // Act
        pass(secs(25)).await;
        let at_30 = running.relief.count();
        pass_until_released(secs(5), &running.relief).await;
        let at_35 = running.relief.count();
        pass(secs(5)).await;
        let at_40 = running.relief.count();
        pass(secs(20)).await;
        let at_60 = running.relief.count();

        // Assert
        assert_eq!([at_30, at_35, at_40, at_60], [0, 1, 1, 1]);
    }

    #[tokio::test(start_paused = true)]
    async fn no_requests_means_no_release() {
        // Arrange
        let running = start();

        // Act
        for _ in 0..60 {
            pass(secs(5)).await;
        }

        // Assert
        assert_eq!(running.relief.count(), 0);
    }

    #[tokio::test(start_paused = true)]
    async fn steady_requests_hold_the_release_until_they_stop() {
        // Arrange
        let running = start();
        for _ in 0..12 {
            pass(secs(10)).await;
            running.activity.touch();
        }

        // Act
        pass(secs(25)).await;
        let before = running.relief.count();
        pass_until_released(secs(5), &running.relief).await;
        let after = running.relief.count();

        // Assert
        assert_eq!((before, after), (0, 1));
    }

    #[tokio::test(start_paused = true)]
    async fn the_task_ends_when_shutdown_is_cancelled() {
        // Arrange
        let running = start();

        // Act
        running.shutdown.cancel();

        // Assert
        running.task.await.expect("the task ends cleanly");
    }

    #[tokio::test(start_paused = true)]
    async fn a_burst_counts_as_over_at_exactly_the_quiet_period() {
        // Arrange
        let activity = Activity::new();
        activity.touch();
        let quiet = Duration::from_millis(30_000);
        advance(quiet - Duration::from_millis(1)).await;

        // Act
        let one_short = activity.take_burst(quiet);
        advance(Duration::from_millis(1)).await;
        let exact = activity.take_burst(quiet);
        let again = activity.take_burst(quiet);

        // Assert
        assert_eq!([one_short, exact, again], [false, true, false]);
    }

    #[tokio::test(start_paused = true)]
    async fn touching_records_the_count_and_the_time_since_the_epoch() {
        // Arrange
        let epoch = Instant::now();
        let activity = Activity::new();
        advance(Duration::from_millis(1_234)).await;

        // Act
        activity.touch();

        // Assert
        assert_eq!(activity.request_count(), 1);
        assert_eq!(
            activity.last_request_ms(),
            u64::try_from(epoch.elapsed().as_millis()).unwrap()
        );
    }

    #[test]
    fn a_request_after_the_quiet_check_keeps_the_burst_open() {
        // Arrange
        let activity = Activity::new();
        activity.touch();
        let seen = activity.request_count();
        activity.touch();

        // Act
        let ended = activity.end_burst(seen);

        // Assert
        assert_eq!((ended, activity.request_count()), (false, 2));
    }
}
