// SPDX-License-Identifier: Apache-2.0
//! When a consolidation run hands freed memory back to the system.

use std::sync::Mutex;

use liam_store::Millis;

use super::*;
use crate::metrics::alerts::Alert;
use crate::metrics::sink::{MemorySink, MetricsSink, Sample, Snapshot};

const MIN_PAIRS: usize = 2;

#[derive(Debug, PartialEq)]
enum Event {
    Release,
    Sample,
}

type Events = Arc<Mutex<Vec<Event>>>;

/// Appends a release to the shared event list.
struct RecordingRelief(Events);

impl FreedMemory for RecordingRelief {
    fn release(&self) {
        self.0.lock().unwrap().push(Event::Release);
    }
}

/// Appends each sample to the shared event list, then keeps it.
struct RecordingSink {
    events: Events,
    inner: Arc<MemorySink>,
}

impl MetricsSink for RecordingSink {
    fn record(&self, sample: Sample) {
        self.events.lock().unwrap().push(Event::Sample);
        self.inner.record(sample);
    }

    fn set_alerts(&self, alerts: Vec<Alert>) {
        self.inner.set_alerts(alerts);
    }

    fn snapshot(&self) -> Snapshot {
        self.inner.snapshot()
    }
}

fn releases(events: &Events) -> usize {
    let events = events.lock().unwrap();
    events
        .iter()
        .filter(|event| **event == Event::Release)
        .count()
}

#[tokio::test]
async fn a_finished_run_releases_freed_memory_once() {
    // Arrange
    let harness = Harness::new();
    let (store, _clock) = harness.store_at(Millis(1000)).await;
    let server = harness.server(store);
    let events = Events::default();
    let job = harness.job_relieving(
        &server,
        honest(),
        None,
        ConsolidationHookSet::default(),
        None,
        Arc::new(RecordingRelief(events.clone())),
    );

    // Act
    let result = job.run_now().await;

    // Assert
    assert!(result.is_ok(), "{result:?}");
    assert_eq!(releases(&events), 1);
}

#[tokio::test]
async fn a_failed_run_releases_freed_memory_once() {
    // Arrange
    let harness = Harness::new();
    let (store, _clock) = harness.store_at(Millis(1000)).await;
    let server = harness.server(store);
    let events = Events::default();
    let job = harness.job_relieving(
        &server,
        honest(),
        None,
        ConsolidationHookSet::default(),
        None,
        Arc::new(RecordingRelief(events.clone())),
    );
    restore_failed_manifest(&harness);

    // Act
    let result = job.run_now().await;

    // Assert
    assert!(matches!(result, Err(RunNowError::Failed(_))), "{result:?}");
    assert_eq!(releases(&events), 1);
}

#[tokio::test]
async fn the_release_comes_before_the_run_reports_its_samples() {
    // Arrange
    let harness = Harness::new();
    let (store, _clock) = harness.store_at(Millis(1000)).await;
    let server = harness.server(store);
    let events = Events::default();
    let clock = Arc::new(FixedClock::new(Millis(1_000)));
    let sink = Arc::new(RecordingSink {
        events: events.clone(),
        inner: Arc::new(MemorySink::new(clock.clone())),
    });
    let metrics = Arc::new(Metrics::new(sink, clock, MIN_PAIRS));
    let job = harness.job_relieving(
        &server,
        honest(),
        None,
        ConsolidationHookSet::default(),
        Some(metrics),
        Arc::new(RecordingRelief(events.clone())),
    );

    // Act
    job.run_now().await.unwrap();

    // Assert
    let events = events.lock().unwrap();
    assert_eq!(events.first(), Some(&Event::Release));
    assert!(events.contains(&Event::Sample));
}
