// SPDX-License-Identifier: Apache-2.0
//! Counting the tracing events one test provoked, by level, for one target.
//! The subscriber is scoped to the calling thread, so a test runs on a
//! current-thread runtime and keeps the guard alive for its whole body.

use std::sync::{Arc, Mutex};

use tracing::subscriber::DefaultGuard;
use tracing::{Event, Level, Subscriber};
use tracing_subscriber::layer::{Context, SubscriberExt};
use tracing_subscriber::Layer;

/// The levels of the events seen on the target, in the order they fired.
#[derive(Clone, Default)]
pub struct EventCounts(Arc<Mutex<Vec<Level>>>);

impl EventCounts {
    pub fn at(&self, level: Level) -> usize {
        self.0
            .lock()
            .expect("event list lock poisoned")
            .iter()
            .filter(|seen| **seen == level)
            .count()
    }
}

struct TargetLayer {
    target: &'static str,
    seen: EventCounts,
}

impl<S: Subscriber> Layer<S> for TargetLayer {
    fn on_event(&self, event: &Event<'_>, _ctx: Context<'_, S>) {
        if event.metadata().target() == self.target {
            self.seen
                .0
                .lock()
                .expect("event list lock poisoned")
                .push(*event.metadata().level());
        }
    }
}

/// Starts counting the events logged on `target` by this thread. Drop the guard
/// to stop.
pub fn count_events(target: &'static str) -> (EventCounts, DefaultGuard) {
    let seen = EventCounts::default();
    let subscriber = tracing_subscriber::registry().with(TargetLayer {
        target,
        seen: seen.clone(),
    });
    (seen, tracing::subscriber::set_default(subscriber))
}
