// SPDX-License-Identifier: Apache-2.0
//! The extraction part inside whole runs, on real database and log files,
//! driven through `consolidate()`.

use liam_daemon::consolidation::hooks::ConsolidationHookSet;
use liam_daemon::consolidation::shared_store::SharedStore;
use liam_log::reader::{LogReader, SequentialScanReader};
use liam_log::LogOffset;
use liam_store::{ExtractorName, Fact, RebuildMode, FOREVER};

use super::*;
use crate::config::ExtractionConfig;
use crate::extraction::hooks::ExtractionHooks;

const CLIENT: &str = "claude-code";
const SHORT_EVENT_CHARS: usize = 5;
const FACT_LIMIT: usize = 10;
/// Far past any record the tests write.
const BUMPED_INDEX: u64 = 1_000_000;
const ALL_LIVE: Millis = Millis(FOREVER.0 - 1);

fn done(manifest: &RunManifest, step: &str) -> bool {
    manifest.completed_steps.iter().any(|done| done == step)
}

fn client_note(text: &str) -> NewNode {
    NewNode::now("fact", text, "").with_producer(CLIENT)
}

/// The extraction part over the harness's files.
fn extraction_part(harness: &Harness, config: ExtractionConfig) -> ExtractionHooks {
    let log_dir = log_dir_in(&harness.root);
    ExtractionHooks {
        config: ExtractionConfig {
            enabled: true,
            min_event_chars: SHORT_EVENT_CHARS,
            ..config
        },
        reader: Arc::new(SequentialScanReader::local(&log_dir).unwrap()),
    }
}

fn hooks_of(part: ExtractionHooks) -> ConsolidationHookSet {
    ConsolidationHookSet {
        extraction: Some(Arc::new(part)),
        ..Default::default()
    }
}

/// A store with one note that mentions nobody, so the run has a probe.
async fn seeded(harness: &Harness) -> MemoryServer {
    harness.server(filled(harness).await)
}

async fn filled(harness: &Harness) -> DefaultGraph {
    let (store, _clock) = harness.store_at(Millis(1000)).await;
    let probed = NewNode::now("fact", "kept", "a fact that stays").with_producer(CLIENT);
    store.insert(probed).await.unwrap();
    store
}

async fn rules_cursor_of(store: &DefaultGraph) -> Option<LogOffset> {
    store.extraction_cursor(ExtractorName::Rules).await.unwrap()
}

/// Reads the log as usual, except that on one scan it first moves the rules
/// cursor ahead of anything the run will finish, as another writer would.
struct CursorBumpingReader {
    inner: SequentialScanReader,
    store: Arc<SharedStore>,
    to: LogOffset,
    scans: AtomicUsize,
}

impl LogReader for CursorBumpingReader {
    fn scan(&self, from: Option<LogOffset>) -> liam_log::reader::LogStream {
        self.inner.scan(from)
    }

    fn scan_through(
        &self,
        from: Option<LogOffset>,
        through: LogOffset,
    ) -> liam_log::reader::LogStream {
        let (store, to, inner) = (self.store.clone(), self.to, self.inner.clone());
        let bumps = self.scans.fetch_add(1, Ordering::SeqCst) == 0;
        let bump_then_read = async move {
            if bumps {
                store
                    .get()
                    .await
                    .unwrap()
                    .advance_extraction_cursor(ExtractorName::Rules, to)
                    .await
                    .unwrap();
            }
            inner.scan_through(from, through)
        };
        Box::pin(futures_util::StreamExt::flatten(
            futures_util::stream::once(bump_then_read),
        ))
    }
}

mod rules;
mod startup;
