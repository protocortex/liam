// SPDX-License-Identifier: Apache-2.0
//! The ranking log's write path: recalls and the signals that follow them are
//! queued without waiting, then one task turns them into rows and writes them.

use std::collections::{HashSet, VecDeque};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};

use async_trait::async_trait;
use liam_daemon::consolidation::shared_store::SharedStore;
use liam_daemon::lexical::terms;
use liam_store::{
    ExplainedHit, Millis, NodeId, RankingLogCounts, RankingRecall, RankingRow, RankingSignal,
    SignalSource,
};
use tokio::sync::mpsc;
use tokio::task::JoinHandle;
use tokio_util::sync::CancellationToken;

use crate::config::RankingConfig;
use crate::mcp::feedback::Throttle;

/// Messages the queue holds before a new one is dropped.
pub const QUEUE_CAPACITY: usize = 32;
/// Most recent recall ids a connection keeps.
pub const RECENT_RECALL_LIMIT: usize = 32;
/// How long a recall stays recent.
pub const RECENT_RECALL_MAX_AGE: Duration = Duration::from_secs(30 * 60);

/// The version of the feature set a row holds, so a trainer can tell rows apart.
pub const FEATURE_VERSION: u32 = 1;

/// Save signals one producer may send in an hour, `replaced` and `linked`
/// together.
pub const SAVE_SIGNALS_PER_PRODUCER_PER_HOUR: u32 = 240;

/// How often the task prunes, besides at start and after a run of recalls.
pub const PRUNE_PERIOD: Duration = Duration::from_secs(60 * 60);
/// Recalls written between two prunes.
pub const PRUNE_EVERY_RECALLS: u64 = 1_000;

/// What the task needs of the store.
#[async_trait]
pub trait RankingSink: Send + Sync {
    async fn put_ranking_recall(&self, recall: &RankingRecall) -> liam_store::Result<u64>;
    async fn put_ranking_signal(&self, signal: &RankingSignal) -> liam_store::Result<bool>;
    async fn prune_ranking_log(&self, before: Millis, max_rows: u64) -> liam_store::Result<u64>;
    async fn ranking_log_counts(&self) -> liam_store::Result<RankingLogCounts>;
}

#[async_trait]
impl RankingSink for SharedStore {
    async fn put_ranking_recall(&self, recall: &RankingRecall) -> liam_store::Result<u64> {
        let store = self.get().await.map_err(unavailable)?;
        store.put_ranking_recall(recall).await
    }

    async fn put_ranking_signal(&self, signal: &RankingSignal) -> liam_store::Result<bool> {
        let store = self.get().await.map_err(unavailable)?;
        store.put_ranking_signal(signal).await
    }

    async fn prune_ranking_log(&self, before: Millis, max_rows: u64) -> liam_store::Result<u64> {
        let store = self.get().await.map_err(unavailable)?;
        store.prune_ranking_log(before, max_rows).await
    }

    async fn ranking_log_counts(&self) -> liam_store::Result<RankingLogCounts> {
        let store = self.get().await.map_err(unavailable)?;
        store.ranking_log_counts().await
    }
}

fn unavailable(error: anyhow::Error) -> liam_store::Error {
    liam_store::Error::Backend(error.to_string())
}

/// How long the log is kept.
#[derive(Clone, Copy, Debug)]
pub struct RankingLimits {
    pub retention_days: u32,
    pub max_rows: u32,
}

/// What the task did, for the caller and for tests.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RankingLogReport {
    pub recalls_written: u64,
    /// Recalls and signals dropped because the queue was full or closed.
    pub dropped: u64,
}

/// Reads the queue and writes each recall and signal to the store.
pub struct RankingLogTask {
    queue: RankingQueue,
    sink: Arc<dyn RankingSink>,
    limits: RankingLimits,
    /// A sender kept so that the queue does not close while the task only
    /// prunes.
    held_open: Option<RankingLog>,
}

impl RankingLogTask {
    pub fn new(queue: RankingQueue, sink: Arc<dyn RankingSink>, limits: RankingLimits) -> Self {
        Self {
            queue,
            sink,
            limits,
            held_open: None,
        }
    }

    /// Runs until `stop` is cancelled or every sender is gone, then writes what
    /// is queued and ends.
    pub async fn run(mut self, stop: CancellationToken) -> RankingLogReport {
        let mut report = RankingLogReport::default();
        let mut since_prune = 0;
        self.prune_and_log("start").await;
        let mut ticks =
            tokio::time::interval_at(tokio::time::Instant::now() + PRUNE_PERIOD, PRUNE_PERIOD);
        ticks.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
        loop {
            tokio::select! {
                () = stop.cancelled() => break,
                _ = ticks.tick() => self.prune_and_log("hourly").await,
                message = self.queue.receiver.recv() => {
                    let Some(message) = message else { break };
                    self.handle(message, &mut report, &mut since_prune).await;
                }
            }
        }
        self.queue.receiver.close();
        while let Some(message) = self.queue.receiver.recv().await {
            self.handle(message, &mut report, &mut since_prune).await;
        }
        report.dropped = self.queue.dropped.load(Ordering::Relaxed);
        if report.dropped > 0 {
            tracing::warn!(
                dropped = report.dropped,
                "ranking log messages were not written because the queue was full"
            );
        }
        report
    }

    async fn handle(
        &self,
        message: LogMessage,
        report: &mut RankingLogReport,
        since_prune: &mut u64,
    ) {
        match message {
            LogMessage::Recall(recall) => {
                self.write_and_count(&recall, report, since_prune).await;
            }
            LogMessage::Signal(signal) => self.write_signal(&signal).await,
            LogMessage::Signals(signals) => {
                for signal in &signals {
                    self.write_signal(signal).await;
                }
            }
        }
    }

    /// Writes one signal. The warning holds no names or store error text.
    async fn write_signal(&self, signal: &RankingSignal) {
        if self.sink.put_ranking_signal(signal).await.is_err() {
            tracing::warn!(
                source = signal.source.as_str(),
                "ranking log: a signal was not written"
            );
        }
    }

    async fn write_and_count(
        &self,
        recall: &LoggedRecall,
        report: &mut RankingLogReport,
        since_prune: &mut u64,
    ) {
        match self.write(recall).await {
            Ok(_) => {
                report.recalls_written += 1;
                *since_prune += 1;
            }
            Err(warning) => tracing::warn!("{warning}"),
        }
        if *since_prune >= PRUNE_EVERY_RECALLS {
            *since_prune = 0;
            self.prune_and_log("after recalls").await;
        }
    }

    /// Writes one recall and returns how many rows were stored. The error is the
    /// warning to log, which holds no query text, names or content: a store
    /// error can quote the statement's values, so only the recall id is kept.
    async fn write(&self, recall: &LoggedRecall) -> Result<u64, String> {
        let rows: Vec<RankingRow> = recall
            .hits
            .iter()
            .enumerate()
            .map(|(position, hit)| RankingRow {
                shown: position < recall.shown,
                ..features(&recall.query, hit, recall.at)
            })
            .collect();
        let expected = rows.len() as u64;
        let stored = RankingRecall {
            recall_id: recall.recall_id.clone(),
            at: recall.at,
            feature_version: FEATURE_VERSION,
            vector_used: recall.vector_used,
            filtered: recall.filtered,
            query_terms: query_term_count(&recall.query),
            rows,
        };
        let written = self
            .sink
            .put_ranking_recall(&stored)
            .await
            .map_err(|_| format!("ranking log: recall {} was not written", recall.recall_id))?;
        if written < expected {
            tracing::debug!(
                recall_id = %recall.recall_id,
                expected,
                written,
                "some ranked memories were deleted before the recall was logged"
            );
        }
        Ok(written)
    }

    async fn prune_and_log(&self, when: &'static str) {
        match self.prune_once(Millis::now()).await {
            Ok(line) => tracing::info!(when, "{line}"),
            Err(error) => tracing::warn!(when, %error, "the ranking log could not be pruned"),
        }
    }

    /// Prunes the log and returns the info line that reports what it holds.
    async fn prune_once(&self, now: Millis) -> liam_store::Result<String> {
        let before = Millis(
            now.0
                .saturating_sub(Millis::days(i64::from(self.limits.retention_days)).0),
        );
        let removed = self
            .sink
            .prune_ranking_log(before, u64::from(self.limits.max_rows))
            .await?;
        let counts = self.sink.ranking_log_counts().await?;
        Ok(format!(
            "ranking log pruned: removed {removed} rows; holds {} recalls and {} rows; \
             {} recalls with a signal ({} verdict, {} replaced, {} linked)",
            counts.recalls,
            counts.rows,
            counts.recalls_with_signal,
            counts.recalls_with_verdict,
            counts.recalls_with_replaced,
            counts.recalls_with_linked,
        ))
    }
}

/// Builds the task for `config`, and the log the server queues recalls with.
/// With `log_examples` off there is no log, and the task only prunes.
pub fn start(
    config: &RankingConfig,
    sink: Arc<dyn RankingSink>,
) -> (Option<RankingLog>, RankingLogTask) {
    let limits = RankingLimits {
        retention_days: config.log_retention_days,
        max_rows: config.log_max_rows,
    };
    let (log, queue) = RankingLog::new(QUEUE_CAPACITY);
    let mut task = RankingLogTask::new(queue, sink, limits);
    if config.log_examples {
        (Some(log), task)
    } else {
        task.held_open = Some(log);
        (None, task)
    }
}

/// A running task and what stops it.
pub struct RankingLogRun {
    task: JoinHandle<RankingLogReport>,
    stop: CancellationToken,
}

impl RankingLogRun {
    pub fn start(task: RankingLogTask) -> Self {
        let stop = CancellationToken::new();
        let task = tokio::spawn(task.run(stop.clone()));
        Self { task, stop }
    }

    #[cfg(test)]
    fn is_finished(&self) -> bool {
        self.task.is_finished()
    }

    /// Stops the task after it writes what is queued, waiting up to `deadline`.
    /// Call it once the requests have drained, so their recalls are queued.
    pub async fn stop(self, deadline: Duration) {
        self.stop.cancel();
        match tokio::time::timeout(deadline, self.task).await {
            Ok(Ok(report)) => tracing::debug!(
                recalls_written = report.recalls_written,
                dropped = report.dropped,
                "the ranking log stopped"
            ),
            Ok(Err(error)) => tracing::error!(%error, "the ranking log task ended abnormally"),
            Err(_) => {
                tracing::warn!("the ranking log is still writing; queued recalls are lost at exit");
            }
        }
    }
}

/// What the queue carries, in the order it was sent, so a recall is stored
/// before the signals that follow it.
pub enum LogMessage {
    Recall(LoggedRecall),
    Signal(RankingSignal),
    /// The signals of one save, which take one place in the queue.
    Signals(Vec<RankingSignal>),
}

/// One recall on its way to the log, with the time and id its caller gave it.
pub struct LoggedRecall {
    pub recall_id: String,
    pub at: Millis,
    pub vector_used: bool,
    pub filtered: bool,
    pub query: String,
    /// How many of the first hits the reply showed.
    pub shown: usize,
    pub hits: Vec<ExplainedHit>,
}

/// The sending end of the queue, and the recent recall ids of one connection.
pub struct RankingLog {
    sender: mpsc::Sender<LogMessage>,
    dropped: Arc<AtomicU64>,
    recent: Mutex<VecDeque<(String, Instant)>>,
    /// The save signals each producer has sent this hour, shared by every clone.
    save_throttle: Arc<Mutex<Throttle>>,
}

/// The receiving end of the queue, with the count of messages it dropped.
pub struct RankingQueue {
    receiver: mpsc::Receiver<LogMessage>,
    dropped: Arc<AtomicU64>,
}

impl RankingLog {
    pub fn new(capacity: usize) -> (Self, RankingQueue) {
        let (sender, receiver) = mpsc::channel(capacity);
        let dropped = Arc::new(AtomicU64::new(0));
        let log = Self {
            sender,
            dropped: Arc::clone(&dropped),
            recent: Mutex::new(VecDeque::new()),
            save_throttle: Arc::new(Mutex::new(Throttle::new(
                SAVE_SIGNALS_PER_PRODUCER_PER_HOUR,
            ))),
        };
        (log, RankingQueue { receiver, dropped })
    }

    /// Queues `recall` without waiting. A full or closed queue drops it.
    pub fn send(&self, recall: LoggedRecall, now: Instant) {
        let recall_id = recall.recall_id.clone();
        if !self.try_send(LogMessage::Recall(recall)) {
            return;
        }
        let mut recent = self.recent_ids();
        recent.push_back((recall_id, now));
        while recent.len() > RECENT_RECALL_LIMIT {
            recent.pop_front();
        }
    }

    /// Queues one message with a signal for each of `nodes`, crediting this
    /// connection's recent recalls, unless `producer` has used its save
    /// signals for this hour. A save counts once however many nodes it names
    /// or sources it carries, and one with no recent recall or no node uses
    /// none of the limit.
    pub fn send_save_signals(
        &self,
        producer: &str,
        nodes: Vec<(NodeId, SignalSource)>,
        at: Millis,
        now: Instant,
    ) {
        let recall_ids = self.recent(now);
        if nodes.is_empty() || recall_ids.is_empty() {
            return;
        }
        let admitted = self
            .save_throttle
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .admit(producer, now);
        if admitted.is_err() {
            return;
        }
        let signals = nodes
            .into_iter()
            .map(|(node_id, source)| RankingSignal {
                node_id,
                source,
                at,
                recall_ids: recall_ids.clone(),
            })
            .collect();
        self.try_send(LogMessage::Signals(signals));
    }

    /// Queues a signal for `node_id`, crediting this connection's recent
    /// recalls, without waiting. Nothing is queued when there are none, and a
    /// full or closed queue drops it.
    pub fn send_signal(&self, node_id: NodeId, source: SignalSource, at: Millis, now: Instant) {
        let recall_ids = self.recent(now);
        if recall_ids.is_empty() {
            return;
        }
        self.try_send(LogMessage::Signal(RankingSignal {
            node_id,
            source,
            at,
            recall_ids,
        }));
    }

    /// Returns whether the message was queued, and counts it if not.
    fn try_send(&self, message: LogMessage) -> bool {
        let queued = self.sender.try_send(message).is_ok();
        if !queued {
            self.dropped.fetch_add(1, Ordering::Relaxed);
        }
        queued
    }

    /// The ids of the recalls this connection queued recently.
    pub fn recent(&self, now: Instant) -> Vec<String> {
        let mut recent = self.recent_ids();
        while let Some((_, queued_at)) = recent.front() {
            if now.saturating_duration_since(*queued_at) < RECENT_RECALL_MAX_AGE {
                break;
            }
            recent.pop_front();
        }
        recent.iter().map(|(id, _)| id.clone()).collect()
    }

    /// Messages dropped so far, by this log and every clone of it.
    #[cfg(test)]
    pub fn dropped(&self) -> u64 {
        self.dropped.load(Ordering::Relaxed)
    }

    fn recent_ids(&self) -> MutexGuard<'_, VecDeque<(String, Instant)>> {
        // A panic while listing ids leaves the list at worst an id off.
        self.recent.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

/// A clone shares the queue, the drop count and the save limit, but starts with
/// no recent recalls, because those belong to one connection.
impl Clone for RankingLog {
    fn clone(&self) -> Self {
        Self {
            sender: self.sender.clone(),
            dropped: Arc::clone(&self.dropped),
            recent: Mutex::new(VecDeque::new()),
            save_throttle: Arc::clone(&self.save_throttle),
        }
    }
}

fn distinct_terms(text: &str) -> HashSet<String> {
    terms(text).into_iter().collect()
}

/// How many distinct terms the query holds.
pub fn query_term_count(query: &str) -> usize {
    distinct_terms(query).len()
}

/// The features of one ranked hit at recall time `at`. `shown` is left off for
/// the caller, which knows how many hits the reply held.
pub fn features(query: &str, hit: &ExplainedHit, at: Millis) -> RankingRow {
    let content = hit.hit.retrieved.as_text();
    let in_hit = distinct_terms(&format!("{} {content}", hit.hit.label));
    let matched_terms = distinct_terms(query).intersection(&in_hit).count();
    RankingRow {
        node_id: hit.hit.id.clone(),
        shown: false,
        expanded: hit.expanded,
        lexical_rank: hit.lexical_rank,
        vector_rank: hit.vector_rank,
        cold_rank: hit.cold_rank,
        bm25: hit.bm25,
        vector_similarity: hit.vector_similarity,
        rrf: hit.rrf,
        feedback: hit.feedback,
        confidence: hit.confidence,
        score: hit.hit.score,
        age_ms: at.0.saturating_sub(hit.valid_from.0),
        content_chars: content.chars().count(),
        matched_terms,
    }
}

#[cfg(test)]
mod store_tests;
#[cfg(test)]
mod tests;
