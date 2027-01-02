// SPDX-License-Identifier: Apache-2.0
use std::sync::atomic::{AtomicBool, AtomicU64};
use std::sync::Mutex;

use liam_store::{
    Derivation, Error, ExplainedHit, Hit, Millis, NodeId, RankingRow, RankingSignal, RecordedHit,
    RecordedText, Retrieved, SignalSource,
};

use super::*;

const CAPACITY: usize = 1;
const SENTINEL: &str = "zebrafish";
const LIMITS: RankingLimits = RankingLimits {
    retention_days: 90,
    max_rows: 50_000,
};
const COUNTS: RankingLogCounts = RankingLogCounts {
    recalls: 11,
    rows: 22,
    recalls_with_verdict: 3,
    recalls_with_replaced: 4,
    recalls_with_linked: 5,
    recalls_with_signal: 6,
};
const PRUNED_ROWS: u64 = 7;
/// Enough turns of the scheduler for the task to run everything that is ready.
const SETTLE_YIELDS: usize = 20;

const RECALL_AT: Millis = Millis(10_000_000);
const SIGNAL_AT: Millis = Millis(10_500_000);
const KNOWN_SINCE: Millis = Millis(4_000_000);

fn explained(label: &str, content: &str) -> ExplainedHit {
    ExplainedHit {
        hit: Hit {
            id: NodeId::from_raw("node-1"),
            kind: "fact".to_string(),
            label: label.to_string(),
            retrieved: Retrieved::Recorded(RecordedHit {
                content: RecordedText::for_test(content),
                events: Vec::new(),
                derivation: Derivation::Recorded,
            }),
            attributes: serde_json::Value::Null,
            score: 0.75,
        },
        lexical_rank: Some(2),
        vector_rank: Some(5),
        cold_rank: Some(7),
        bm25: Some(1.5),
        vector_similarity: Some(0.25),
        rrf: 0.5,
        confidence: 0.875,
        decay: 1.0,
        valid_from: KNOWN_SINCE,
        expanded: true,
        feedback: 0.125,
    }
}

#[test]
fn a_repeated_query_word_counts_once_and_a_hit_holding_one_of_two_words_matches_one() {
    // Arrange
    let query = "Cargo cargo rustc";
    let hit = explained("build", "Cargo builds crates");

    // Act
    let terms = query_term_count(query);
    let row = features(query, &hit, RECALL_AT);

    // Assert
    assert_eq!(terms, 2);
    assert_eq!(row.matched_terms, 1);
}

#[test]
fn a_query_of_punctuation_only_has_no_terms_and_no_matches() {
    // Arrange
    let query = "?! ... -- , ;";
    let hit = explained("build", "Cargo builds crates");

    // Act
    let terms = query_term_count(query);
    let row = features(query, &hit, RECALL_AT);

    // Assert
    assert_eq!(terms, 0);
    assert_eq!(row.matched_terms, 0);
}

#[test]
fn every_column_of_the_row_comes_from_the_hit_and_the_recall_time() {
    // Arrange
    let hit = explained("build", "Cargo builds crates");

    // Act
    let row = features("cargo", &hit, RECALL_AT);

    // Assert
    assert_eq!(
        row,
        RankingRow {
            node_id: NodeId::from_raw("node-1"),
            shown: false,
            expanded: true,
            lexical_rank: Some(2),
            vector_rank: Some(5),
            cold_rank: Some(7),
            bm25: Some(1.5),
            vector_similarity: Some(0.25),
            rrf: 0.5,
            feedback: 0.125,
            confidence: 0.875,
            score: 0.75,
            age_ms: 6_000_000,
            content_chars: 19,
            matched_terms: 1,
        }
    );
}

#[test]
fn a_hit_from_the_keyword_arm_alone_leaves_the_vector_columns_null() {
    // Arrange
    let mut hit = explained("build", "Cargo builds crates");
    hit.vector_rank = None;
    hit.cold_rank = None;
    hit.vector_similarity = None;

    // Act
    let row = features("cargo", &hit, RECALL_AT);

    // Assert
    assert_eq!(row.lexical_rank, Some(2));
    assert_eq!(row.bm25, Some(1.5));
    assert_eq!(row.vector_rank, None);
    assert_eq!(row.vector_similarity, None);
}

#[test]
fn a_hit_from_the_vector_arm_alone_leaves_the_keyword_columns_null() {
    // Arrange
    let mut hit = explained("build", "Cargo builds crates");
    hit.lexical_rank = None;
    hit.bm25 = None;

    // Act
    let row = features("cargo", &hit, RECALL_AT);

    // Assert
    assert_eq!(row.lexical_rank, None);
    assert_eq!(row.bm25, None);
    assert_eq!(row.vector_rank, Some(5));
    assert_eq!(row.vector_similarity, Some(0.25));
}

fn recall(id: &str) -> LoggedRecall {
    LoggedRecall {
        recall_id: id.to_string(),
        at: RECALL_AT,
        vector_used: true,
        filtered: false,
        query: "cargo".to_string(),
        shown: 0,
        hits: vec![explained("build", "Cargo builds crates")],
    }
}

#[test]
fn a_full_queue_drops_the_recall_at_once_and_does_not_list_it_as_recent() {
    // Arrange
    let (log, _queue) = RankingLog::new(CAPACITY);
    let now = Instant::now();
    log.send(recall("first"), now);

    // Act
    log.send(recall("second"), now);

    // Assert
    assert_eq!(log.dropped(), 1);
    assert_eq!(log.recent(now), vec!["first".to_string()]);
}

#[test]
fn a_clone_starts_with_no_recent_recalls_and_writes_to_the_same_queue() {
    // Arrange
    let (log, mut queue) = RankingLog::new(QUEUE_CAPACITY);
    let now = Instant::now();
    log.send(recall("first"), now);

    // Act
    let clone = log.clone();
    clone.send(recall("second"), now);

    // Assert
    assert!(log.recent(now).contains(&"first".to_string()));
    assert_eq!(clone.recent(now), vec!["second".to_string()]);
    assert_eq!(next_recall_id(&mut queue), "first");
    assert_eq!(next_recall_id(&mut queue), "second");
}

#[test]
fn a_clone_counts_its_drops_with_the_original() {
    // Arrange
    let (log, _queue) = RankingLog::new(CAPACITY);
    let clone = log.clone();
    let now = Instant::now();
    log.send(recall("first"), now);

    // Act
    clone.send(recall("second"), now);

    // Assert
    assert_eq!(log.dropped(), 1);
    assert_eq!(clone.dropped(), 1);
}

#[test]
fn the_oldest_of_33_recalls_leaves_the_recent_list() {
    // Arrange
    let (log, _queue) = RankingLog::new(RECENT_RECALL_LIMIT + 1);
    let now = Instant::now();

    // Act
    for n in 0..=RECENT_RECALL_LIMIT {
        log.send(recall(&format!("recall-{n}")), now);
    }

    // Assert
    let recent = log.recent(now);
    assert_eq!(recent.len(), RECENT_RECALL_LIMIT);
    assert!(!recent.contains(&"recall-0".to_string()));
    assert!(recent.contains(&"recall-1".to_string()));
    assert!(recent.contains(&"recall-32".to_string()));
}

#[test]
fn a_recall_leaves_the_recent_list_at_30_minutes_by_the_instant_passed_in() {
    // Arrange
    let (log, _queue) = RankingLog::new(QUEUE_CAPACITY);
    let start = Instant::now();
    log.send(recall("old"), start);
    log.send(recall("young"), start + Duration::from_secs(1));
    let at_thirty = start + RECENT_RECALL_MAX_AGE;

    // Act
    let recent = log.recent(at_thirty);

    // Assert
    assert_eq!(recent, vec!["young".to_string()]);
}

#[test]
fn a_recall_a_second_short_of_30_minutes_stays_recent() {
    // Arrange
    let (log, _queue) = RankingLog::new(QUEUE_CAPACITY);
    let start = Instant::now();
    log.send(recall("old"), start);

    // Act
    let recent = log.recent(start + RECENT_RECALL_MAX_AGE - Duration::from_secs(1));

    // Assert
    assert_eq!(recent, vec!["old".to_string()]);
}

fn next_recall_id(queue: &mut RankingQueue) -> String {
    match queue.receiver.try_recv().unwrap() {
        LogMessage::Recall(recall) => recall.recall_id,
        LogMessage::Signal(_) | LogMessage::Signals(_) => {
            panic!("a signal where a recall was queued")
        }
    }
}

fn next_signal(queue: &mut RankingQueue) -> RankingSignal {
    match queue.receiver.try_recv().unwrap() {
        LogMessage::Signal(signal) => signal,
        LogMessage::Signals(mut batch) if batch.len() == 1 => batch.remove(0),
        LogMessage::Signals(_) | LogMessage::Recall(_) => {
            panic!("a recall or a batch where one signal was queued")
        }
    }
}

const VERDICT: SignalSource = SignalSource::Verdict { correct: true };

fn signal(log: &RankingLog, node: &str, now: Instant) {
    log.send_signal(NodeId::from_raw(node), VERDICT, SIGNAL_AT, now);
}

/// Records what it is given and can be told to fail.
#[derive(Default)]
struct StubSink {
    written: Mutex<Vec<RankingRecall>>,
    signals: Mutex<Vec<RankingSignal>>,
    failing_signals: AtomicU64,
    failing_writes: AtomicU64,
    failing_prune: AtomicBool,
    prunes: AtomicU64,
    prune_limits: Mutex<Vec<(Millis, u64)>>,
    counted: AtomicU64,
    error_text: String,
}

impl StubSink {
    fn written_ids(&self) -> Vec<String> {
        let written = self.written.lock().unwrap();
        written.iter().map(|r| r.recall_id.clone()).collect()
    }

    fn prunes(&self) -> u64 {
        self.prunes.load(Ordering::SeqCst)
    }
}

#[async_trait]
impl RankingSink for StubSink {
    async fn put_ranking_recall(&self, recall: &RankingRecall) -> liam_store::Result<u64> {
        let failing = self.failing_writes.load(Ordering::SeqCst);
        if failing > 0 {
            self.failing_writes.store(failing - 1, Ordering::SeqCst);
            return Err(Error::Backend(self.error_text.clone()));
        }
        self.written.lock().unwrap().push(recall.clone());
        Ok(recall.rows.len() as u64)
    }

    async fn put_ranking_signal(&self, signal: &RankingSignal) -> liam_store::Result<bool> {
        let failing = self.failing_signals.load(Ordering::SeqCst);
        if failing > 0 {
            self.failing_signals.store(failing - 1, Ordering::SeqCst);
            return Err(Error::Backend(self.error_text.clone()));
        }
        self.signals.lock().unwrap().push(signal.clone());
        Ok(true)
    }

    async fn prune_ranking_log(&self, before: Millis, max_rows: u64) -> liam_store::Result<u64> {
        self.prunes.fetch_add(1, Ordering::SeqCst);
        self.prune_limits.lock().unwrap().push((before, max_rows));
        if self.failing_prune.load(Ordering::SeqCst) {
            return Err(Error::Backend("prune failed".to_string()));
        }
        Ok(PRUNED_ROWS)
    }

    async fn ranking_log_counts(&self) -> liam_store::Result<RankingLogCounts> {
        self.counted.fetch_add(1, Ordering::SeqCst);
        Ok(COUNTS)
    }
}

fn task_over(sink: &Arc<StubSink>, capacity: usize) -> (RankingLog, RankingLogTask) {
    let (log, queue) = RankingLog::new(capacity);
    let task = RankingLogTask::new(queue, Arc::clone(sink) as Arc<dyn RankingSink>, LIMITS);
    (log, task)
}

async fn settle() {
    for _ in 0..SETTLE_YIELDS {
        tokio::task::yield_now().await;
    }
}

#[tokio::test]
async fn the_recall_after_a_failed_write_is_written() {
    // Arrange
    let sink = Arc::new(StubSink {
        failing_writes: AtomicU64::new(1),
        ..StubSink::default()
    });
    let (log, task) = task_over(&sink, QUEUE_CAPACITY);
    let now = Instant::now();
    log.send(recall("lost"), now);
    log.send(recall("kept"), now);
    drop(log);

    // Act
    let report = task.run(CancellationToken::new()).await;

    // Assert
    assert_eq!(sink.written_ids(), vec!["kept".to_string()]);
    assert_eq!(report.recalls_written, 1);
}

#[tokio::test(start_paused = true)]
async fn a_thousand_recalls_prune_once_beside_the_prune_at_start() {
    // Arrange
    let sink = Arc::new(StubSink::default());
    let (log, task) = task_over(&sink, 1_000);
    let now = Instant::now();
    for n in 0..1_000 {
        log.send(recall(&format!("recall-{n}")), now);
    }
    drop(log);

    // Act
    let report = task.run(CancellationToken::new()).await;

    // Assert
    assert_eq!(report.recalls_written, 1_000);
    assert_eq!(sink.prunes(), 2);
    assert_eq!(sink.counted.load(Ordering::SeqCst), 2);
}

#[tokio::test]
async fn the_prune_line_holds_what_was_removed_and_the_counts_the_sink_returned() {
    // Arrange
    let sink = Arc::new(StubSink::default());
    let (_log, task) = task_over(&sink, QUEUE_CAPACITY);

    // Act
    let line = task.prune_once(Millis(0)).await.unwrap();

    // Assert
    assert_eq!(
        line,
        "ranking log pruned: removed 7 rows; holds 11 recalls and 22 rows; \
         6 recalls with a signal (3 verdict, 4 replaced, 5 linked)"
    );
}

#[tokio::test(start_paused = true)]
async fn the_hourly_prune_waits_an_hour_and_skips_the_hours_it_missed() {
    // Arrange
    let sink = Arc::new(StubSink::default());
    let (log, task) = task_over(&sink, QUEUE_CAPACITY);
    let stop = CancellationToken::new();
    let handle = tokio::spawn(task.run(stop.clone()));

    // Act
    settle().await;
    let at_start = sink.prunes();
    tokio::time::advance(PRUNE_PERIOD - Duration::from_secs(1)).await;
    settle().await;
    let before_the_hour = sink.prunes();
    tokio::time::advance(Duration::from_secs(1)).await;
    settle().await;
    let at_the_hour = sink.prunes();
    tokio::time::advance(PRUNE_PERIOD * 3).await;
    settle().await;
    let after_a_gap = sink.prunes();
    stop.cancel();
    handle.await.unwrap();
    drop(log);

    // Assert
    assert_eq!(at_start, 1);
    assert_eq!(before_the_hour, 1);
    assert_eq!(at_the_hour, 2);
    assert_eq!(after_a_gap, 3);
}

#[tokio::test]
async fn a_failed_prune_warns_and_the_task_keeps_writing() {
    // Arrange
    let sink = Arc::new(StubSink {
        failing_prune: AtomicBool::new(true),
        ..StubSink::default()
    });
    let (log, task) = task_over(&sink, QUEUE_CAPACITY);
    log.send(recall("after"), Instant::now());
    drop(log);

    // Act
    let report = task.run(CancellationToken::new()).await;

    // Assert
    assert_eq!(sink.written_ids(), vec!["after".to_string()]);
    assert_eq!(report.recalls_written, 1);
    assert_eq!(sink.counted.load(Ordering::SeqCst), 0);
}

#[tokio::test]
async fn queued_recalls_are_written_at_stop_and_the_drops_are_reported() {
    // Arrange
    let sink = Arc::new(StubSink::default());
    let (log, task) = task_over(&sink, 2);
    let now = Instant::now();
    log.send(recall("one"), now);
    log.send(recall("two"), now);
    log.send(recall("three"), now);
    let stop = CancellationToken::new();
    stop.cancel();

    // Act
    let report = task.run(stop).await;

    // Assert
    assert_eq!(
        sink.written_ids(),
        vec!["one".to_string(), "two".to_string()]
    );
    assert_eq!(
        report,
        RankingLogReport {
            recalls_written: 2,
            dropped: 1
        }
    );
    log.send(recall("late"), now);
    assert_eq!(log.dropped(), 2);
}

#[tokio::test]
async fn a_failed_write_warns_without_the_query_names_content_or_the_error_text() {
    // Arrange
    let sink = Arc::new(StubSink {
        failing_writes: AtomicU64::new(1),
        error_text: format!("no such column near {SENTINEL}"),
        ..StubSink::default()
    });
    let (_log, task) = task_over(&sink, QUEUE_CAPACITY);
    let mut hit = explained(SENTINEL, &format!("{SENTINEL} content"));
    hit.hit.kind = SENTINEL.to_string();
    let message = LoggedRecall {
        query: format!("{SENTINEL} query"),
        hits: vec![hit],
        ..recall("recall-9")
    };

    // Act
    let warning = task.write(&message).await.unwrap_err();

    // Assert
    assert!(!warning.contains(SENTINEL), "{warning}");
    assert!(warning.contains("recall-9"), "{warning}");
}

#[tokio::test]
async fn the_task_writes_the_features_of_each_hit() {
    // Arrange
    let sink = Arc::new(StubSink::default());
    let (_log, task) = task_over(&sink, QUEUE_CAPACITY);

    // Act
    task.write(&recall("recall-1")).await.unwrap();

    // Assert
    let written = sink.written.lock().unwrap();
    let stored = &written[0];
    assert_eq!(stored.recall_id, "recall-1");
    assert_eq!(stored.at, RECALL_AT);
    assert_eq!(stored.feature_version, FEATURE_VERSION);
    assert!(stored.vector_used);
    assert!(!stored.filtered);
    assert_eq!(stored.query_terms, 1);
    assert_eq!(stored.rows.len(), 1);
    let row = &stored.rows[0];
    assert_eq!(row.age_ms, RECALL_AT.0 - KNOWN_SINCE.0);
    assert_eq!(row.matched_terms, 1);
    assert_eq!(row.content_chars, "Cargo builds crates".len());
    assert_eq!(row.lexical_rank, Some(2));
}

#[tokio::test]
async fn the_first_shown_hits_are_marked_shown_and_the_rest_are_not() {
    // Arrange
    const SHOWN: usize = 2;
    const HITS: usize = 3;
    let sink = Arc::new(StubSink::default());
    let (_log, task) = task_over(&sink, QUEUE_CAPACITY);
    let message = LoggedRecall {
        shown: SHOWN,
        hits: vec![explained("build", "Cargo builds crates"); HITS],
        ..recall("recall-2")
    };

    // Act
    task.write(&message).await.unwrap();

    // Assert
    let written = sink.written.lock().unwrap();
    let flags: Vec<bool> = written[0].rows.iter().map(|row| row.shown).collect();
    assert_eq!(flags, vec![true, true, false]);
}

#[test]
fn a_verdict_queues_with_the_recent_recall_ids_of_the_connection_and_the_given_time() {
    // Arrange
    let (log, mut queue) = RankingLog::new(QUEUE_CAPACITY);
    let now = Instant::now();
    log.send(recall("first"), now);
    log.send(recall("second"), now);
    next_recall_id(&mut queue);
    next_recall_id(&mut queue);

    // Act
    signal(&log, "node-1", now);

    // Assert
    let queued = next_signal(&mut queue);
    assert_eq!(queued.node_id, NodeId::from_raw("node-1"));
    assert_eq!(queued.source, VERDICT);
    assert_eq!(queued.at, SIGNAL_AT);
    assert_eq!(queued.recall_ids, vec!["first", "second"]);
}

#[test]
fn a_signal_with_no_recent_recall_queues_nothing_and_drops_nothing() {
    // Arrange
    let (log, mut queue) = RankingLog::new(QUEUE_CAPACITY);

    // Act
    signal(&log, "node-1", Instant::now());

    // Assert
    assert!(queue.receiver.try_recv().is_err());
    assert_eq!(log.dropped(), 0);
}

#[test]
fn a_signal_30_minutes_after_the_only_recall_queues_nothing() {
    // Arrange
    let (log, mut queue) = RankingLog::new(QUEUE_CAPACITY);
    let start = Instant::now();
    log.send(recall("old"), start);
    next_recall_id(&mut queue);

    // Act
    signal(&log, "node-1", start + RECENT_RECALL_MAX_AGE);

    // Assert
    assert!(queue.receiver.try_recv().is_err());
}

#[test]
fn a_recall_is_queued_before_the_signal_sent_after_it() {
    // Arrange
    let (log, mut queue) = RankingLog::new(QUEUE_CAPACITY);
    let now = Instant::now();

    // Act
    log.send(recall("first"), now);
    signal(&log, "node-1", now);

    // Assert
    assert_eq!(next_recall_id(&mut queue), "first");
    assert_eq!(next_signal(&mut queue).recall_ids, vec!["first"]);
}

#[test]
fn a_signal_on_a_full_queue_is_dropped_and_counted() {
    // Arrange
    let (log, _queue) = RankingLog::new(CAPACITY);
    let now = Instant::now();
    log.send(recall("first"), now);

    // Act
    signal(&log, "node-1", now);

    // Assert
    assert_eq!(log.dropped(), 1);
}

#[tokio::test]
async fn the_task_writes_a_signal_after_the_recall_it_follows() {
    // Arrange
    let sink = Arc::new(StubSink::default());
    let (log, task) = task_over(&sink, QUEUE_CAPACITY);
    let now = Instant::now();
    log.send(recall("first"), now);
    signal(&log, "node-1", now);
    drop(log);

    // Act
    let report = task.run(CancellationToken::new()).await;

    // Assert
    assert_eq!(sink.written_ids(), vec!["first".to_string()]);
    let signals = sink.signals.lock().unwrap();
    assert_eq!(signals.len(), 1);
    assert_eq!(signals[0].recall_ids, vec!["first"]);
    assert_eq!(report.recalls_written, 1);
}

#[tokio::test]
async fn the_message_after_a_failed_signal_write_is_written() {
    // Arrange
    let sink = Arc::new(StubSink {
        failing_signals: AtomicU64::new(1),
        error_text: format!("no such column near {SENTINEL}"),
        ..StubSink::default()
    });
    let (log, task) = task_over(&sink, QUEUE_CAPACITY);
    let now = Instant::now();
    log.send(recall("first"), now);
    signal(&log, "lost", now);
    signal(&log, "kept", now);
    log.send(recall("second"), now);
    drop(log);

    // Act
    let report = task.run(CancellationToken::new()).await;

    // Assert
    let signals = sink.signals.lock().unwrap();
    let nodes: Vec<&str> = signals.iter().map(|s| s.node_id.as_str()).collect();
    assert_eq!(nodes, vec!["kept"]);
    assert_eq!(
        sink.written_ids(),
        vec!["first".to_string(), "second".to_string()]
    );
    assert_eq!(report.recalls_written, 2);
}

#[tokio::test(start_paused = true)]
async fn a_thousand_signals_do_not_count_toward_the_prune_after_recalls() {
    // Arrange
    let sink = Arc::new(StubSink::default());
    let (log, task) = task_over(&sink, 1_001);
    let now = Instant::now();
    log.send(recall("first"), now);
    for _ in 0..1_000 {
        signal(&log, "node-1", now);
    }
    drop(log);

    // Act
    let report = task.run(CancellationToken::new()).await;

    // Assert
    assert_eq!(report.recalls_written, 1);
    assert_eq!(sink.signals.lock().unwrap().len(), 1_000);
    assert_eq!(sink.prunes(), 1);
}

const PRODUCER: &str = "agent-a";
const OTHER_PRODUCER: &str = "agent-b";
const HOUR: Duration = Duration::from_secs(60 * 60);
const SAVE_QUEUE: usize = 400;
const REPLACED: SignalSource = SignalSource::Replaced {
    save_started: Millis(9_000_000),
};

fn save_signal(log: &RankingLog, producer: &str, now: Instant) {
    save_signal_for(log, producer, &["node-1"], now);
}

fn save_signal_for(log: &RankingLog, producer: &str, nodes: &[&str], now: Instant) {
    let nodes = nodes
        .iter()
        .map(|node| (NodeId::from_raw(*node), REPLACED))
        .collect();
    log.send_save_signals(producer, nodes, SIGNAL_AT, now);
}

fn send_saves(log: &RankingLog, producer: &str, count: u32, now: Instant) {
    for _ in 0..count {
        save_signal(log, producer, now);
    }
}

fn queued_signals(queue: &mut RankingQueue) -> usize {
    let mut signals = 0;
    while let Ok(message) = queue.receiver.try_recv() {
        match message {
            LogMessage::Signal(_) => signals += 1,
            LogMessage::Signals(batch) => signals += batch.len(),
            LogMessage::Recall(_) => {}
        }
    }
    signals
}

#[test]
fn a_save_signal_queues_with_the_recent_recalls_the_source_and_the_time() {
    // Arrange
    let (log, mut queue) = RankingLog::new(CAPACITY + 1);
    let now = Instant::now();
    log.send(recall("first"), now);
    next_recall_id(&mut queue);

    // Act
    save_signal(&log, PRODUCER, now);

    // Assert
    let signal = next_signal(&mut queue);
    assert_eq!(signal.recall_ids, vec!["first"]);
    assert_eq!(signal.source, REPLACED);
    assert_eq!(signal.at, SIGNAL_AT);
}

#[test]
fn the_241st_save_signal_in_an_hour_is_not_queued_and_a_verdict_still_is() {
    // Arrange
    let (log, mut queue) = RankingLog::new(SAVE_QUEUE);
    let now = Instant::now();
    log.send(recall("first"), now);

    // Act
    send_saves(&log, PRODUCER, SAVE_SIGNALS_PER_PRODUCER_PER_HOUR + 1, now);
    signal(&log, "node-1", now);

    // Assert
    let queued = queued_signals(&mut queue);
    assert_eq!(queued, SAVE_SIGNALS_PER_PRODUCER_PER_HOUR as usize + 1);
    assert_eq!(log.dropped(), 0);
}

#[test]
fn a_save_signal_is_queued_again_an_hour_after_the_first_of_the_limit() {
    // Arrange
    let (log, mut queue) = RankingLog::new(SAVE_QUEUE);
    let now = Instant::now();
    log.send(recall("first"), now);
    send_saves(&log, PRODUCER, SAVE_SIGNALS_PER_PRODUCER_PER_HOUR + 1, now);
    queued_signals(&mut queue);
    let later = now + HOUR;
    log.send(recall("second"), later);

    // Act
    save_signal(&log, PRODUCER, later);

    // Assert
    assert_eq!(queued_signals(&mut queue), 1);
}

#[test]
fn a_save_with_no_recent_recall_uses_none_of_the_limit() {
    // Arrange
    let (log, mut queue) = RankingLog::new(SAVE_QUEUE);
    let now = Instant::now();
    send_saves(&log, PRODUCER, SAVE_SIGNALS_PER_PRODUCER_PER_HOUR * 2, now);
    log.send(recall("first"), now);

    // Act
    send_saves(&log, PRODUCER, SAVE_SIGNALS_PER_PRODUCER_PER_HOUR, now);

    // Assert
    assert_eq!(
        queued_signals(&mut queue),
        SAVE_SIGNALS_PER_PRODUCER_PER_HOUR as usize
    );
}

#[test]
fn two_producers_have_separate_save_limits() {
    // Arrange
    let (log, mut queue) = RankingLog::new(SAVE_QUEUE);
    let now = Instant::now();
    log.send(recall("first"), now);
    send_saves(&log, PRODUCER, SAVE_SIGNALS_PER_PRODUCER_PER_HOUR, now);
    queued_signals(&mut queue);

    // Act
    save_signal(&log, PRODUCER, now);
    save_signal(&log, OTHER_PRODUCER, now);

    // Assert
    assert_eq!(queued_signals(&mut queue), 1);
}

#[test]
fn a_clone_of_the_log_shares_the_save_limit_of_a_producer() {
    // Arrange
    let (log, mut queue) = RankingLog::new(SAVE_QUEUE);
    let now = Instant::now();
    log.send(recall("first"), now);
    send_saves(&log, PRODUCER, SAVE_SIGNALS_PER_PRODUCER_PER_HOUR, now);
    queued_signals(&mut queue);
    let other_connection = log.clone();
    other_connection.send(recall("second"), now);

    // Act
    save_signal(&other_connection, PRODUCER, now);

    // Assert
    assert_eq!(queued_signals(&mut queue), 0);
}

#[test]
fn a_save_naming_many_nodes_takes_one_queue_slot() {
    // Arrange
    const NODES: usize = 40;
    let (log, mut queue) = RankingLog::new(2);
    let now = Instant::now();
    log.send(recall("first"), now);
    next_recall_id(&mut queue);
    let names: Vec<String> = (0..NODES).map(|index| format!("node-{index}")).collect();
    let names: Vec<&str> = names.iter().map(String::as_str).collect();

    // Act
    save_signal_for(&log, PRODUCER, &names, now);
    signal(&log, "node-1", now);

    // Assert
    assert_eq!(log.dropped(), 0);
    assert_eq!(queued_signals(&mut queue), NODES + 1);
}

#[test]
fn a_save_naming_many_nodes_uses_one_save_signal_of_the_hour() {
    // Arrange
    let (log, mut queue) = RankingLog::new(SAVE_QUEUE);
    let now = Instant::now();
    log.send(recall("first"), now);
    let nodes = ["node-1", "node-2", "node-3"];

    // Act
    for _ in 0..=SAVE_SIGNALS_PER_PRODUCER_PER_HOUR {
        save_signal_for(&log, PRODUCER, &nodes, now);
    }

    // Assert
    let queued = queued_signals(&mut queue);
    assert_eq!(
        queued,
        SAVE_SIGNALS_PER_PRODUCER_PER_HOUR as usize * nodes.len()
    );
}

#[test]
fn a_save_naming_no_nodes_queues_nothing_and_uses_no_save_signal() {
    // Arrange
    let (log, mut queue) = RankingLog::new(SAVE_QUEUE);
    let now = Instant::now();
    log.send(recall("first"), now);
    next_recall_id(&mut queue);

    // Act
    save_signal_for(&log, PRODUCER, &[], now);
    send_saves(&log, PRODUCER, SAVE_SIGNALS_PER_PRODUCER_PER_HOUR, now);

    // Assert
    assert_eq!(
        queued_signals(&mut queue),
        SAVE_SIGNALS_PER_PRODUCER_PER_HOUR as usize
    );
}

#[test]
fn a_hit_that_claims_a_start_far_in_the_past_gets_the_largest_age_and_no_panic() {
    // Arrange
    let mut hit = explained("build", "Cargo builds crates");
    hit.valid_from = Millis(i64::MIN);

    // Act
    let row = features("cargo", &hit, Millis(1));

    // Assert
    assert_eq!(row.age_ms, i64::MAX);
}

#[tokio::test]
async fn the_prune_gets_the_row_limit_and_a_cutoff_of_the_retention_days_before_now() {
    // Arrange
    const RETENTION_DAYS: u32 = 2;
    const MAX_ROWS: u32 = 77;
    const DAY_MS: i64 = 86_400_000;
    let sink = Arc::new(StubSink::default());
    let limits = RankingLimits {
        retention_days: RETENTION_DAYS,
        max_rows: MAX_ROWS,
    };
    let (log, queue) = RankingLog::new(CAPACITY);
    drop(log);
    let task = RankingLogTask::new(queue, Arc::clone(&sink) as Arc<dyn RankingSink>, limits);
    let earliest = Millis::now();

    // Act
    task.run(CancellationToken::new()).await;

    // Assert
    let latest = Millis::now();
    let pruned = sink.prune_limits.lock().unwrap();
    let (before, max_rows) = pruned[0];
    assert_eq!(max_rows, u64::from(MAX_ROWS));
    let retention = i64::from(RETENTION_DAYS) * DAY_MS;
    assert!(before.0 >= earliest.0 - retention && before.0 <= latest.0 - retention);
}

#[test]
fn replaced_and_linked_saves_draw_on_the_same_hourly_limit() {
    // Arrange
    let (log, mut queue) = RankingLog::new(SAVE_QUEUE);
    let now = Instant::now();
    log.send(recall("first"), now);
    let node = NodeId::from_raw("node-1");

    // Act
    for _ in 0..SAVE_SIGNALS_PER_PRODUCER_PER_HOUR {
        log.send_save_signals(PRODUCER, vec![(node.clone(), REPLACED)], SIGNAL_AT, now);
    }
    log.send_save_signals(PRODUCER, vec![(node, SignalSource::Linked)], SIGNAL_AT, now);

    // Assert
    assert_eq!(
        queued_signals(&mut queue),
        SAVE_SIGNALS_PER_PRODUCER_PER_HOUR as usize
    );
}
