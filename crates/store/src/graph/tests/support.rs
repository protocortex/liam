// SPDX-License-Identifier: Apache-2.0
//! Helpers the log tests share: a log to hand to a graph, and reads of what the
//! store holds.

use std::io;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{mpsc, Mutex as StdMutex};

use futures_util::{stream, StreamExt};
use liam_log::crypto::{KeyRegistry, TestMaster};
use liam_log::dedup::{BloomConfig, HashBloom};
use liam_log::envelope::{OpeningReader, Sealer};
use liam_log::event::{
    EdgeRow, LogEvent, LogPayload, NodeRow, TombstoneTable, TombstoneTarget, CURRENT_SCHEMA_VERSION,
};
use liam_log::hash::{edge_row_hash, node_row_hash};
use liam_log::reader::{LogReader, LogRecord, LogStream, SequentialScanReader};
use liam_log::wal::{SystemClock, WalConfig, WalError, WalWriter};
use liam_log::{LogOffset, LogWriter};
use tokio::sync::Notify;

use super::*;

thread_local! {
    static CAPTURED: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// The log lines the current test thread wrote since `capture`. One global
/// subscriber serves every test, because a subscriber scoped to one test
/// leaves the callsites other tests reach first cached as disabled.
pub(super) fn capture_logs() {
    static INSTALL: std::sync::Once = std::sync::Once::new();
    INSTALL.call_once(|| {
        let subscriber = tracing_subscriber::fmt()
            .with_writer(ThreadCapture)
            .with_ansi(false)
            .finish();
        tracing::subscriber::set_global_default(subscriber).expect("no other global subscriber");
    });
    CAPTURED.with(|captured| captured.borrow_mut().clear());
}

pub(super) fn captured_logs() -> String {
    CAPTURED.with(|captured| String::from_utf8_lossy(&captured.borrow()).into_owned())
}

struct ThreadCapture;

impl io::Write for ThreadCapture {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        CAPTURED.with(|captured| captured.borrow_mut().extend_from_slice(bytes));
        Ok(bytes.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

impl<'a> tracing_subscriber::fmt::MakeWriter<'a> for ThreadCapture {
    type Writer = ThreadCapture;

    fn make_writer(&'a self) -> Self::Writer {
        ThreadCapture
    }
}

/// A reader over a log nothing replays from.
struct EmptyReader;

impl LogReader for EmptyReader {
    fn scan(&self, _from: Option<LogOffset>) -> LogStream {
        Box::pin(stream::empty())
    }

    fn scan_through(&self, _from: Option<LogOffset>, _through: LogOffset) -> LogStream {
        Box::pin(stream::empty())
    }
}

/// An embedder that gives each text a vector of its own, records what it was
/// asked to embed, and can be told to fail on one text.
pub(super) struct StubEmbedder {
    dims: usize,
    calls: StdMutex<Vec<String>>,
    failing_on: StdMutex<Option<String>>,
}

impl StubEmbedder {
    pub(super) fn new(dims: usize) -> Arc<Self> {
        Arc::new(Self {
            dims,
            calls: StdMutex::default(),
            failing_on: StdMutex::default(),
        })
    }

    /// One hot at a position taken from the text, so two texts get different
    /// vectors and the same text always gets the same one.
    pub(super) fn vector_for(dims: usize, text: &str) -> Vec<f32> {
        let hash = text.bytes().fold(0xcbf2_9ce4_8422_2325_u64, |hash, byte| {
            (hash ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3)
        });
        let mut vector = vec![0.0; dims];
        vector[(hash % dims as u64) as usize] = 1.0;
        vector
    }

    pub(super) fn fail_on(&self, text: Option<&str>) {
        *self.failing_on.lock().unwrap() = text.map(str::to_owned);
    }

    /// The texts embedded so far, sorted.
    pub(super) fn calls(&self) -> Vec<String> {
        let mut calls = self.calls.lock().unwrap().clone();
        calls.sort();
        calls
    }
}

#[async_trait::async_trait]
impl ContentEmbedder for StubEmbedder {
    async fn embed(&self, text: &str) -> std::result::Result<Vec<f32>, EmbedError> {
        self.calls.lock().unwrap().push(text.to_owned());
        if self.failing_on.lock().unwrap().as_deref() == Some(text) {
            return Err("injected embed failure".into());
        }
        Ok(Self::vector_for(self.dims, text))
    }
}

/// A backend that lets a test interfere with a re-embed pass or a sweep where
/// it reads and writes, and otherwise defers to a real one.
pub(super) struct ReembedProbe {
    inner: crate::backends::DefaultBackend,
    listing_fails: std::sync::atomic::AtomicBool,
    extra_listed: StdMutex<Option<NodeId>>,
    unreadable: StdMutex<Option<String>>,
    stored_after_listing: StdMutex<Option<(String, Vec<f32>)>>,
    inserted_after_query: StdMutex<Option<(String, NodeRow)>>,
    /// A log, and whether it was free when the orphan vectors were swept.
    watched: StdMutex<Option<SharedLog>>,
    log_free_at_orphan_sweep: StdMutex<Option<bool>>,
    vector_batch_reads: AtomicU64,
}

impl ReembedProbe {
    pub(super) fn fail_listing(&self) {
        self.listing_fails
            .store(true, std::sync::atomic::Ordering::SeqCst);
    }

    /// Lists `id` as missing a vector although no such node exists.
    pub(super) fn list_also(&self, id: NodeId) {
        *self.extra_listed.lock().unwrap() = Some(id);
    }

    /// Fails the content read of `id`.
    pub(super) fn fail_content_read(&self, id: &NodeId) {
        *self.unreadable.lock().unwrap() = Some(id.as_str().to_owned());
    }

    /// Stores `vector` for `id` right after the next listing, as a live write
    /// landing between the listing and the repair would.
    pub(super) fn store_after_listing(&self, id: &NodeId, vector: Vec<f32>) {
        *self.stored_after_listing.lock().unwrap() = Some((id.as_str().to_owned(), vector));
    }

    /// Writes `row` right after the next query that starts with `sql`, as a
    /// write landing between a read and the changes it drives would.
    pub(super) fn insert_after_query(&self, sql: &str, row: NodeRow) {
        *self.inserted_after_query.lock().unwrap() = Some((sql.to_owned(), row));
    }

    /// Records whether `log` is free when the orphan vectors are swept.
    pub(super) fn watch_orphan_sweep(&self, log: &SharedLog) {
        *self.watched.lock().unwrap() = Some(Arc::clone(log));
    }

    /// How many batched vector reads have run.
    pub(super) fn vector_batch_reads(&self) -> u64 {
        self.vector_batch_reads.load(Ordering::SeqCst)
    }

    /// `None` until the orphan vectors have been swept.
    pub(super) fn log_free_at_orphan_sweep(&self) -> Option<bool> {
        *self.log_free_at_orphan_sweep.lock().unwrap()
    }
}

impl Backend for ReembedProbe {
    type Tx<'a> = <crate::backends::DefaultBackend as Backend>::Tx<'a>;

    async fn open(path: &str, read_pool_size: usize) -> Result<Self> {
        Ok(Self {
            inner: crate::backends::DefaultBackend::open(path, read_pool_size).await?,
            listing_fails: std::sync::atomic::AtomicBool::new(false),
            extra_listed: StdMutex::new(None),
            unreadable: StdMutex::new(None),
            stored_after_listing: StdMutex::new(None),
            inserted_after_query: StdMutex::new(None),
            watched: StdMutex::new(None),
            log_free_at_orphan_sweep: StdMutex::new(None),
            vector_batch_reads: AtomicU64::new(0),
        })
    }
    async fn query(&self, sql: &str, params: &[Value]) -> Result<Vec<Row>> {
        let unreadable = self.unreadable.lock().unwrap().clone();
        let reads_it = unreadable.is_some_and(|id| {
            sql.starts_with("SELECT content FROM nodes")
                && params
                    .iter()
                    .any(|param| matches!(param, Value::Text(text) if *text == id))
        });
        if reads_it {
            return Err(Error::Backend("injected content read failure".to_string()));
        }
        let rows = self.inner.query(sql, params).await?;
        let landed = {
            let mut pending = self.inserted_after_query.lock().unwrap();
            match pending.as_ref() {
                Some((prefix, _)) if sql.starts_with(prefix.as_str()) => pending.take(),
                _ => None,
            }
        };
        if let Some((_, row)) = landed {
            let (insert, params) = node_row_insert(&row).unwrap();
            self.inner.execute(&insert, &params).await?;
        }
        Ok(rows)
    }
    async fn execute(&self, sql: &str, params: &[Value]) -> Result<u64> {
        self.inner.execute(sql, params).await
    }
    async fn execute_batch(&self, sql: &str) -> Result<()> {
        self.inner.execute_batch(sql).await
    }
    async fn execute_atomic(&self, statements: &[(String, Vec<Value>)]) -> Result<()> {
        self.inner.execute_atomic(statements).await
    }
    fn vector_ddl(&self, dims: usize) -> String {
        self.inner.vector_ddl(dims)
    }
    async fn vector_upsert(&self, node_id: &str, embedding: &[f32]) -> Result<()> {
        self.inner.vector_upsert(node_id, embedding).await
    }
    async fn vector_insert_if_absent(&self, node_id: &str, embedding: &[f32]) -> Result<bool> {
        self.inner.vector_insert_if_absent(node_id, embedding).await
    }
    fn vector_delete_sql(&self) -> Option<&'static str> {
        self.inner.vector_delete_sql()
    }
    fn vector_clear_sql(&self) -> Option<&'static str> {
        self.inner.vector_clear_sql()
    }
    async fn vector_delete(&self, node_id: &str) -> Result<()> {
        self.inner.vector_delete(node_id).await
    }
    async fn vector_get(&self, node_id: &str, dims: usize) -> Result<Option<Vec<f32>>> {
        self.inner.vector_get(node_id, dims).await
    }
    async fn vector_get_many(
        &self,
        node_ids: &[&str],
        dims: usize,
    ) -> Result<std::collections::HashMap<String, Vec<f32>>> {
        self.vector_batch_reads.fetch_add(1, Ordering::SeqCst);
        self.inner.vector_get_many(node_ids, dims).await
    }
    async fn vector_search(
        &self,
        query: &[f32],
        k: usize,
        kind: Option<&str>,
        scope: Option<&str>,
        as_of: Millis,
        include_inferred: bool,
    ) -> Result<Vec<ScoredId>> {
        self.inner
            .vector_search(query, k, kind, scope, as_of, include_inferred)
            .await
    }
    async fn nodes_missing_vectors(&self) -> Result<Vec<NodeId>> {
        if self.listing_fails.load(std::sync::atomic::Ordering::SeqCst) {
            return Err(Error::Backend("injected listing failure".to_string()));
        }
        let mut listed = self.inner.nodes_missing_vectors().await?;
        listed.extend(self.extra_listed.lock().unwrap().clone());
        let landed = self.stored_after_listing.lock().unwrap().take();
        if let Some((id, vector)) = landed {
            self.inner.vector_upsert(&id, &vector).await?;
        }
        Ok(listed)
    }
    async fn vector_sweep_orphans(&self) -> Result<u64> {
        let watched = self.watched.lock().unwrap().clone();
        if let Some(log) = watched {
            *self.log_free_at_orphan_sweep.lock().unwrap() = Some(log.try_lock().is_ok());
        }
        self.inner.vector_sweep_orphans().await
    }
    async fn wal_checkpoint(
        &self,
        mode: crate::backend::CheckpointMode,
        wait: std::time::Duration,
    ) -> Result<crate::backend::CheckpointResult> {
        self.inner.wal_checkpoint(mode, wait).await
    }
    async fn set_secure_delete(&self, on: bool) -> Result<bool> {
        self.inner.set_secure_delete(on).await
    }
    async fn begin(&self) -> Result<Self::Tx<'_>> {
        self.inner.begin().await
    }
}

// ---- a real log a test can make fail or hold ----

/// What a test does to the log writer while a write runs.
#[derive(Default)]
pub(super) struct Control {
    seen: AtomicU64,
    /// The append, counted from `fail_nth_from_now`, that fails. Zero never.
    fail_on: AtomicU64,
    /// Held by the next append until the test releases it.
    gate: StdMutex<Option<(Arc<Notify>, mpsc::Receiver<()>)>>,
}

impl Control {
    /// Fails the `n`th append from now on, `n` counting from 1.
    pub(super) fn fail_nth_from_now(&self, n: u64) {
        self.seen.store(0, Ordering::SeqCst);
        self.fail_on.store(n, Ordering::SeqCst);
    }

    /// Makes the next append announce itself and wait. The notification says the
    /// append is running; sending on the returned sender lets it go on.
    pub(super) fn hold_next_append(&self) -> (Arc<Notify>, mpsc::Sender<()>) {
        let (release, wait) = mpsc::channel();
        let reached = Arc::new(Notify::new());
        *self.gate.lock().unwrap() = Some((Arc::clone(&reached), wait));
        (reached, release)
    }
}

/// A WAL writer that fails or holds an append when its `Control` says so.
struct Controlled {
    inner: WalWriter<SystemClock>,
    control: Arc<Control>,
}

impl LogWriter for Controlled {
    fn append(&mut self, event: &LogEvent) -> std::result::Result<LogOffset, WalError> {
        let held = self.control.gate.lock().unwrap().take();
        if let Some((reached, release)) = held {
            reached.notify_one();
            let _ = release.recv();
        }
        let nth = self.control.seen.fetch_add(1, Ordering::SeqCst) + 1;
        if nth == self.control.fail_on.load(Ordering::SeqCst) {
            return Err(WalError::Io(io::Error::other("injected append failure")));
        }
        self.inner.append(event)
    }

    fn log_id(&self) -> uuid::Uuid {
        self.inner.log_id()
    }

    fn head(&self) -> Option<LogOffset> {
        self.inner.head()
    }
}

pub(super) fn controlled_log(env: &Env) -> (SharedLog, Arc<Control>) {
    let control = Arc::new(Control::default());
    let inner = WalWriter::open_with_system_clock(&env.wal_dir(), ONE_SEGMENT).expect("open wal");
    let reader = SequentialScanReader::local(&env.wal_dir()).expect("open reader");
    let writer = Controlled {
        inner,
        control: Arc::clone(&control),
    };
    let log = EventLog::new(
        Box::new(writer),
        Arc::new(reader),
        HashBloom::new(BloomConfig::default()),
    );
    (shared(log), control)
}

pub(super) fn shared(log: EventLog) -> SharedLog {
    Arc::new(tokio::sync::Mutex::new(log))
}

/// A log over `writer` that cannot be replayed from, with the default filter.
pub(super) fn share(writer: impl LogWriter + 'static) -> SharedLog {
    share_sized(writer, BloomConfig::default())
}

/// `share` with a filter configured for `config`, as an operator would set it.
pub(super) fn share_sized(writer: impl LogWriter + 'static, config: BloomConfig) -> SharedLog {
    shared(EventLog::new(
        Box::new(writer),
        Arc::new(EmptyReader),
        HashBloom::new(config),
    ))
}

/// `share` with a hook that the log calls whenever a write meets a poisoned log.
pub(super) fn share_with_poison_hook(
    writer: impl LogWriter + 'static,
    hook: PoisonHook,
) -> SharedLog {
    shared(
        EventLog::new(
            Box::new(writer),
            Arc::new(EmptyReader),
            HashBloom::new(BloomConfig::default()),
        )
        .with_poison_hook(hook),
    )
}

pub(super) fn fact(content: &str) -> NewNode {
    NewNode::now("fact", "label", content)
        .with_producer("agent-a")
        .with_confidence(0.75)
}

/// `fact` with a supplied valid time, so source, trust, valid time, and ingest
/// time are four different values on the log record.
pub(super) fn fact_at(content: &str) -> NewNode {
    fact(content).with_valid_from(Millis(500))
}

pub(super) async fn count<B: Backend>(g: &Graph<B>, table: &str) -> i64 {
    let rows = g
        .backend
        .query(&format!("SELECT COUNT(*) FROM {table}"), &[])
        .await
        .unwrap();
    rows[0].get_i64(0).unwrap()
}

/// One `ranking_examples` row for lineage `?1` in recall `?2`.
pub(super) const RANKING_EXAMPLE_SQL: &str = "INSERT INTO ranking_examples
    (recall_id, position, lineage_key, at, feature_version, shown, expanded, vector_used,
     filtered, lexical_rank, vector_rank, cold_rank, bm25, vector_similarity, rrf, feedback,
     confidence, score, age_ms, content_chars, query_terms, matched_terms)
    VALUES (?2, 0, ?1, 1, 1, 1, 0, 0, 0, NULL, NULL, NULL, NULL, NULL, 0.5, 0.0, 0.5, 0.5, 1,
            10, 2, 1)";

/// One `ranking_signals` row for lineage `?1` in recall `?2`.
pub(super) const RANKING_SIGNAL_SQL: &str = "INSERT INTO ranking_signals
    (recall_id, lineage_key, source, correct, at) VALUES (?2, ?1, 'verdict', 1, 1)";

/// `None` when the cursor row does not exist yet; otherwise its log id and
/// last applied offset (`None` while the offsets are still NULL).
pub(super) async fn cursor<B: Backend>(g: &Graph<B>) -> Option<(String, Option<(i64, i64)>)> {
    let rows = g
        .backend
        .query(
            "SELECT log_id, last_segment, last_index FROM log_cursor",
            &[],
        )
        .await
        .unwrap();
    let row = rows.first()?;
    let offset = match (&row.0[1], &row.0[2]) {
        (Value::Int(segment), Value::Int(index)) => Some((*segment, *index)),
        _ => None,
    };
    Some((row.get_string(0).unwrap(), offset))
}

pub(super) fn offset_pair(offset: LogOffset) -> (i64, i64) {
    (offset.segment as i64, offset.index as i64)
}

pub(super) const ONE_SEGMENT: WalConfig = WalConfig {
    segment_max_bytes: 1 << 20,
    rotate_interval_secs: 3600,
};

/// Rotates after every append, so each event sits in a segment of its own.
pub(super) const SEGMENT_PER_EVENT: WalConfig = WalConfig {
    segment_max_bytes: 1,
    rotate_interval_secs: 3600,
};

/// A log directory and the databases that project it.
pub(super) struct Env {
    dir: TempDir,
}

impl Env {
    pub(super) fn new() -> Self {
        Self {
            dir: TempDir::new().unwrap(),
        }
    }

    pub(super) fn wal_dir(&self) -> PathBuf {
        self.dir.path().join("wal")
    }

    pub(super) fn db(&self, name: &str) -> String {
        self.dir.path().join(name).to_str().unwrap().to_owned()
    }

    /// Appends `events` with a writer of their own that is gone afterwards, so
    /// no store has projected them.
    pub(super) fn append(&self, events: &[LogEvent]) -> Vec<LogOffset> {
        self.append_with(ONE_SEGMENT, events)
    }

    pub(super) fn append_with(&self, config: WalConfig, events: &[LogEvent]) -> Vec<LogOffset> {
        let mut writer =
            WalWriter::open_with_system_clock(&self.wal_dir(), config).expect("open wal");
        events
            .iter()
            .map(|event| writer.append(event).expect("append event"))
            .collect()
    }

    /// A log over the directory that can be replayed from.
    pub(super) fn log(&self, config: WalConfig) -> SharedLog {
        let writer = WalWriter::open_with_system_clock(&self.wal_dir(), config).expect("open wal");
        let reader = SequentialScanReader::local(&self.wal_dir()).expect("open reader");
        let bloom = HashBloom::new(BloomConfig::default());
        shared(EventLog::new(Box::new(writer), Arc::new(reader), bloom))
    }

    /// A log over the directory that seals what it appends and opens what it
    /// reads with `registry`.
    pub(super) fn sealing_log(&self, registry: &Arc<KeyRegistry>) -> SharedLog {
        let writer =
            WalWriter::open_with_system_clock(&self.wal_dir(), ONE_SEGMENT).expect("open wal");
        let reader = OpeningReader::new(
            SequentialScanReader::local(&self.wal_dir()).expect("open reader"),
            Arc::clone(registry),
        );
        let bloom = HashBloom::new(BloomConfig::default());
        shared(
            EventLog::new(Box::new(writer), Arc::new(reader), bloom)
                .with_sealer(Sealer::new(Arc::clone(registry))),
        )
    }

    /// Every record in the log directory, as a rebuild would read it.
    pub(super) async fn records(&self) -> Vec<LogRecord> {
        let reader = SequentialScanReader::local(&self.wal_dir()).expect("open reader");
        let mut scan = reader.scan(None);
        let mut records = Vec::new();
        while let Some(record) = scan.next().await {
            records.push(record.expect("read record"));
        }
        records
    }

    pub(super) async fn open<B: Backend>(
        &self,
        db: &str,
        clock: &'static FixedClock,
    ) -> (Graph<B>, SharedLog) {
        self.open_over(self.log(ONE_SEGMENT), db, clock).await
    }

    pub(super) async fn open_over<B: Backend>(
        &self,
        log: SharedLog,
        db: &str,
        clock: &'static FixedClock,
    ) -> (Graph<B>, SharedLog) {
        let graph = Graph::<B>::open_with_clock(&self.db(db), GraphConfig::new(8), clock)
            .await
            .expect("open graph")
            .with_log(Arc::clone(&log))
            .await
            .expect("attach log");
        (graph, log)
    }
}

/// A key registry in a directory of its own.
pub(super) fn key_registry() -> (TempDir, Arc<KeyRegistry>) {
    let dir = TempDir::new().unwrap();
    let registry = KeyRegistry::open(dir.path(), Box::new(TestMaster::new(5))).expect("registry");
    (dir, Arc::new(registry))
}

pub(super) fn event(event_id: &str, content_hash: [u8; 32], payload: LogPayload) -> LogEvent {
    LogEvent {
        event_id: event_id.into(),
        content_hash,
        source: "agent-a".into(),
        trust_score: 0.75,
        observed_at: 500,
        ingested_at: 1000,
        encryption_key_id: None,
        schema_version: CURRENT_SCHEMA_VERSION,
        payload,
    }
}

pub(super) fn node(id: &str, content: &str) -> NodeRow {
    NodeRow {
        id: id.into(),
        kind: "fact".into(),
        label: "label".into(),
        content: content.into(),
        producer: "agent-a".into(),
        attributes: "{}".into(),
        scope: Some("proj/a".into()),
        subject: None,
        confidence: 0.75,
        valid_from: 500,
        valid_from_supplied: true,
        valid_until: FOREVER.0,
        tx_from: 1000,
        tx_to: FOREVER.0,
        derivation: None,
        basis: Vec::new(),
    }
}

pub(super) fn edge(id: &str, src: &str, dst: &str) -> EdgeRow {
    EdgeRow {
        id: id.into(),
        src: src.into(),
        dst: dst.into(),
        edge_type: "mentions".into(),
        attributes: "{}".into(),
        tx_from: 1000,
        tx_to: FOREVER.0,
    }
}

pub(super) fn node_write(id: &str, content: &str) -> LogEvent {
    let row = node(id, content);
    event(
        &format!("event-{id}"),
        node_row_hash(&row),
        LogPayload::NodeWrite(row),
    )
}

pub(super) fn edge_write(id: &str, src: &str, dst: &str) -> LogEvent {
    let row = edge(id, src, dst);
    event(
        &format!("event-{id}"),
        edge_row_hash(&row),
        LogPayload::EdgeWrite(row),
    )
}

pub(super) fn tombstone(event_id: &str, targets: &[(TombstoneTable, &str)]) -> LogEvent {
    let targets = targets
        .iter()
        .map(|(table, id)| TombstoneTarget {
            table: *table,
            id: (*id).into(),
        })
        .collect();
    event(event_id, [0; 32], LogPayload::Tombstone(targets))
}

pub(super) async fn has_node<B: Backend>(g: &Graph<B>, id: &str) -> bool {
    let rows = g
        .backend
        .query("SELECT 1 FROM nodes WHERE id = ?1", &[id.into()])
        .await
        .unwrap();
    !rows.is_empty()
}

pub(super) const NODE_COLUMNS: &str = "id, kind, label, content, producer, attributes, scope, \
     subject, confidence, valid_from, valid_until, tx_from, tx_to";
pub(super) const EDGE_COLUMNS: &str = "id, src, dst, type, attributes, tx_from, tx_to";

/// Every row of `nodes` and `edges` in full, ordered by id, so two stores can
/// be compared exactly.
pub(super) async fn snapshot<B: Backend>(g: &Graph<B>) -> (String, String) {
    let nodes = format!("SELECT {NODE_COLUMNS} FROM nodes ORDER BY id");
    let edges = format!("SELECT {EDGE_COLUMNS} FROM edges ORDER BY id");
    (
        format!("{:?}", g.backend.query(&nodes, &[]).await.unwrap()),
        format!("{:?}", g.backend.query(&edges, &[]).await.unwrap()),
    )
}

/// The offset the store's cursor sits on.
pub(super) async fn cursor_offset<B: Backend>(g: &Graph<B>) -> Option<(i64, i64)> {
    cursor(g).await.and_then(|(_, offset)| offset)
}

/// Whether `error` is one a test backend or log injected.
pub(super) fn injected(error: &Error) -> bool {
    matches!(error, Error::Backend(message) if message.contains("injected"))
}

/// Every quarantined event as `(event, segment, index, reason)`, by event id.
pub(super) async fn quarantined<B: Backend>(g: &Graph<B>) -> Vec<(String, i64, i64, String)> {
    g.backend
        .query(
            "SELECT event_id, segment, seg_index, reason FROM log_quarantine ORDER BY event_id",
            &[],
        )
        .await
        .unwrap()
        .iter()
        .map(|row| {
            (
                row.get_string(0).unwrap(),
                row.get_i64(1).unwrap(),
                row.get_i64(2).unwrap(),
                row.get_string(3).unwrap(),
            )
        })
        .collect()
}

/// The record counts alone: these tests attach no embedder, so every replayed
/// node also shows up as pending, which they are not about.
pub(super) fn record_counts(report: CatchUpReport) -> CatchUpReport {
    CatchUpReport {
        reembedded: ReembedReport::default(),
        ..report
    }
}

pub(super) fn embedding() -> Vec<f32> {
    vec![1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
}

/// An edge whose ends are no nodes, which a store that enforces foreign keys
/// cannot be made to hold except with enforcement off.
pub(super) async fn insert_orphan_edge<B: Backend>(g: &Graph<B>, id: &str) {
    let insert = format!(
        "PRAGMA foreign_keys=OFF;
         INSERT INTO edges (id, src, dst, type, attributes, tx_from, tx_to)
         VALUES ('{id}', 'gone-src', 'gone-dst', 'mentions', '{{}}', 1000, {});
         PRAGMA foreign_keys=ON;",
        FOREVER.0
    );
    g.backend.execute_batch(&insert).await.unwrap();
}

// ---- gc scenarios, run against a graph with a log and one without ----
//
// Each sweeps, asserts what the sweep reports and leaves behind, and returns
// the nodes it expects to have been swept. `clock` is the graph's, which starts
// at 1000.

pub(super) async fn gc_ages_out_by_kind<B: Backend>(
    g: &Graph<B>,
    clock: &FixedClock,
) -> Vec<NodeId> {
    const DAY: i64 = 86_400_000;
    clock.set(Millis(100 * DAY));
    let episode = g
        .insert(NewNode::now("episode", "old", "x").with_valid_from(Millis(10 * DAY)))
        .await
        .unwrap();
    g.insert(NewNode::now("decision", "keep", "y").with_valid_from(Millis(10 * DAY)))
        .await
        .unwrap();

    let report = g
        .gc(&RetentionPolicy::keep("episode", Millis::days(30)).without_reclaim())
        .await
        .unwrap();

    assert_eq!(report.nodes_removed, 1);
    vec![episode]
}

/// Regression: libSQL enforces foreign keys, unlike stock SQLite, and a sweep
/// that deleted nodes before the edges naming them failed on any store holding
/// an edge, which the daemon logs and carries on from.
pub(super) async fn gc_sweeps_a_node_that_still_has_an_edge_pointing_at_it<B: Backend>(
    g: &Graph<B>,
    clock: &FixedClock,
) -> Vec<NodeId> {
    let a = g.insert(NewNode::now("fact", "a", "x1")).await.unwrap();
    let b = g.insert(NewNode::now("fact", "b", "x2")).await.unwrap();
    g.link(NewEdge::new(&a, &b, "mentions")).await.unwrap();
    clock.set(Millis(11_000));

    let report = g
        .gc(&RetentionPolicy::keep("fact", Millis(1)))
        .await
        .expect("gc must not fail on a store that holds an edge");

    assert_eq!(report.nodes_removed, 2);
    assert_eq!(report.edges_removed, 1, "the edge goes with its endpoints");
    assert_eq!(count(g, "edges").await, 0);
    vec![a, b]
}

/// `node_community.node_id` declares the same foreign key, so it is the second
/// way a doomed node can be pinned.
pub(super) async fn gc_sweeps_a_node_that_still_has_a_community_assignment<B: Backend>(
    g: &Graph<B>,
    clock: &FixedClock,
) -> Vec<NodeId> {
    let a = g.insert(NewNode::now("fact", "a", "x1")).await.unwrap();
    let b = g.insert(NewNode::now("fact", "b", "x2")).await.unwrap();
    g.link(NewEdge::new(&a, &b, "mentions")).await.unwrap();
    g.recompute_communities().await.unwrap();
    assert!(
        !g.communities().await.unwrap().is_empty(),
        "assignment seeded"
    );
    clock.set(Millis(11_000));

    g.gc(&RetentionPolicy::keep("fact", Millis(1)))
        .await
        .expect("gc must not fail on an assigned node");

    assert!(g.communities().await.unwrap().is_empty());
    vec![a, b]
}

/// A sweep scoped to the doomed set, not to every edge.
pub(super) async fn gc_leaves_an_edge_whose_endpoints_both_survive<B: Backend>(
    g: &Graph<B>,
    clock: &FixedClock,
) -> Vec<NodeId> {
    let a = g.insert(NewNode::now("keep", "a", "x1")).await.unwrap();
    let b = g.insert(NewNode::now("keep", "b", "x2")).await.unwrap();
    g.link(NewEdge::new(&a, &b, "mentions")).await.unwrap();
    clock.set(Millis(11_000));

    // A rule for a different kind, so nothing is swept at all.
    let report = g
        .gc(&RetentionPolicy::keep("fact", Millis(1)))
        .await
        .unwrap();

    assert_eq!(report.nodes_removed, 0);
    assert_eq!(
        report.edges_removed, 0,
        "an unrelated rule swept a live edge"
    );
    Vec::new()
}

/// The write source fact tests stamp their log events with.
pub(super) const FACT_WRITER: &str = "extraction:test";

/// Reads the ids off a search arm's scored results.
pub(super) trait ScoredIds {
    fn ids(self) -> Vec<NodeId>;
}

impl ScoredIds for Vec<ScoredId> {
    fn ids(self) -> Vec<NodeId> {
        self.into_iter().map(|hit| hit.id).collect()
    }
}
