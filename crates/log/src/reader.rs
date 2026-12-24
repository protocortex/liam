// SPDX-License-Identifier: Apache-2.0

//! Read side of the log: a pluggable `LogReader` and a sequential scan over a
//! log directory.
//!
//! A scan is an async stream that holds one segment's events, or one batch of
//! a WAL segment's records, at a time, so a very large log is never held in
//! memory whole and a caller that stops early never pays for the segments it
//! did not reach. It runs on the caller's
//! runtime and owns none. A DuckDB-backed reader can implement `LogReader`
//! later without changing the writer or the on-disk format.

use std::collections::BTreeMap;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::pin::Pin;
use std::sync::Arc;
use std::vec;

use futures_core::Stream;
use futures_util::stream;
use object_store::local::LocalFileSystem;
use object_store::ObjectStore;

use crate::archive::{read_manifest, ArchiveError};
use crate::compactor::{open_parquet, read_event_count, read_parquet, CompactError, ParquetEvents};
use crate::envelope::RowKeyRef;
use crate::event::LogEvent;
use crate::wal::frames::{count_frames, FrameReader, Next};
use crate::wal::{
    numbered_files, open_segment_sequences, segment_paths, WalError, PARQUET_EXTENSION,
};
use crate::{KeyId, LogOffset};

/// One event with the position it was written at.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct LogRecord {
    pub offset: LogOffset,
    pub event: LogEvent,
    /// Key groups whose rows could not be opened because the group was
    /// destroyed. `event` holds the rows that could.
    pub shredded: Vec<KeyId>,
    /// The headers of the sealed rows `event` was opened from, whether or not
    /// they could be opened. Empty for a plain event.
    pub row_keys: Vec<RowKeyRef>,
}

impl LogRecord {
    pub fn new(offset: LogOffset, event: LogEvent) -> Self {
        Self {
            offset,
            event,
            shredded: Vec::new(),
            row_keys: Vec::new(),
        }
    }
}

/// Why a scan could not continue. The scan yields nothing after an error.
///
/// Deliberately exhaustive, so a caller that matches it sees every failure
/// mode. A shredded row is not one of them: it is a normal record property.
#[derive(Debug, thiserror::Error)]
pub enum ReaderError {
    #[error("wal segment {sequence} could not be read: {source}")]
    Wal { sequence: u64, source: WalError },
    #[error("parquet segment {sequence} could not be read: {source}")]
    Parquet { sequence: u64, source: CompactError },
    #[error("object store failed: {0}")]
    Store(#[from] object_store::Error),
    #[error("log io failed: {0}")]
    Io(#[from] io::Error),
    #[error(
        "key {key_id} is not in the key registry, so a record cannot be told from a shredded one"
    )]
    KeyMissing { key_id: KeyId },
    #[error(
        "segments {first_segment} to {last_segment} are archived and their archive is not \
         reachable at {}",
        path.display()
    )]
    PartitionUnreachable {
        first_segment: u64,
        last_segment: u64,
        path: PathBuf,
    },
    #[error("sealed record {event_id} could not be opened: {source}")]
    Sealed {
        event_id: String,
        source: crate::envelope::OpenError,
    },
    #[error("segment {sequence} is missing from the log")]
    MissingSegment { sequence: u64 },
    #[error("the archive of the log cannot be read: {0}")]
    Archive(#[from] ArchiveError),
    #[error(
        "segment {sequence} holds {wal_events} events in its wal but its parquet is stamped with {parquet_events}"
    )]
    TwinMismatch {
        sequence: u64,
        wal_events: u64,
        parquet_events: u64,
    },
}

/// Records in write order, pulled lazily. After an error the stream ends.
pub type LogStream = Pin<Box<dyn Stream<Item = Result<LogRecord, ReaderError>> + Send>>;

/// Reads the log back in write order.
///
/// Records of the open segment may include an append the writer has not yet
/// acknowledged. A caller that applies records must use `scan_through` with the
/// writer's last acknowledged offset (ADR 0011).
pub trait LogReader: Send + Sync {
    /// Yields every record written after `from`, exclusive, or every record
    /// when `from` is `None`.
    fn scan(&self, from: Option<LogOffset>) -> LogStream;

    /// Like `scan`, but stops after the record at `through`, inclusive.
    fn scan_through(&self, from: Option<LogOffset>, through: LogOffset) -> LogStream;
}

/// Scans the Parquet segments and the WAL segments of one log directory.
#[derive(Debug, Clone)]
pub struct SequentialScanReader {
    dir: PathBuf,
    store: Arc<dyn ObjectStore>,
}

impl SequentialScanReader {
    /// A reader whose `store` is rooted at `dir`, so a segment and its Parquet
    /// object sit side by side.
    pub fn new(dir: &Path, store: Arc<dyn ObjectStore>) -> Self {
        Self {
            dir: dir.to_path_buf(),
            store,
        }
    }

    /// A reader over the local directory itself.
    pub fn local(dir: &Path) -> Result<Self, ReaderError> {
        let store = LocalFileSystem::new_with_prefix(dir)?;
        Ok(Self::new(dir, Arc::new(store)))
    }

    fn stream(&self, from: Option<LogOffset>, through: Option<LogOffset>) -> LogStream {
        let scan = Scan {
            reader: self.clone(),
            from,
            through,
            segments: None,
            records: Vec::new().into_iter(),
            wal: None,
            parquet: None,
            finished: false,
        };
        Box::pin(stream::unfold(scan, |mut scan| async move {
            scan.pull().await.map(|item| (item, scan))
        }))
    }
}

impl LogReader for SequentialScanReader {
    fn scan(&self, from: Option<LogOffset>) -> LogStream {
        self.stream(from, None)
    }

    fn scan_through(&self, from: Option<LogOffset>, through: LogOffset) -> LogStream {
        self.stream(from, Some(through))
    }
}

/// One segment of the directory and where its events can be read from.
struct SegmentFiles {
    sequence: u64,
    /// The WAL file, if the segment has not been compacted away.
    wal: Option<PathBuf>,
    /// A Parquet file existed when the directory was listed.
    parquet: bool,
    /// The writer may still append to the WAL, so a torn tail there is an
    /// interrupted append rather than damage.
    open: bool,
    /// Where the partition manifest says the archived copy is.
    archived: Option<PathBuf>,
}

/// Records kept in memory per blocking call while a WAL segment is yielded.
/// Frames the scan skips are not counted, since they are not retained.
const SCAN_BATCH_RECORDS: usize = 64;

/// The stream state behind `SequentialScanReader::scan`. The directory is
/// listed on the first pull and at most one batch of a segment's records is
/// resident at a time, except for the events of a damaged WAL's twin.
struct Scan {
    reader: SequentialScanReader,
    from: Option<LogOffset>,
    through: Option<LogOffset>,
    segments: Option<vec::IntoIter<SegmentFiles>>,
    /// The records ready to yield: one batch of a segment.
    records: vec::IntoIter<LogRecord>,
    /// The WAL segment still being yielded, if any.
    wal: Option<WalCursor>,
    /// The Parquet segment still being yielded, if any.
    parquet: Option<ParquetCursor>,
    finished: bool,
}

/// A WAL segment validated end to end and rewound, to be yielded in batches.
/// It holds the file open, so an unlink does not affect the scan.
struct WalCursor {
    sequence: u64,
    closed: bool,
    reader: FrameReader,
    next_index: u64,
    validated: u64,
}

/// A Parquet segment opened and verified, to be yielded batch by batch.
struct ParquetCursor {
    sequence: u64,
    events: ParquetEvents,
    next_index: u64,
}

impl ParquetCursor {
    fn new(sequence: u64, events: ParquetEvents) -> Self {
        Self {
            sequence,
            events,
            next_index: 0,
        }
    }
}

/// Where a WAL segment sits in the log and which of its records a scan wants.
#[derive(Debug, Clone, Copy)]
struct SegmentBounds {
    segment: u64,
    closed: bool,
    from: Option<LogOffset>,
    through: Option<LogOffset>,
}

impl SegmentBounds {
    fn at(&self, index: u64) -> LogOffset {
        LogOffset {
            segment: self.segment,
            index,
        }
    }

    fn keeps(&self, offset: LogOffset) -> bool {
        self.from.is_none_or(|from| offset > from)
    }

    /// No record at or after `index` is left to pull.
    fn exhausted(&self, index: u64, validated: u64) -> bool {
        index >= validated || self.through.is_some_and(|through| self.at(index) > through)
    }

    /// An open segment may lose its tail to the writer's rollback, which only
    /// removes records past the acknowledged head. Ending early is clean only
    /// when every record up to `through` was already read; a closed segment
    /// never shrinks, so there it is damage.
    fn early_end_is_clean(&self, stop_index: u64) -> bool {
        !self.closed
            && self
                .through
                .is_none_or(|through| through < self.at(stop_index))
    }
}

/// One pull of a WAL segment.
#[derive(Debug)]
struct Batch {
    records: Vec<LogRecord>,
    next_index: u64,
    /// No record is left to pull: `validated` was reached, or the scan's
    /// `through` bound was passed, or an open segment ended early.
    done: bool,
}

/// Opens the segment and validates it end to end, then rewinds the same
/// reader for the yielding pass; `None` when the file is gone.
fn open_validated(path: &Path, closed: bool) -> Result<Option<(FrameReader, u64)>, WalError> {
    let Some(mut reader) = FrameReader::open(path)? else {
        return Ok(None);
    };
    let count = count_frames(&mut reader, closed)?;
    reader.rewind()?;
    Ok(Some((reader, count.records)))
}

/// Pulls frames from `next_index` towards `validated` until `limit` are kept,
/// decoding those the scan keeps. The file length is re-read first and bounds
/// every read, so bytes buffered from before a truncation are never used.
fn pull_batch(
    reader: &mut FrameReader,
    bounds: &SegmentBounds,
    next_index: u64,
    validated: u64,
    limit: usize,
) -> Result<Batch, WalError> {
    reader.refresh_len()?;
    let mut records = Vec::new();
    let mut index = next_index;
    let mut ended_early = false;
    while records.len() < limit {
        if bounds.exhausted(index, validated) {
            break;
        }
        match pull_frame(reader, bounds, index, &mut records)? {
            Pulled::Frame => {}
            Pulled::End if bounds.early_end_is_clean(index) => {
                tracing::warn!(
                    segment = bounds.segment,
                    index,
                    offset = reader.offset(),
                    file_len = reader.len(),
                    "open wal ended before its validated record count, stopping at its last whole record"
                );
                ended_early = true;
                break;
            }
            Pulled::End => return Err(incomplete(reader)),
        }
        index += 1;
    }
    Ok(Batch {
        records,
        next_index: index,
        done: ended_early || bounds.exhausted(index, validated),
    })
}

enum Pulled {
    Frame,
    End,
}

/// Reads the next frame and pushes it onto `records` when the scan keeps it.
/// A closed segment never changes, so a frame that failed only now means the
/// file was rewritten.
fn pull_frame(
    reader: &mut FrameReader,
    bounds: &SegmentBounds,
    index: u64,
    records: &mut Vec<LogRecord>,
) -> Result<Pulled, WalError> {
    let offset = bounds.at(index);
    let start = reader.offset();
    let pulled = match reader.next_frame() {
        Ok(Next::End) => Ok(Pulled::End),
        Ok(Next::Frame(_)) if !bounds.keeps(offset) => Ok(Pulled::Frame),
        Ok(Next::Frame(payload)) => LogEvent::decode(payload)
            .map(|event| {
                records.push(LogRecord::new(offset, event));
                Pulled::Frame
            })
            .map_err(|source| WalError::Decode {
                segment: reader.path().to_path_buf(),
                offset: start,
                source,
            }),
        Err(WalError::Io(error)) if error.kind() == io::ErrorKind::UnexpectedEof => Ok(Pulled::End),
        Err(error) => Err(error),
    };
    match pulled {
        Err(WalError::Corrupt { .. } | WalError::Decode { .. }) if bounds.closed => {
            Err(incomplete(reader))
        }
        other => other,
    }
}

fn incomplete(reader: &FrameReader) -> WalError {
    WalError::IncompleteSegment {
        segment: reader.path().to_path_buf(),
    }
}

impl WalCursor {
    fn bounds(&self, scan: &Scan) -> SegmentBounds {
        SegmentBounds {
            segment: self.sequence,
            closed: self.closed,
            from: scan.from,
            through: scan.through,
        }
    }
}

impl Scan {
    async fn pull(&mut self) -> Option<Result<LogRecord, ReaderError>> {
        if self.finished {
            return None;
        }
        let item = self.next_record().await.transpose();
        self.finished = !matches!(item, Some(Ok(_)));
        item
    }

    async fn next_record(&mut self) -> Result<Option<LogRecord>, ReaderError> {
        loop {
            if let Some(record) = self.records.next() {
                return Ok(Some(record));
            }
            if let Some(cursor) = self.wal.take() {
                self.pull_wal_batch(cursor).await?;
                continue;
            }
            if let Some(cursor) = self.parquet.take() {
                self.pull_parquet_batch(cursor).await?;
                continue;
            }
            if self.segments.is_none() {
                let listed = self.reader.list(self.from, self.through).await?;
                self.segments = Some(listed.into_iter());
            }
            let Some(files) = self.segments.as_mut().and_then(Iterator::next) else {
                return Ok(None);
            };
            self.enter(&files).await?;
        }
    }

    /// Starts yielding one segment, a batch at a time from its WAL or its
    /// Parquet file.
    async fn enter(&mut self, files: &SegmentFiles) -> Result<(), ReaderError> {
        match self.reader.open_wal(files).await? {
            WalEntry::Cursor(cursor) => self.wal = Some(cursor),
            WalEntry::Events(events) => {
                self.records = self.in_bounds(files.sequence, 0, events).into_iter();
            }
            WalEntry::Gone => self.parquet = Some(self.reader.open_partition(files).await?),
        }
        Ok(())
    }

    /// Pulls the next batch of a WAL segment. Every failure here comes after
    /// the segment was validated, so it means the file changed underneath the
    /// scan and is never answered from the twin: records of this segment may
    /// already have been yielded.
    async fn pull_wal_batch(&mut self, mut cursor: WalCursor) -> Result<(), ReaderError> {
        let bounds = cursor.bounds(self);
        let sequence = cursor.sequence;
        let (cursor, batch) = tokio::task::spawn_blocking(move || {
            let batch = pull_batch(
                &mut cursor.reader,
                &bounds,
                cursor.next_index,
                cursor.validated,
                SCAN_BATCH_RECORDS,
            );
            (cursor, batch)
        })
        .await
        .map_err(io::Error::other)?;
        let batch = batch.map_err(|source| ReaderError::Wal { sequence, source })?;
        self.records = batch.records.into_iter();
        if !batch.done {
            self.wal = Some(WalCursor {
                next_index: batch.next_index,
                ..cursor
            });
        }
        Ok(())
    }

    /// Pulls the next batch of a Parquet segment. A scan that has passed its
    /// `through` bound leaves the rest of the segment unread.
    async fn pull_parquet_batch(&mut self, mut cursor: ParquetCursor) -> Result<(), ReaderError> {
        let sequence = cursor.sequence;
        let (cursor, pulled) = tokio::task::spawn_blocking(move || {
            let pulled = cursor.events.next_events();
            (cursor, pulled)
        })
        .await
        .map_err(io::Error::other)?;
        let Some(events) = pulled.map_err(|source| ReaderError::Parquet { sequence, source })?
        else {
            return Ok(());
        };
        let first_index = cursor.next_index;
        let next_index = first_index + events.len() as u64;
        self.records = self.in_bounds(sequence, first_index, events).into_iter();
        let past_through = self.through.is_some_and(|through| {
            (LogOffset {
                segment: sequence,
                index: next_index,
            }) > through
        });
        if !past_through {
            self.parquet = Some(ParquetCursor {
                next_index,
                ..cursor
            });
        }
        Ok(())
    }

    /// The records of `events`, which start at record `first_index` of the
    /// segment, that fall inside the scan's bounds.
    fn in_bounds(&self, segment: u64, first_index: u64, events: Vec<LogEvent>) -> Vec<LogRecord> {
        events
            .into_iter()
            .zip(first_index..)
            .map(|(event, index)| LogRecord::new(LogOffset { segment, index }, event))
            .filter(|record| {
                self.from.is_none_or(|from| record.offset > from)
                    && self.through.is_none_or(|through| record.offset <= through)
            })
            .collect()
    }
}

/// Where a segment's records come from once its WAL was looked at.
enum WalEntry {
    /// A validated WAL to yield in batches.
    Cursor(WalCursor),
    /// The twin's events, replacing a damaged WAL.
    Events(Vec<LogEvent>),
    /// No WAL to read, so the partition holds the segment.
    Gone,
}

impl SequentialScanReader {
    /// The WAL wins while it exists: the compactor removes a WAL only after its
    /// Parquet verified, so while the WAL exists it is the only copy known
    /// good and a twin beside it may be partial or stale.
    async fn open_wal(&self, files: &SegmentFiles) -> Result<WalEntry, ReaderError> {
        let sequence = files.sequence;
        let Some(wal) = files.wal.clone() else {
            return Ok(WalEntry::Gone);
        };
        let closed = !files.open;
        let opened = tokio::task::spawn_blocking(move || open_validated(&wal, closed))
            .await
            .map_err(io::Error::other)?;
        match opened {
            Ok(Some((reader, validated))) => {
                if files.parquet {
                    self.ensure_twin_agrees(sequence, validated as usize)
                        .await?;
                }
                Ok(WalEntry::Cursor(WalCursor {
                    sequence,
                    closed,
                    reader,
                    next_index: 0,
                    validated,
                }))
            }
            Ok(None) => Ok(WalEntry::Gone), // Compacted after the directory was listed.
            Err(source) => self
                .fall_back_to_twin(files, source)
                .await
                .map(WalEntry::Events),
        }
    }

    async fn list(
        &self,
        from: Option<LogOffset>,
        through: Option<LogOffset>,
    ) -> Result<Vec<SegmentFiles>, ReaderError> {
        let dir = self.dir.clone();
        tokio::task::spawn_blocking(move || list_segments(&dir, from, through))
            .await
            .map_err(io::Error::other)?
    }

    /// A closed partition from the log directory, or from the archive when the
    /// directory no longer has it.
    async fn open_partition(&self, files: &SegmentFiles) -> Result<ParquetCursor, ReaderError> {
        let sequence = files.sequence;
        let Some(archived) = &files.archived else {
            return self.open_twin(sequence).await;
        };
        if files.parquet {
            match self.open_twin(sequence).await {
                Err(ReaderError::Parquet {
                    source: CompactError::Store(object_store::Error::NotFound { .. }),
                    ..
                }) => {}
                other => return other,
            }
        }
        let archived = archived.clone();
        tokio::task::spawn_blocking(move || open_archived(sequence, &archived))
            .await
            .map_err(io::Error::other)?
    }

    async fn open_twin(&self, sequence: u64) -> Result<ParquetCursor, ReaderError> {
        open_parquet(self.store.as_ref(), sequence)
            .await
            .map(|events| ParquetCursor::new(sequence, events))
            .map_err(|source| ReaderError::Parquet { sequence, source })
    }

    async fn read_twin(&self, sequence: u64) -> Result<Vec<LogEvent>, ReaderError> {
        read_parquet(self.store.as_ref(), sequence)
            .await
            .map_err(|source| ReaderError::Parquet { sequence, source })
    }

    /// A twin whose footer cannot be read is ignored, since the WAL is the
    /// authority; one that counts other events than the WAL does means one of
    /// them lost records, so the scan stops instead of picking a side.
    async fn ensure_twin_agrees(
        &self,
        sequence: u64,
        wal_events: usize,
    ) -> Result<(), ReaderError> {
        let wal_events = wal_events as u64;
        match read_event_count(self.store.as_ref(), sequence).await {
            Ok(parquet_events) if parquet_events == wal_events => Ok(()),
            Ok(parquet_events) => Err(ReaderError::TwinMismatch {
                sequence,
                wal_events,
                parquet_events,
            }),
            Err(CompactError::Store(object_store::Error::NotFound { .. })) => Ok(()),
            Err(CompactError::Store(error)) => Err(ReaderError::Store(error)),
            Err(error) => {
                tracing::warn!(sequence, %error, "parquet twin has no readable event count, trusting the wal");
                Ok(())
            }
        }
    }

    /// A damaged WAL is replaced by its Parquet twin only when the twin
    /// verifies by its own stamps; otherwise the damage is the error.
    async fn fall_back_to_twin(
        &self,
        files: &SegmentFiles,
        source: WalError,
    ) -> Result<Vec<LogEvent>, ReaderError> {
        let sequence = files.sequence;
        let damaged = ReaderError::Wal { sequence, source };
        if !files.parquet {
            return Err(damaged);
        }
        match self.read_twin(sequence).await {
            Ok(events) => {
                tracing::warn!(sequence, error = %damaged, "wal is damaged, reading its parquet twin");
                Ok(events)
            }
            Err(twin_error) => {
                tracing::warn!(sequence, error = %twin_error, "parquet twin of a damaged wal does not verify");
                Err(damaged)
            }
        }
    }
}

/// An archived partition. A file the manifest names but the disk lacks is an
/// unreachable archive, which fails the scan instead of skipping events.
fn open_archived(sequence: u64, path: &Path) -> Result<ParquetCursor, ReaderError> {
    let file = match fs::File::open(path) {
        Ok(file) => file,
        Err(error) if error.kind() == io::ErrorKind::NotFound => {
            return Err(ReaderError::PartitionUnreachable {
                first_segment: sequence,
                last_segment: sequence,
                path: path.to_path_buf(),
            })
        }
        Err(error) => return Err(error.into()),
    };
    ParquetEvents::open(file, sequence)
        .map(|events| ParquetCursor::new(sequence, events))
        .map_err(|source| ReaderError::Parquet { sequence, source })
}

/// The segments from `from` through `through`, after checking that none of
/// them is missing.
fn list_segments(
    dir: &Path,
    from: Option<LogOffset>,
    through: Option<LogOffset>,
) -> Result<Vec<SegmentFiles>, ReaderError> {
    // WAL files are listed first: a compaction between the two listings then
    // shows up as a Parquet beside a WAL file, never as a segment in neither.
    let wals = segment_paths(dir)?;
    let parquets = numbered_files(dir, PARQUET_EXTENSION)?;
    let open = open_segment_sequences(&wals);
    let mut segments = BTreeMap::new();
    for (sequence, wal) in wals {
        let files = SegmentFiles {
            sequence,
            wal: Some(wal),
            parquet: false,
            open: open.contains(&sequence),
            archived: None,
        };
        segments.insert(sequence, files);
    }
    for (sequence, _) in parquets {
        segments
            .entry(sequence)
            .or_insert(SegmentFiles {
                sequence,
                wal: None,
                parquet: false,
                open: false,
                archived: None,
            })
            .parquet = true;
    }
    for partition in read_manifest(dir)? {
        segments
            .entry(partition.sequence)
            .or_insert(SegmentFiles {
                sequence: partition.sequence,
                wal: None,
                parquet: false,
                open: false,
                archived: None,
            })
            .archived = Some(partition.path);
    }

    let start = from.map_or(0, |from| from.segment);
    let end = through.map_or(u64::MAX, |through| through.segment);
    let mut expected = start;
    let mut wanted = Vec::new();
    for (sequence, files) in segments {
        if !(start..=end).contains(&sequence) {
            continue;
        }
        if sequence != expected {
            return Err(ReaderError::MissingSegment { sequence: expected });
        }
        expected = sequence.saturating_add(1);
        wanted.push(files);
    }
    Ok(wanted)
}

#[cfg(test)]
mod tests {
    use std::fs::{self, OpenOptions};
    use std::io::Write;
    use std::ops::Range;

    use futures_util::StreamExt;
    use tempfile::TempDir;

    use super::*;
    use crate::compactor::PARQUET_PULL_ROWS;
    use crate::event::{LogPayload, TombstoneTable, TombstoneTarget};
    use crate::fixtures::{
        compact_segments, event, frame_len, parquet_path, put_parquet, rotating_config, snapshot,
        wal_path, write_log,
    };
    use crate::wal::frames::FrameReader;
    use crate::wal::{encode_frame, read_segment, SystemClock, WalWriter, HEADER_BYTES};
    use crate::LogWriter;

    type Logged = Vec<(LogOffset, LogEvent)>;

    const PER_SEGMENT: usize = 2;
    /// Seven events at two per segment: segments 0 to 2 are closed and
    /// segment 3 is the open tail holding one event.
    const EVENTS: usize = 7;
    const CLOSED: [u64; 3] = [0, 1, 2];
    const GARBAGE: &[u8] = b"not a parquet file";

    fn at(segment: u64, index: u64) -> LogOffset {
        LogOffset { segment, index }
    }

    fn standard_log() -> (TempDir, Logged) {
        let dir = tempfile::tempdir().expect("temp dir");
        let logged = write_log(dir.path(), EVENTS, PER_SEGMENT);
        (dir, logged)
    }

    fn local_reader(dir: &Path) -> SequentialScanReader {
        SequentialScanReader::local(dir).expect("reader")
    }

    fn pair(record: LogRecord) -> (LogOffset, LogEvent) {
        (record.offset, record.event)
    }

    /// The records before the stream's first error, and that error. Asserts
    /// the stream ends right after an error instead of skipping past it.
    async fn drain(mut stream: LogStream) -> (Logged, Option<ReaderError>) {
        let mut records = Vec::new();
        while let Some(item) = stream.next().await {
            match item {
                Ok(record) => records.push(pair(record)),
                Err(error) => {
                    assert!(
                        stream.next().await.is_none(),
                        "a scan must stop at its error"
                    );
                    return (records, Some(error));
                }
            }
        }
        (records, None)
    }

    async fn scanned(dir: &Path, from: Option<LogOffset>) -> (Logged, Option<ReaderError>) {
        drain(local_reader(dir).scan(from)).await
    }

    /// Every record of a scan that must not fail.
    async fn records(dir: &Path, from: Option<LogOffset>) -> Logged {
        let (records, error) = scanned(dir, from).await;
        assert!(error.is_none(), "scan failed: {error:?}");
        records
    }

    fn after(logged: &Logged, from: Option<LogOffset>) -> Logged {
        logged
            .iter()
            .filter(|(offset, _)| from.is_none_or(|from| *offset > from))
            .cloned()
            .collect()
    }

    fn before_segment(logged: &Logged, sequence: u64) -> Logged {
        logged
            .iter()
            .filter(|(offset, _)| offset.segment < sequence)
            .cloned()
            .collect()
    }

    fn segment_events(logged: &Logged, sequence: u64) -> Vec<LogEvent> {
        logged
            .iter()
            .filter(|(offset, _)| offset.segment == sequence)
            .map(|(_, event)| event.clone())
            .collect()
    }

    /// The bytes of the Parquet object for `sequence` holding `events`.
    async fn parquet_bytes(sequence: u64, events: &[LogEvent]) -> Vec<u8> {
        let scratch = tempfile::tempdir().expect("temp dir");
        put_parquet(scratch.path(), sequence, events).await;
        fs::read(parquet_path(scratch.path(), sequence)).expect("read parquet")
    }

    /// Files that cannot stand in for the Parquet of segment 1.
    async fn broken_parquets(events: &[LogEvent]) -> Vec<(&'static str, Vec<u8>)> {
        let whole = parquet_bytes(1, events).await;
        vec![
            ("garbage bytes", GARBAGE.to_vec()),
            ("zero byte file", Vec::new()),
            ("truncated file", whole[..whole.len() / 2].to_vec()),
            (
                "stamped for another segment",
                parquet_bytes(11, events).await,
            ),
        ]
    }

    /// Compacts `sequences` but puts the WAL file back, the state a crash
    /// leaves between the verified Parquet and the WAL removal.
    async fn compact_keeping_wal(dir: &Path, sequences: &[u64]) {
        for sequence in sequences {
            let wal = fs::read(wal_path(dir, *sequence)).expect("read wal");
            compact_segments(dir, &[*sequence]).await;
            fs::write(wal_path(dir, *sequence), wal).expect("restore wal");
        }
    }

    fn append_bytes(path: &Path, bytes: &[u8]) {
        OpenOptions::new()
            .append(true)
            .open(path)
            .expect("open segment")
            .write_all(bytes)
            .expect("append bytes");
    }

    /// The start of a real record cut short, as an interrupted append leaves it.
    fn torn_record() -> Vec<u8> {
        let scratch = tempfile::tempdir().expect("temp dir");
        let mut writer =
            WalWriter::open_with_system_clock(scratch.path(), rotating_config(PER_SEGMENT))
                .expect("open wal");
        writer.append(&event(900)).expect("append event");
        let mut bytes = fs::read(wal_path(scratch.path(), 0)).expect("read wal");
        bytes.truncate(bytes.len() - 3);
        bytes
    }

    /// Flips a payload byte of the first record, a checksum failure that is not
    /// at the tail when the segment holds more records.
    fn corrupt_first_record(path: &Path) {
        let mut bytes = fs::read(path).expect("read segment");
        bytes[HEADER_BYTES + 1] ^= 0xFF;
        fs::write(path, bytes).expect("write segment");
    }

    fn append_all(writer: &mut WalWriter<SystemClock>, logged: &mut Logged, range: Range<usize>) {
        for index in range {
            let offset = writer.append(&event(index)).expect("append");
            logged.push((offset, event(index)));
        }
    }

    #[tokio::test]
    async fn full_scan_yields_every_event_in_write_order_with_its_segment_and_index() {
        // Arrange
        let cases: [(&str, &[u64], &[u64]); 7] = [
            ("nothing compacted", &[], &[]),
            ("first segment compacted", &[0], &[]),
            ("middle segment compacted", &[1], &[]),
            ("all closed segments compacted", &CLOSED, &[]),
            ("first and last closed compacted", &[0, 2], &[]),
            ("one wal beside its parquet twin", &[], &[1]),
            ("every closed wal beside its twin", &[], &CLOSED),
        ];
        for (label, compacted, twinned) in cases {
            let (dir, logged) = standard_log();
            compact_segments(dir.path(), compacted).await;
            compact_keeping_wal(dir.path(), twinned).await;

            // Act
            let scanned = records(dir.path(), None).await;

            // Assert
            assert_eq!(scanned, logged, "{label}");
        }
    }

    #[tokio::test]
    async fn the_wal_wins_over_a_twin_whose_stamped_count_it_cannot_contradict() {
        // Arrange
        let (_, logged) = standard_log();
        let events = segment_events(&logged, 1);
        let mut twins = broken_parquets(&events).await;
        twins.push((
            "same count, other content",
            parquet_bytes(1, &[event(50), event(51)]).await,
        ));
        for (label, twin) in twins {
            let (dir, logged) = standard_log();
            fs::write(parquet_path(dir.path(), 1), twin).expect("write twin");

            // Act
            let scanned = records(dir.path(), None).await;

            // Assert
            assert_eq!(scanned, logged, "{label}");
        }
    }

    #[tokio::test]
    async fn a_twin_counting_other_events_than_the_wal_is_a_typed_error() {
        // Arrange
        let cases = [
            ("parquet holds fewer", 1, 2),
            ("parquet holds more", 3, 2),
            ("wal cut at a record boundary", 2, 1),
        ];
        for (label, parquet_events, wal_events) in cases {
            let (dir, logged) = standard_log();
            let mut events = segment_events(&logged, 1);
            events.resize_with(parquet_events, || event(99));
            fs::write(parquet_path(dir.path(), 1), parquet_bytes(1, &events).await)
                .expect("write twin");
            OpenOptions::new()
                .write(true)
                .open(wal_path(dir.path(), 1))
                .expect("open wal")
                .set_len(wal_events * frame_len(&event(0)))
                .expect("cut wal");

            // Act
            let (scanned, error) = scanned(dir.path(), None).await;

            // Assert
            assert_eq!(scanned, before_segment(&logged, 1), "{label}");
            assert!(
                matches!(
                    error,
                    Some(ReaderError::TwinMismatch { sequence: 1, wal_events: w, parquet_events: p })
                        if w == wal_events && p == parquet_events as u64
                ),
                "{label}: {error:?}"
            );
        }
    }

    #[tokio::test]
    async fn a_damaged_wal_falls_back_to_a_parquet_twin_that_verifies() {
        // Arrange
        type Damage = fn(&Path);
        let cases: [(&str, Damage); 2] = [
            ("torn tail", |path| append_bytes(path, &torn_record())),
            ("corrupt first record", corrupt_first_record),
        ];
        for (label, damage) in cases {
            let (dir, logged) = standard_log();
            compact_keeping_wal(dir.path(), &[1]).await;
            damage(&wal_path(dir.path(), 1));

            // Act
            let scanned = records(dir.path(), None).await;

            // Assert
            assert_eq!(scanned, logged, "{label}");
        }
    }

    #[tokio::test]
    async fn a_damaged_wal_beside_a_twin_that_does_not_verify_is_a_typed_error() {
        // Arrange
        let (_, logged) = standard_log();
        for (label, twin) in broken_parquets(&segment_events(&logged, 1)).await {
            let (dir, logged) = standard_log();
            corrupt_first_record(&wal_path(dir.path(), 1));
            fs::write(parquet_path(dir.path(), 1), twin).expect("write twin");

            // Act
            let (scanned, error) = scanned(dir.path(), None).await;

            // Assert
            assert_eq!(scanned, before_segment(&logged, 1), "{label}");
            assert!(
                matches!(error, Some(ReaderError::Wal { sequence: 1, .. })),
                "{label}"
            );
        }
    }

    #[tokio::test]
    async fn scan_from_an_offset_is_exclusive_and_the_same_before_and_after_compaction() {
        // Arrange
        let (dir, logged) = standard_log();
        let last = logged.last().expect("events").0;
        let mut offsets = vec![None];
        offsets.extend(logged.iter().map(|(offset, _)| Some(*offset)));
        offsets.extend(
            [
                at(last.segment, last.index + 50),
                at(last.segment + 1, 0),
                at(u64::MAX, u64::MAX),
            ]
            .map(Some),
        );
        let mut uncompacted = Vec::new();
        for from in &offsets {
            uncompacted.push(records(dir.path(), *from).await);
        }

        // Act
        compact_segments(dir.path(), &CLOSED).await;

        // Assert
        for (from, before) in offsets.iter().zip(&uncompacted) {
            assert_eq!(before, &after(&logged, *from), "before, from {from:?}");
            assert_eq!(
                &records(dir.path(), *from).await,
                before,
                "compacted, from {from:?}"
            );
        }
    }

    #[tokio::test]
    async fn scan_through_stops_after_the_record_at_through_and_reads_no_later_segment() {
        // Arrange
        let (dir, logged) = standard_log();
        compact_segments(dir.path(), &CLOSED).await;
        let reader = local_reader(dir.path());
        let reader: &dyn LogReader = &reader;
        let mut froms = vec![None];
        froms.extend(logged.iter().map(|(offset, _)| Some(*offset)));
        let mut throughs: Vec<LogOffset> = logged.iter().map(|(offset, _)| *offset).collect();
        throughs.push(at(99, 0));

        for from in froms {
            for through in &throughs {
                // Act
                let (scanned, error) = drain(reader.scan_through(from, *through)).await;

                // Assert
                let expected: Logged = after(&logged, from)
                    .into_iter()
                    .filter(|(offset, _)| offset <= through)
                    .collect();
                assert!(error.is_none(), "from {from:?} through {through:?}");
                assert_eq!(scanned, expected, "from {from:?} through {through:?}");
            }
        }
        fs::write(parquet_path(dir.path(), 2), GARBAGE).expect("corrupt a later segment");
        let (scanned, error) = drain(reader.scan_through(None, at(1, 1))).await;
        assert!(error.is_none());
        assert_eq!(scanned, before_segment(&logged, 2));
    }

    #[tokio::test]
    async fn nothing_to_read_yields_nothing_and_a_log_written_later_is_picked_up() {
        // Arrange
        type Setup = fn(&Path);
        let cases: [(&str, Setup); 3] = [
            ("empty directory", |_| {}),
            ("only a log id", |dir| {
                fs::write(dir.join("log.id"), uuid::Uuid::now_v7().to_string()).expect("write id");
            }),
            ("an open segment with no records", |dir| {
                WalWriter::open_with_system_clock(dir, rotating_config(PER_SEGMENT))
                    .expect("open wal");
            }),
        ];
        for (label, setup) in cases {
            let dir = tempfile::tempdir().expect("temp dir");
            setup(dir.path());

            // Act
            let empty = scanned(dir.path(), None).await;
            let logged = write_log(dir.path(), 1, PER_SEGMENT);

            // Assert
            assert_eq!(empty.0, Logged::new(), "{label}");
            assert!(empty.1.is_none(), "{label}");
            assert_eq!(records(dir.path(), None).await, logged, "{label}");
        }
    }

    #[tokio::test]
    async fn a_missing_segment_is_a_typed_error_before_any_record_is_yielded() {
        // Arrange
        let cases = [
            ("front gap", vec![0], None, Some(0)),
            ("middle gap", vec![1], None, Some(1)),
            ("gap after the cursor", vec![2], Some(at(0, 1)), Some(2)),
            (
                "the cursor's segment is missing",
                vec![1],
                Some(at(1, 1)),
                Some(1),
            ),
            ("gap before the cursor", vec![0, 1], Some(at(2, 0)), None),
        ];
        for (label, removed, from, missing) in cases {
            let (dir, logged) = standard_log();
            compact_segments(dir.path(), &CLOSED).await;
            for sequence in removed {
                fs::remove_file(parquet_path(dir.path(), sequence)).expect("remove segment");
            }

            // Act
            let (scanned, error) = scanned(dir.path(), from).await;

            // Assert
            match missing {
                Some(sequence) => {
                    assert!(scanned.is_empty(), "{label}");
                    assert!(
                        matches!(error, Some(ReaderError::MissingSegment { sequence: s }) if s == sequence),
                        "{label}: {error:?}"
                    );
                }
                None => {
                    assert!(error.is_none(), "{label}");
                    assert_eq!(scanned, after(&logged, from), "{label}");
                }
            }
        }
    }

    #[tokio::test]
    async fn a_corrupt_parquet_without_a_wal_twin_is_a_typed_error_naming_the_segment() {
        // Arrange
        let (_, logged) = standard_log();
        for (label, corrupt) in broken_parquets(&segment_events(&logged, 1)).await {
            let (dir, logged) = standard_log();
            compact_segments(dir.path(), &CLOSED).await;
            fs::write(parquet_path(dir.path(), 1), corrupt).expect("write");

            // Act
            let (scanned, error) = scanned(dir.path(), None).await;

            // Assert
            assert_eq!(scanned, before_segment(&logged, 1), "{label}");
            assert!(
                matches!(error, Some(ReaderError::Parquet { sequence: 1, .. })),
                "{label}"
            );
            let message = error.expect("error").to_string();
            assert!(message.contains("segment 1"), "{label}: {message}");
        }
    }

    #[tokio::test]
    async fn a_valid_parquet_holding_no_events_yields_nothing_for_its_segment() {
        // Arrange
        let (dir, logged) = standard_log();
        compact_segments(dir.path(), &CLOSED).await;
        put_parquet(dir.path(), 1, &[]).await;

        // Act
        let scanned = records(dir.path(), None).await;

        // Assert
        let expected: Logged = logged
            .iter()
            .filter(|(offset, _)| offset.segment != 1)
            .cloned()
            .collect();
        assert_eq!(scanned, expected);
    }

    #[tokio::test]
    async fn a_torn_tail_on_an_open_wal_segment_is_dropped_without_an_error() {
        // Arrange
        type Setup = fn(&Path);
        let cases: [(&str, Setup); 2] = [
            ("the highest segment", |dir| {
                append_bytes(&wal_path(dir, 3), &torn_record());
            }),
            ("below an empty successor", |dir| {
                append_bytes(&wal_path(dir, 3), &torn_record());
                fs::write(wal_path(dir, 4), b"").expect("failed rotation's successor");
            }),
        ];
        for (label, setup) in cases {
            let (dir, logged) = standard_log();
            compact_segments(dir.path(), &CLOSED).await;
            setup(dir.path());

            // Act
            let scanned = records(dir.path(), None).await;

            // Assert
            assert_eq!(scanned, logged, "{label}");
        }
    }

    #[tokio::test]
    async fn damage_in_a_wal_segment_without_a_twin_is_a_typed_error_that_stops_the_scan() {
        // Arrange
        type Damage = fn(&Path);
        let cases: [(&str, usize, usize, u64, Damage); 3] = [
            (
                "torn tail of a closed segment",
                EVENTS,
                PER_SEGMENT,
                1,
                |path| {
                    append_bytes(path, &torn_record());
                },
            ),
            (
                "corrupt first record",
                EVENTS,
                PER_SEGMENT,
                1,
                corrupt_first_record,
            ),
            (
                "corrupt record before the end of the open segment",
                8,
                3,
                2,
                corrupt_first_record,
            ),
        ];
        for (label, events, per_segment, damaged, damage) in cases {
            let dir = tempfile::tempdir().expect("temp dir");
            let logged = write_log(dir.path(), events, per_segment);
            damage(&wal_path(dir.path(), damaged));

            // Act
            let (scanned, error) = scanned(dir.path(), None).await;

            // Assert
            assert_eq!(scanned, before_segment(&logged, damaged), "{label}");
            assert!(
                matches!(error, Some(ReaderError::Wal { sequence, .. }) if sequence == damaged),
                "{label}"
            );
        }
    }

    #[tokio::test]
    async fn files_that_are_not_log_segments_are_ignored() {
        // Arrange
        let (dir, logged) = standard_log();
        compact_segments(dir.path(), &CLOSED).await;
        for name in [
            "notes.txt",
            "9.wal",
            "+3.wal",
            "00000000000000000009.wal.tmp",
            "00000000000000000009.parquet.tmp",
            "99999999999999999999.txt",
            "log.id.tmp",
        ] {
            fs::write(dir.path().join(name), b"stray").expect("write stray file");
        }
        fs::create_dir(wal_path(dir.path(), 9)).expect("stray dir");
        fs::create_dir(parquet_path(dir.path(), 8)).expect("stray dir");

        // Act
        let scanned = records(dir.path(), None).await;

        // Assert
        assert_eq!(scanned, logged);
    }

    #[tokio::test]
    async fn scanning_never_modifies_the_directory() {
        // Arrange
        let (mixed, logged) = standard_log();
        compact_segments(mixed.path(), &[0, 1]).await;
        fs::write(parquet_path(mixed.path(), 2), GARBAGE).expect("write");
        append_bytes(&wal_path(mixed.path(), 3), &torn_record());
        fs::write(mixed.path().join("notes.txt"), b"stray").expect("write stray file");
        let (corrupt, _) = standard_log();
        compact_segments(corrupt.path(), &CLOSED).await;
        fs::write(parquet_path(corrupt.path(), 1), GARBAGE).expect("write");
        let (torn, _) = standard_log();
        append_bytes(&wal_path(torn.path(), 1), &torn_record());
        let empty = tempfile::tempdir().expect("temp dir");
        assert_eq!(records(mixed.path(), None).await, logged);

        for dir in [mixed, corrupt, torn, empty] {
            let before = snapshot(dir.path());

            // Act
            scanned(dir.path(), None).await;
            scanned(dir.path(), Some(at(1, 0))).await;

            // Assert
            assert_eq!(snapshot(dir.path()), before);
        }
    }

    #[tokio::test]
    async fn a_scan_started_before_appends_returns_a_prefix_with_later_records_of_its_open_segment()
    {
        // Arrange
        let dir = tempfile::tempdir().expect("temp dir");
        let mut writer =
            WalWriter::open_with_system_clock(dir.path(), rotating_config(PER_SEGMENT))
                .expect("open wal");
        let mut logged = Logged::new();
        append_all(&mut writer, &mut logged, 0..3);
        let mut stream = local_reader(dir.path()).scan(None);
        let first = pair(
            stream
                .next()
                .await
                .expect("first item")
                .expect("first record"),
        );

        // Act
        append_all(&mut writer, &mut logged, 3..7);
        let (rest, error) = drain(stream).await;

        // Assert
        assert!(error.is_none());
        let seen = [vec![first], rest].concat();
        assert_eq!(
            seen,
            logged[..4],
            "events 0 to 3, the last one appended after the scan began"
        );
    }

    #[tokio::test]
    async fn scans_racing_a_rotating_writer_only_ever_see_a_prefix_of_the_log() {
        // Arrange
        const TOTAL: usize = 60;
        const ATTEMPTS: usize = 5;
        let mut saw_partial_prefix = false;
        for _ in 0..ATTEMPTS {
            let dir = tempfile::tempdir().expect("temp dir");
            let writer_dir = dir.path().to_path_buf();
            let writer = std::thread::spawn(move || {
                let mut writer = WalWriter::open(&writer_dir, rotating_config(4), SystemClock)
                    .expect("open wal");
                let mut logged = Logged::new();
                append_all(&mut writer, &mut logged, 0..TOTAL);
                logged
            });

            // Act
            let mut racing = Vec::new();
            while !writer.is_finished() {
                let (scan, error) = scanned(dir.path(), None).await;
                assert!(error.is_none(), "a racing scan must not fail: {error:?}");
                racing.push(scan);
            }
            let logged = writer.join().expect("writer thread");

            // Assert
            for (number, scan) in racing.iter().enumerate() {
                assert_eq!(scan, &logged[..scan.len()], "racing scan {number}");
            }
            assert_eq!(records(dir.path(), None).await, logged);
            saw_partial_prefix = racing
                .iter()
                .any(|scan| !scan.is_empty() && scan.len() < TOTAL);
            if saw_partial_prefix {
                break;
            }
        }
        assert!(
            saw_partial_prefix,
            "no scan overlapped the writer in {ATTEMPTS} attempts"
        );
    }

    #[tokio::test]
    async fn compacting_listed_segments_mid_scan_does_not_change_what_the_scan_yields() {
        // Arrange
        let (dir, mut logged) = standard_log();
        let mut stream = local_reader(dir.path()).scan(None);
        let first = pair(
            stream
                .next()
                .await
                .expect("first item")
                .expect("first record"),
        );

        // Act
        compact_segments(dir.path(), &CLOSED).await;
        let (rest, error) = drain(stream).await;

        // Assert
        assert!(error.is_none());
        assert_eq!([vec![first], rest].concat(), logged);

        // Arrange: the listed open segment rotates and is compacted mid-scan
        let (dir, _) = standard_log();
        let mut stream = local_reader(dir.path()).scan(None);
        let first = pair(
            stream
                .next()
                .await
                .expect("first item")
                .expect("first record"),
        );
        let mut writer =
            WalWriter::open_with_system_clock(dir.path(), rotating_config(PER_SEGMENT))
                .expect("open wal");
        append_all(&mut writer, &mut logged, EVENTS..EVENTS + 2);

        // Act
        compact_segments(dir.path(), &[3]).await;
        let (rest, error) = drain(stream).await;

        // Assert
        assert!(error.is_none());
        assert_eq!(
            [vec![first], rest].concat(),
            logged[..EVENTS + 1],
            "up to segment 3, now Parquet"
        );
    }

    #[tokio::test]
    async fn a_scan_reads_only_the_segments_it_reaches() {
        // Arrange
        let (dir, logged) = standard_log();
        compact_segments(dir.path(), &CLOSED).await;
        let mut stream = local_reader(dir.path()).scan(None);
        let first = pair(
            stream
                .next()
                .await
                .expect("first item")
                .expect("first record"),
        );

        // Act
        fs::write(parquet_path(dir.path(), 2), GARBAGE).expect("corrupt a later segment");
        let (rest, error) = drain(stream).await;
        let taken: Vec<_> = local_reader(dir.path()).scan(None).take(1).collect().await;

        // Assert
        assert_eq!([vec![first], rest].concat(), before_segment(&logged, 2));
        assert!(matches!(
            error,
            Some(ReaderError::Parquet { sequence: 2, .. })
        ));
        assert!(
            matches!(taken.as_slice(), [Ok(_)]),
            "take(1) never reaches segment 2"
        );

        // Arrange: a resume cursor skips the corrupt segment before it
        let (dir, logged) = standard_log();
        compact_segments(dir.path(), &CLOSED).await;
        fs::write(parquet_path(dir.path(), 0), GARBAGE).expect("corrupt an earlier segment");

        // Act
        let resumed = records(dir.path(), Some(at(1, 0))).await;

        // Assert
        assert_eq!(resumed, after(&logged, Some(at(1, 0))));
    }

    const LONG_SEGMENT: usize = 200;
    /// Records in the open-WAL cut-back tests, and how many survive the cut.
    const OPEN_WAL_RECORDS: usize = 10;
    const RECORDS_KEPT_AFTER_CUT: usize = OPEN_WAL_RECORDS - 1;
    /// Records of a closed WAL cut back to this many are no longer all there.
    const CLOSED_WAL_KEPT_RECORDS: u64 = 99;
    /// The `BufReader` capacity: a file under it sits in the buffer after the
    /// first read.
    const READ_BUFFER_BYTES: u64 = 8 * 1024;
    const PAYLOAD_BUFFER_BOUND: usize = 4 * 1024;

    /// An event of a few dozen bytes, with a distinct id per index below 1000.
    fn small_event(index: usize) -> LogEvent {
        let mut small = event(index);
        small.event_id = format!("e{index:03}");
        small.source = "s".into();
        small.payload = LogPayload::Tombstone(vec![TombstoneTarget {
            table: TombstoneTable::Nodes,
            id: "n".into(),
        }]);
        small
    }

    fn small_events(count: usize) -> Vec<LogEvent> {
        (0..count).map(small_event).collect()
    }

    fn frame_of(event: &LogEvent) -> Vec<u8> {
        let payload = event.encode().expect("encode event");
        encode_frame(payload.len() as u32, &payload)
    }

    fn write_wal(dir: &Path, sequence: u64, events: &[LogEvent]) -> PathBuf {
        let path = wal_path(dir, sequence);
        fs::write(&path, events.iter().flat_map(frame_of).collect::<Vec<u8>>()).expect("write wal");
        path
    }

    /// Segment 0 holding `count` small events, closed by a one record
    /// segment 1, with everything the scan yields in order.
    fn closed_wal(dir: &Path, count: usize) -> (Vec<LogEvent>, Logged) {
        let events = small_events(count);
        write_wal(dir, 0, &events);
        write_wal(dir, 1, &[small_event(count)]);
        let mut logged: Logged = events
            .iter()
            .zip(0..)
            .map(|(event, index)| (at(0, index), event.clone()))
            .collect();
        logged.push((at(1, 0), small_event(count)));
        (events, logged)
    }

    fn whole_bounds(closed: bool) -> SegmentBounds {
        SegmentBounds {
            segment: 0,
            closed,
            from: None,
            through: None,
        }
    }

    /// What a whole-segment read yields for the segment inside the bounds.
    fn reference(path: &Path, bounds: &SegmentBounds) -> Logged {
        read_segment(path, bounds.closed)
            .expect("read segment")
            .expect("segment exists")
            .into_iter()
            .zip(0..)
            .map(|(event, index)| (at(bounds.segment, index), event))
            .filter(|(offset, _)| {
                bounds.from.is_none_or(|from| *offset > from)
                    && bounds.through.is_none_or(|through| *offset <= through)
            })
            .collect()
    }

    fn cursor_over(path: &Path, closed: bool) -> WalCursor {
        let (reader, validated) = open_validated(path, closed)
            .expect("validate segment")
            .expect("segment exists");
        WalCursor {
            sequence: 0,
            closed,
            reader,
            next_index: 0,
            validated,
        }
    }

    fn next_batch(cursor: &mut WalCursor, bounds: &SegmentBounds) -> Result<Batch, WalError> {
        let batch = pull_batch(
            &mut cursor.reader,
            bounds,
            cursor.next_index,
            cursor.validated,
            SCAN_BATCH_RECORDS,
        )?;
        cursor.next_index = batch.next_index;
        Ok(batch)
    }

    /// The length to cut a segment of ten equal frames back to.
    type CutFor = fn(u64) -> u64;

    fn truncate_in_place(path: &Path, len: u64) {
        OpenOptions::new()
            .write(true)
            .open(path)
            .expect("open wal")
            .set_len(len)
            .expect("truncate wal");
    }

    #[test]
    fn a_wal_is_pulled_in_batches_without_reading_ahead() {
        // Arrange
        let cases = [
            (63, vec![63]),
            (64, vec![64]),
            (65, vec![64, 1]),
            (200, vec![64, 64, 64, 8]),
        ];
        for (count, expected) in cases {
            let dir = tempfile::tempdir().expect("temp dir");
            let path = write_wal(dir.path(), 0, &small_events(count));
            let mut cursor = cursor_over(&path, true);
            let bounds = whole_bounds(true);
            let mut sizes = Vec::new();

            // Act
            loop {
                let frames = FrameReader::frames_read();
                let batch = next_batch(&mut cursor, &bounds).expect("pull batch");

                // Assert
                assert_eq!(
                    FrameReader::frames_read() - frames,
                    batch.records.len(),
                    "{count} records: frames read"
                );
                assert!(cursor.reader.buffer_capacity() < PAYLOAD_BUFFER_BOUND);
                sizes.push(batch.records.len());
                if batch.done {
                    break;
                }
            }
            assert_eq!(sizes, expected, "{count} records");
        }
    }

    #[tokio::test]
    async fn a_parquet_segment_is_pulled_in_bounded_batches_without_reading_ahead() {
        // Arrange
        let cases = [
            (PARQUET_PULL_ROWS - 1, vec![PARQUET_PULL_ROWS - 1]),
            (PARQUET_PULL_ROWS, vec![PARQUET_PULL_ROWS]),
            (PARQUET_PULL_ROWS + 1, vec![PARQUET_PULL_ROWS, 1]),
            (
                2 * PARQUET_PULL_ROWS + 5,
                vec![PARQUET_PULL_ROWS, PARQUET_PULL_ROWS, 5],
            ),
        ];
        for (count, expected) in cases {
            let dir = tempfile::tempdir().expect("temp dir");
            put_parquet(dir.path(), 0, &small_events(count)).await;
            let file = fs::File::open(parquet_path(dir.path(), 0)).expect("open parquet");
            let mut cursor = ParquetCursor::new(0, ParquetEvents::open(file, 0).expect("open"));
            let mut sizes = Vec::new();

            // Act
            loop {
                let rows = ParquetEvents::rows_decoded();
                let pulled = cursor.events.next_events().expect("pull batch");

                // Assert
                let Some(events) = pulled else { break };
                assert_eq!(
                    ParquetEvents::rows_decoded() - rows,
                    events.len(),
                    "{count} records: rows decoded"
                );
                sizes.push(events.len());
            }
            assert_eq!(sizes, expected, "{count} records");
        }
    }

    #[tokio::test]
    async fn a_bounded_scan_of_a_long_parquet_segment_equals_the_reference_read() {
        // Arrange
        let dir = tempfile::tempdir().expect("temp dir");
        let events = small_events(3 * PARQUET_PULL_ROWS);
        put_parquet(dir.path(), 0, &events).await;
        let from = at(0, PARQUET_PULL_ROWS as u64 + 10);
        let through = at(0, 2 * PARQUET_PULL_ROWS as u64 + 10);
        let expected: Logged = events
            .iter()
            .zip(0..)
            .map(|(event, index)| (at(0, index), event.clone()))
            .filter(|(offset, _)| *offset > from && *offset <= through)
            .collect();

        // Act
        let (scanned, error) =
            drain(local_reader(dir.path()).scan_through(Some(from), through)).await;

        // Assert
        assert!(error.is_none(), "{error:?}");
        assert_eq!(scanned, expected);
    }

    #[tokio::test]
    async fn a_bounded_scan_of_a_long_wal_equals_the_reference_read() {
        // Arrange
        let dir = tempfile::tempdir().expect("temp dir");
        closed_wal(dir.path(), LONG_SEGMENT);
        let bounds = SegmentBounds {
            from: Some(at(0, 50)),
            through: Some(at(0, 150)),
            ..whole_bounds(true)
        };

        // Act
        let (scanned, error) = drain(
            local_reader(dir.path()).scan_through(bounds.from, bounds.through.expect("through")),
        )
        .await;

        // Assert
        assert!(error.is_none(), "{error:?}");
        assert_eq!(scanned, reference(&wal_path(dir.path(), 0), &bounds));
    }

    #[test]
    fn a_wal_rewritten_in_place_under_a_buffered_reader_is_an_incomplete_segment() {
        // Arrange
        const RECORDS: usize = 100;
        let dir = tempfile::tempdir().expect("temp dir");
        let path = write_wal(dir.path(), 0, &small_events(RECORDS));
        let file_len = fs::metadata(&path).expect("metadata").len();
        assert!(file_len < READ_BUFFER_BYTES, "{file_len} bytes");
        let mut cursor = cursor_over(&path, true);
        let bounds = whole_bounds(true);
        let first = next_batch(&mut cursor, &bounds).expect("first batch");
        assert_eq!(first.records.len(), SCAN_BATCH_RECORDS);
        truncate_in_place(&path, file_len / RECORDS as u64 * CLOSED_WAL_KEPT_RECORDS);

        // Act
        let second = next_batch(&mut cursor, &bounds);

        // Assert
        assert!(
            matches!(second, Err(WalError::IncompleteSegment { .. })),
            "{second:?}"
        );
    }

    #[test]
    fn a_closed_wal_with_a_payload_damaged_in_place_after_the_first_batch_is_an_incomplete_segment()
    {
        // Arrange
        const RECORDS: usize = 400;
        const DAMAGED_INDEX: u64 = 300;
        let dir = tempfile::tempdir().expect("temp dir");
        let path = write_wal(dir.path(), 0, &small_events(RECORDS));
        let frame = fs::metadata(&path).expect("metadata").len() / RECORDS as u64;
        let damaged_at = (DAMAGED_INDEX * frame) as usize + HEADER_BYTES;
        assert!(damaged_at as u64 > 2 * READ_BUFFER_BYTES, "{damaged_at}");
        let mut cursor = cursor_over(&path, true);
        let bounds = whole_bounds(true);
        next_batch(&mut cursor, &bounds).expect("first batch");
        let mut bytes = fs::read(&path).expect("read wal");
        bytes[damaged_at] ^= 0xFF;
        fs::write(&path, bytes).expect("damage payload in place");

        // Act
        let outcome = loop {
            match next_batch(&mut cursor, &bounds) {
                Ok(batch) if !batch.done => {}
                other => break other,
            }
        };

        // Assert
        assert!(
            matches!(outcome, Err(WalError::IncompleteSegment { .. })),
            "{outcome:?}"
        );
    }

    #[tokio::test]
    async fn a_wal_rewritten_mid_scan_stops_the_scan_without_falling_back_to_its_twin() {
        // Arrange
        const RECORDS: usize = 100;
        let dir = tempfile::tempdir().expect("temp dir");
        let (events, logged) = closed_wal(dir.path(), RECORDS);
        put_parquet(dir.path(), 0, &events).await;
        let path = wal_path(dir.path(), 0);
        let file_len = fs::metadata(&path).expect("metadata").len();
        let mut stream = local_reader(dir.path()).scan(None);
        let mut first = Logged::new();
        for _ in 0..SCAN_BATCH_RECORDS {
            first.push(pair(
                stream
                    .next()
                    .await
                    .expect("item")
                    .expect("record of the first batch"),
            ));
        }
        truncate_in_place(&path, file_len / RECORDS as u64 * CLOSED_WAL_KEPT_RECORDS);

        // Act
        let (rest, error) = drain(stream).await;

        // Assert
        assert!(rest.is_empty(), "no record after the first batch");
        assert_eq!(first, logged[..SCAN_BATCH_RECORDS]);
        assert!(
            matches!(
                error,
                Some(ReaderError::Wal {
                    sequence: 0,
                    source: WalError::IncompleteSegment { .. }
                })
            ),
            "{error:?}"
        );
    }

    #[tokio::test]
    async fn a_wal_unlinked_mid_scan_is_still_read_through_the_held_file() {
        // Arrange
        let dir = tempfile::tempdir().expect("temp dir");
        let (events, logged) = closed_wal(dir.path(), LONG_SEGMENT);
        put_parquet(dir.path(), 0, &events).await;
        let mut stream = local_reader(dir.path()).scan(None);
        let first = pair(stream.next().await.expect("item").expect("first record"));

        // Act
        fs::remove_file(wal_path(dir.path(), 0)).expect("unlink wal");
        let (rest, error) = drain(stream).await;

        // Assert
        assert!(error.is_none(), "{error:?}");
        assert_eq!([vec![first], rest].concat(), logged);
    }

    #[test]
    fn a_record_appended_to_an_open_wal_between_the_passes_is_not_yielded() {
        // Arrange
        let dir = tempfile::tempdir().expect("temp dir");
        let path = write_wal(dir.path(), 0, &small_events(OPEN_WAL_RECORDS));
        let mut cursor = cursor_over(&path, false);
        append_bytes(&path, &frame_of(&small_event(OPEN_WAL_RECORDS)));

        // Act
        let batch = next_batch(&mut cursor, &whole_bounds(false)).expect("pull batch");

        // Assert
        assert_eq!(batch.records.len(), OPEN_WAL_RECORDS);
        assert!(batch.done);
    }

    #[test]
    fn an_open_wal_cut_back_between_the_passes_ends_cleanly_unless_through_needs_the_lost_record() {
        // Arrange
        let cuts: [(&str, CutFor); 2] = [
            ("after the last surviving record", |frame| {
                RECORDS_KEPT_AFTER_CUT as u64 * frame
            }),
            ("in the middle of the first lost record", |frame| {
                RECORDS_KEPT_AFTER_CUT as u64 * frame + frame / 2
            }),
        ];
        let through = Some(at(0, RECORDS_KEPT_AFTER_CUT as u64));
        for (label, cut) in cuts {
            let dir = tempfile::tempdir().expect("temp dir");
            let path = write_wal(dir.path(), 0, &small_events(OPEN_WAL_RECORDS));
            let whole = reference(&path, &whole_bounds(false));
            let frame = fs::metadata(&path).expect("metadata").len() / OPEN_WAL_RECORDS as u64;
            let mut unbounded = cursor_over(&path, false);
            let mut bounded = cursor_over(&path, false);
            truncate_in_place(&path, cut(frame));

            // Act
            let open_ended = next_batch(&mut unbounded, &whole_bounds(false));
            let through_lost = next_batch(
                &mut bounded,
                &SegmentBounds {
                    through,
                    ..whole_bounds(false)
                },
            );

            // Assert
            let batch = open_ended.expect("an unbounded scan stops cleanly");
            let yielded: Logged = batch.records.into_iter().map(pair).collect();
            assert_eq!(yielded, whole[..RECORDS_KEPT_AFTER_CUT], "{label}");
            assert!(batch.done, "{label}");
            assert!(
                matches!(through_lost, Err(WalError::IncompleteSegment { .. })),
                "{label}: {through_lost:?}"
            );
        }
    }

    #[test]
    fn a_wal_that_is_gone_is_none_and_an_empty_open_wal_pulls_nothing() {
        // Arrange
        let dir = tempfile::tempdir().expect("temp dir");
        let empty = write_wal(dir.path(), 0, &[]);

        // Act
        let gone = open_validated(&wal_path(dir.path(), 5), true).expect("validate");
        let batch =
            next_batch(&mut cursor_over(&empty, false), &whole_bounds(false)).expect("pull");

        // Assert
        assert!(gone.is_none());
        assert!(batch.records.is_empty());
        assert!(batch.done);
    }
}
