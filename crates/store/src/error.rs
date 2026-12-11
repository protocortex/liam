// SPDX-License-Identifier: Apache-2.0
//! One error type, backend-neutral. A backend maps its native error into
//! `Engine`, which keeps the native error as a boxed source, or into
//! `Backend(String)` when the failure is built from text only, so the crate's
//! public API does not name any one engine's error type.
//!
//! `Display` includes the cause on purpose, because most callers print the plain form.

use thiserror::Error;

#[derive(Debug, Error)]
pub enum Error {
    #[error("backend: {0}")]
    Backend(String),

    /// The engine failed a statement. The source is the engine's own error;
    /// `busy` is true when it means the database was busy or locked.
    #[error("backend: {source}")]
    Engine {
        #[source]
        source: Box<dyn std::error::Error + Send + Sync>,
        busy: bool,
    },

    #[error("serialize attributes: {0}")]
    Attributes(#[from] serde_json::Error),

    #[error("embedding dimension mismatch: expected {expected}, got {got}")]
    Dimension { expected: usize, got: usize },

    /// An embedding has a component that is NaN or infinite, so it has no
    /// signature to keep.
    #[error("embedding component {index} is not a finite number")]
    NonFiniteEmbedding { index: usize },

    /// A binary signature has a different width than the one it is compared to.
    #[error("signature width mismatch: expected {expected} words, got {got}")]
    SignatureWidth { expected: usize, got: usize },

    /// A stored tier is neither `hot` nor `cold`. It is never read as a default.
    #[error("unknown tier: {0}")]
    UnknownTier(String),

    /// A demotion was given a move to the hot tier, or a promotion one to the
    /// cold tier.
    #[error("expected a move to the {expected} tier")]
    UnexpectedTierMove { expected: &'static str },

    #[error("node not found: {0}")]
    NodeNotFound(String),

    /// A stored or supplied derivation is none of `recorded`, `extracted`, or
    /// `inferred`. It is never read as a default, so a typo cannot pass as data.
    #[error("unknown derivation: {0}")]
    UnknownDerivation(String),

    /// A summary was offered with no source events, so it could not be traced.
    /// Names the child set, never the summary text.
    #[error("the summary for child set {0} has no source events")]
    SummaryWithoutSources(String),

    /// A summary that was to be closed is not open: unknown, or closed already.
    #[error("summary {0} is not open")]
    SummaryNotOpen(String),

    #[error("no live node matches handle {0}")]
    HandleNotFound(String),

    /// Two or more live nodes share the prefix the client sent. Carries every
    /// candidate in full because the client was shown a 13-character handle
    /// (ADR-0001 Amendment 3) and cannot lengthen it without being told what
    /// the alternatives are.
    #[error("handle {handle} matches more than one live node: {}", .candidates.join(", "))]
    AmbiguousHandle {
        handle: String,
        candidates: Vec<String>,
    },

    /// The conditional INSERT in `Graph::relate` wrote no row. The message
    /// names which of its three guards refused.
    #[error("relate refused: {0}")]
    RelateRefused(String),

    /// A guard of the conditional edge INSERT flipped between the insert and
    /// the read that diagnoses it, so a retry would land. Kept apart from
    /// `RelateRefused` so a replay never mistakes it for a verdict on the data.
    #[error("a concurrent write took the row, retry")]
    ConcurrentWrite,

    /// The engine refused a statement on a constraint (foreign key, NOT NULL,
    /// UNIQUE). The same statement against the same data fails again.
    #[error("constraint violated: {0}")]
    Constraint(String),

    /// An `EpisodeRef::New(i)` passed to `Graph::ingest_episode` named an
    /// index outside the bounds of that call's own `nodes` list.
    #[error("invalid reference: {0}")]
    InvalidReference(String),

    /// `validate_scope` rejected a `scope` value: empty after trimming, over
    /// the length cap, an invalid character, or a malformed `/`-segment shape.
    /// Carries the specific reason.
    #[error("invalid scope: {0}")]
    InvalidScope(String),

    /// The event log refused an append. The source keeps the writer's own
    /// error, so a poisoned writer stays distinguishable from an I/O failure.
    #[error("event log append failed: {0}")]
    LogAppend(#[from] liam_log::wal::WalError),

    /// A write targets a key group that is being deleted or is deleted.
    #[error("key group {0} is being deleted or is deleted, nothing may be written under it")]
    KeyGroupLocked(String),

    /// An event could not be sealed, so it was not appended.
    #[error("event could not be sealed: {0}")]
    Sealing(String),

    /// The blocking task that runs an append panicked or was cancelled, so
    /// whether the record reached the log is unknown.
    #[error("event log append task failed: {0}")]
    LogTask(String),

    /// A write's log record is not reconciled with the projection. The store
    /// refuses logged writes until it is reopened.
    #[error("a logged write is not reconciled with the log; reopen the store")]
    LogPoisoned,

    /// A lineage store outside the database could not find, purge or verify
    /// what a delete job named. Names the store and the cause, never the rows.
    #[error("lineage store {store}: {reason}")]
    LineageStore { store: String, reason: String },

    /// A step of the database scrub failed. Names the step, never the rows.
    #[error("scrub step {step} failed: {reason}")]
    ScrubStep { step: &'static str, reason: String },

    /// The write-ahead log could not be emptied: a reader still holds frames,
    /// or a frame is not yet in the database file. The scrub is run again.
    #[error(
        "the write-ahead log is not empty (busy: {busy}, {checkpointed} of {log_frames} frames \
         checkpointed)"
    )]
    ScrubIncomplete {
        busy: bool,
        log_frames: i64,
        checkpointed: i64,
    },

    /// The dedup filter file could not be written.
    #[error("dedup filter file: {0}")]
    FilterFile(#[from] std::io::Error),

    /// The dedup filter could not be sized for the hash index.
    #[error("dedup filter sizing is invalid: {0}")]
    BloomConfig(#[from] liam_log::dedup::BloomConfigError),

    /// The store was last written through a different log, so its cursor
    /// offsets mean nothing to this one.
    #[error(
        "the store belongs to log {store}, not to the log {log} it was opened with; \
         open the store with the log directory of log {store}, or rebuild it from this log"
    )]
    LogIdMismatch { store: uuid::Uuid, log: uuid::Uuid },

    /// The store has applied records the log does not hold, so the log is
    /// older than the store or lost its tail.
    #[error(
        "the store's cursor is at {cursor}, beyond {end}; \
         restore the missing log segments or rebuild the store from the log",
        end = log_end(.head)
    )]
    CursorBeyondLog {
        cursor: liam_log::LogOffset,
        head: Option<liam_log::LogOffset>,
    },

    /// The log could not be scanned.
    #[error("event log read failed: {0}")]
    LogRead(#[from] liam_log::reader::ReaderError),

    /// Replay found some rows of an event in the store and others missing, which
    /// no write of this store leaves behind.
    #[error("event {0} is only partly in the store")]
    PartlyApplied(String),

    /// A rebuild or a log check needs an event log and the store has none.
    #[error("the store has no event log attached; open it with the log it was written through")]
    NoEventLog,

    /// A rebuild asked to start from an empty projection found rows in it.
    #[error(
        "the store already holds projected rows; a rebuild that clears them \
         has to be asked for, with a mode that does"
    )]
    ProjectionNotEmpty,

    /// The live nodes and edges are not the multiset of row hashes the log
    /// says they should be, even when the counts agree.
    #[error(
        "{subject} does not match the log: expected {expected} live rows, \
         found {found}, with {missing} missing and {unexpected} unexpected; {advice}",
        subject = .against.subject(),
        advice = .against.advice()
    )]
    RebuildMismatch {
        against: MismatchSource,
        expected: usize,
        found: usize,
        missing: usize,
        unexpected: usize,
    },

    /// A replacing rebuild would delete rows from a log that has no record at
    /// all, which is a log that was lost or pointed at the wrong place.
    #[error(
        "the log is empty but the store holds {rows_unknown_to_log} live rows \
         the log does not know; a rebuild would delete them all, so check the \
         log directory first"
    )]
    EmptyLogWouldWipe { rows_unknown_to_log: usize },

    /// A replacing rebuild would delete rows to take on a log other than the
    /// one the store was built from, which is only allowed onto an empty store.
    #[error(
        "the store belongs to log {store} and holds {rows_unknown_to_log} live \
         rows log {log} does not know; a rebuild would delete them, so open the \
         store with the log directory of log {store}, or start from an empty store"
    )]
    ForeignLogWouldWipe {
        store: uuid::Uuid,
        log: uuid::Uuid,
        rows_unknown_to_log: usize,
    },

    /// A rebuild asked to keep the stored vectors, which are not as wide as the
    /// store is configured for, so they could not be put back.
    #[error(
        "the stored vectors have {stored} dimensions but embedding_dims is {configured}; \
         set embedding_dims to {stored}, or rebuild without keeping the vectors so they \
         are embedded again"
    )]
    KeptVectorWidth { stored: usize, configured: usize },

    /// A log table holds a value no write of this store produces, so the
    /// store was edited or damaged outside it.
    #[error("the log state in the store is corrupt: {0}")]
    CorruptLogState(String),

    /// A row of extraction state holds a value its column cannot legally have.
    #[error("the extraction state in the store is corrupt: {0}")]
    CorruptExtractionState(String),

    /// A batch was quarantined before any failure was recorded for it.
    #[error("batch {batch_key} has no recorded failure, so it cannot be quarantined")]
    ExtractionBatchUnknown { batch_key: String },

    /// An extraction cursor was asked to move behind where it already is, which
    /// would make the extractor read records it has done again.
    #[error(
        "the {extractor} extraction cursor is at {stored}, so it cannot move back to {attempted}"
    )]
    ExtractionCursorRegressed {
        extractor: &'static str,
        stored: liam_log::LogOffset,
        attempted: liam_log::LogOffset,
    },

    /// A log offset has a part above `i64::MAX`, which the database cannot hold.
    #[error("the log offset {0} does not fit the extraction cursor columns")]
    ExtractionOffsetOutOfRange(liam_log::LogOffset),

    /// A batch has failed `u32::MAX` times already, so counting one more would wrap.
    #[error("batch {batch_key} has no room left to count another failure")]
    ExtractionCounterOverflow { batch_key: String },

    /// A fact or the end of one named no log event it came from.
    #[error("a fact needs at least one source event")]
    FactWithoutSource,

    /// A trust score outside `[0.0, 1.0]`, or not a number.
    #[error("trust score {0} is not a number between 0.0 and 1.0")]
    InvalidFactTrust(f64),

    /// A fact whose validity would not start before it ends.
    #[error("a fact cannot be valid from {valid_from} until {valid_until}")]
    InvalidFactInterval { valid_from: i64, valid_until: i64 },

    /// A retention rule that keeps nodes for no time or less, which would delete every node of its kind.
    #[error("retention for kind {kind:?} must keep nodes for at least 1 ms, got {max_age_ms} ms")]
    InvalidRetention { kind: String, max_age_ms: i64 },

    /// A batch of facts is longer than one transaction may hold, so nothing was written.
    #[error("a batch of {len} facts is over the limit of {max}")]
    FactBatchTooLarge { len: usize, max: usize },

    /// One fact of a batch was refused, so none of the batch was written.
    /// `index` is the fact's position in the batch.
    #[error("fact {index} of the batch was refused: {source}")]
    FactInBatch {
        index: usize,
        #[source]
        source: Box<Error>,
    },

    /// A fact row holds a value its column cannot legally have.
    #[error("the fact state in the store is corrupt: {0}")]
    CorruptFactState(String),

    /// The store holds rows the log does not record yet, so a logged write
    /// would sit ahead of them and a replay could not apply it.
    #[error("the store has rows the log does not hold yet: run the backfill first")]
    BackfillRequired,

    /// A snapshot could not be written, read, or used as asked.
    #[error("snapshot: {0}")]
    Snapshot(String),

    /// A snapshot's metadata is unreadable or not in a format this build knows,
    /// so it is not restored.
    #[error("the snapshot is corrupt: {0}")]
    SnapshotCorrupt(String),

    /// A snapshot's database file is not the file whose size and checksum were
    /// recorded when it was taken.
    #[error(
        "snapshot {snapshot_id} does not match its recorded size and checksum, \
         so the file was damaged or replaced after it was taken; restore another snapshot"
    )]
    SnapshotChecksumMismatch { snapshot_id: String },

    /// The snapshot was taken against another log than the store's.
    #[error(
        "snapshot was taken against log {snapshot}, but this store's log is {store}; \
         restore a snapshot taken from this store"
    )]
    SnapshotLogMismatch {
        snapshot: uuid::Uuid,
        store: uuid::Uuid,
    },

    /// The snapshot covers more of the log than the log now holds.
    #[error(
        "the snapshot covers the log up to {cursor}, but the log ends at {end}; \
         the log lost records the snapshot holds, so the snapshot is not restored",
        end = log_end(.head)
    )]
    SnapshotAheadOfLog {
        cursor: liam_log::LogOffset,
        head: Option<liam_log::LogOffset>,
    },

    /// A snapshot of a store without a log cannot be placed against the log of
    /// a store that has one.
    #[error(
        "snapshot {snapshot_id} was taken without an event log, so its position in \
         the log is unknown; restore a snapshot taken with the log attached"
    )]
    SnapshotWithoutLog { snapshot_id: String },

    /// A restore could not put the snapshot in place, or finish an earlier
    /// interrupted one. The live database and its `-wal` are as they were
    /// unless the message says the swap itself completed.
    #[error("restore failed: {0}")]
    RestoreFailed(String),
}

/// What the log's live rows were compared with when they did not match.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MismatchSource {
    /// The rows the replay produced. The store is as the replay left it.
    Log,
    /// The rows the store held before the rebuild, which had not touched it.
    PriorProjection,
}

impl MismatchSource {
    fn subject(self) -> &'static str {
        match self {
            Self::Log => "the rebuilt projection",
            Self::PriorProjection => "the projection",
        }
    }

    fn advice(self) -> &'static str {
        match self {
            Self::Log => {
                "the log and the store disagree, so restore the missing log segments \
                 or the database from a backup before trusting this store"
            }
            Self::PriorProjection => {
                "nothing was changed; unexpected rows are what rows_unknown_to_log counts \
                 and the Replace mode drops them, and a store that is only behind the \
                 log is brought up to date with catch_up"
            }
        }
    }
}

fn log_end(head: &Option<liam_log::LogOffset>) -> String {
    match head {
        Some(head) => format!("the log head at {head}"),
        None => "an empty log".to_string(),
    }
}

impl Error {
    /// True when the database was busy or locked by another connection, so
    /// the same statement may succeed if it is tried again later.
    #[must_use]
    pub fn is_busy(&self) -> bool {
        matches!(self, Self::Engine { busy: true, .. })
    }

    /// The engine's message when this error came from the engine.
    pub(crate) fn engine_message(&self) -> Option<String> {
        match self {
            Self::Engine { source, .. } => Some(source.to_string()),
            _ => None,
        }
    }
}

pub type Result<T> = std::result::Result<T, Error>;

#[cfg(test)]
mod tests {
    use liam_log::LogOffset;
    use uuid::Uuid;

    use super::*;

    #[test]
    fn a_wrapped_cause_is_the_source_and_is_in_the_plain_text() {
        // Arrange
        let cause = std::io::Error::other("disk is full");

        // Act
        let error = Error::FilterFile(cause);

        // Assert
        let source = std::error::Error::source(&error).expect("the io error is the source");
        assert!(source.to_string().contains("disk is full"));
        assert!(error.to_string().contains("disk is full"), "{error}");
    }

    #[test]
    fn a_batch_refusal_keeps_the_inner_error_as_its_source() {
        // Arrange
        let error = Error::FactInBatch {
            index: 2,
            source: Box::new(Error::FactWithoutSource),
        };

        // Act
        let text = error.to_string();

        // Assert
        let source = std::error::Error::source(&error).expect("the inner error is the source");
        assert!(source.to_string().contains("at least one source event"));
        assert!(text.contains("at least one source event"), "{text}");
    }

    #[test]
    fn an_engine_error_keeps_its_source_and_reports_busy_only_when_flagged() {
        // Arrange
        let busy = Error::Engine {
            source: Box::new(std::io::Error::other("database is locked")),
            busy: true,
        };
        let other = Error::Engine {
            source: Box::new(std::io::Error::other("disk image is malformed")),
            busy: false,
        };

        // Act
        let texts = (busy.to_string(), other.to_string());

        // Assert
        assert!(busy.is_busy());
        assert!(!other.is_busy());
        assert!(std::error::Error::source(&busy).is_some());
        assert!(texts.0.contains("database is locked"), "{}", texts.0);
        assert!(texts.1.contains("disk image is malformed"), "{}", texts.1);
        assert!(!Error::Backend("database is locked".into()).is_busy());
    }

    #[test]
    fn a_locked_database_prints_the_text_it_always_did() {
        // Arrange
        let error = Error::Engine {
            source: Box::new(std::io::Error::other("database is locked")),
            busy: true,
        };

        // Act
        let text = error.to_string();

        // Assert
        assert_eq!(text, "backend: database is locked");
    }

    #[test]
    fn a_cursor_beyond_an_empty_log_names_the_log_as_empty_and_says_what_to_do() {
        // Arrange
        let error = Error::CursorBeyondLog {
            cursor: LogOffset {
                segment: 1,
                index: 3,
            },
            head: None,
        };

        // Act
        let message = error.to_string();

        // Assert
        assert_eq!(
            message,
            "the store's cursor is at segment 1, record 3, beyond an empty log; \
             restore the missing log segments or rebuild the store from the log"
        );
    }

    #[test]
    fn a_cursor_beyond_the_head_names_both_positions() {
        // Arrange
        let error = Error::CursorBeyondLog {
            cursor: LogOffset {
                segment: 2,
                index: 0,
            },
            head: Some(LogOffset {
                segment: 1,
                index: 9,
            }),
        };

        // Act
        let message = error.to_string();

        // Assert
        assert!(
            message.contains("segment 2, record 0, beyond the log head at segment 1, record 9;"),
            "{message}"
        );
    }

    #[test]
    fn a_mismatch_gives_the_advice_that_fits_what_was_compared() {
        // Arrange
        let mismatch = |against| Error::RebuildMismatch {
            against,
            expected: 5,
            found: 3,
            missing: 3,
            unexpected: 1,
        };

        // Act
        let prior = mismatch(MismatchSource::PriorProjection).to_string();
        let rebuilt = mismatch(MismatchSource::Log).to_string();

        // Assert
        assert_eq!(
            prior,
            "the projection does not match the log: expected 5 live rows, found 3, with 3 \
             missing and 1 unexpected; nothing was changed; unexpected rows are what \
             rows_unknown_to_log counts and the Replace mode drops them, and a store that \
             is only behind the log is brought up to date with catch_up"
        );
        assert_eq!(
            rebuilt,
            "the rebuilt projection does not match the log: expected 5 live rows, found 3, \
             with 3 missing and 1 unexpected; the log and the store disagree, so restore \
             the missing log segments or the database from a backup before trusting this store"
        );
    }

    #[test]
    fn a_log_id_mismatch_ends_with_how_to_recover() {
        // Arrange
        let (store, log) = (Uuid::from_u128(1), Uuid::from_u128(2));

        // Act
        let message = Error::LogIdMismatch { store, log }.to_string();

        // Assert
        assert!(
            message.ends_with(&format!(
                "open the store with the log directory of log {store}, or rebuild it from this log"
            )),
            "{message}"
        );
    }
}
