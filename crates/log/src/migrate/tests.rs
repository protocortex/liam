// SPDX-License-Identifier: Apache-2.0

use std::io::Read;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use futures_util::StreamExt;

use super::*;
use crate::crypto::TestMaster;
use crate::envelope::tests::{page, seal_before_page_keys};
use crate::envelope::OpeningReader;
use crate::event::{LogPayload, NodeRow, CURRENT_SCHEMA_VERSION};
use crate::fixtures::{compact_segments, parquet_path, wal_path};
use crate::reader::{LogReader, SequentialScanReader};
use crate::wal::{WalConfig, WalWriter};
use crate::LogWriter;

mod state_tests;

const EVENTS: usize = 40;
const SUBJECTS: usize = 5;
const SECRET: &str = "secret content";

fn node_event(index: usize) -> LogEvent {
    LogEvent {
        event_id: format!("event-{index:03}"),
        content_hash: [index as u8; 32],
        source: "client".into(),
        trust_score: 0.9,
        observed_at: 1_000,
        ingested_at: 2_000,
        encryption_key_id: None,
        schema_version: CURRENT_SCHEMA_VERSION,
        payload: LogPayload::NodeWrite(NodeRow {
            id: format!("node-{index:03}"),
            kind: "fact".into(),
            label: format!("label {index}"),
            content: format!("{SECRET} {index}"),
            producer: "agent-a".into(),
            attributes: "{}".into(),
            scope: Some("proj/a".into()),
            subject: Some(format!("subject-{}", index % SUBJECTS)),
            confidence: 0.75,
            valid_from: 1_000,
            valid_from_supplied: true,
            valid_until: 9_000,
            tx_from: 2_000,
            tx_to: 9_000,
            derivation: None,
            basis: Vec::new(),
        }),
    }
}

struct Fixture {
    dir: tempfile::TempDir,
    _keys: tempfile::TempDir,
    registry: Arc<KeyRegistry>,
    plain: Vec<LogEvent>,
}

/// A plaintext log of `EVENTS` events over several segments, the first two
/// compacted to Parquet beside their WAL files' removal.
async fn plaintext_log() -> Fixture {
    let dir = tempfile::tempdir().unwrap();
    let keys = tempfile::tempdir().unwrap();
    let registry = Arc::new(KeyRegistry::open(keys.path(), Arc::new(TestMaster::new(2))).unwrap());
    let config = WalConfig {
        segment_max_bytes: 1_500,
        rotate_interval_secs: u64::MAX,
    };
    let mut writer = WalWriter::open_with_system_clock(dir.path(), config).unwrap();
    let plain: Vec<LogEvent> = (0..EVENTS).map(node_event).collect();
    for event in &plain {
        writer.append(event).unwrap();
    }
    drop(writer);
    compact_segments(dir.path(), &[0, 1]).await;
    Fixture {
        dir,
        _keys: keys,
        registry,
        plain,
    }
}

fn run(fixture: &Fixture, fault: &dyn MigrateFault) -> Result<MigrateReport, MigrateError> {
    seal_log(
        fixture.dir.path(),
        &Sealer::new(Arc::clone(&fixture.registry)),
        &fixture.registry,
        &mut NodeKeyHints::default(),
        fault,
    )
}

async fn opened(fixture: &Fixture) -> Vec<(crate::LogOffset, LogEvent)> {
    let reader = OpeningReader::new(
        SequentialScanReader::local(fixture.dir.path()).unwrap(),
        Arc::clone(&fixture.registry),
    );
    reader
        .scan(None)
        .map(|record| {
            let record = record.expect("record");
            (record.offset, record.event)
        })
        .collect()
        .await
}

async fn raw(fixture: &Fixture) -> Vec<(crate::LogOffset, LogEvent)> {
    SequentialScanReader::local(fixture.dir.path())
        .unwrap()
        .scan(None)
        .map(|record| {
            let record = record.expect("record");
            (record.offset, record.event)
        })
        .collect()
        .await
}

fn file_bytes(dir: &Path) -> Vec<u8> {
    let mut all = Vec::new();
    for entry in fs::read_dir(dir).unwrap() {
        let path = entry.unwrap().path();
        if path.is_file() {
            all.extend(fs::read(path).unwrap());
        }
    }
    all
}

fn contains(haystack: &[u8], needle: &str) -> bool {
    haystack
        .windows(needle.len())
        .any(|window| window == needle.as_bytes())
}

/// Fails once at `step`, as a crash there would.
struct CrashAt {
    step: MigrateStep,
    fired: AtomicBool,
}

impl CrashAt {
    fn new(step: MigrateStep) -> Self {
        Self {
            step,
            fired: AtomicBool::new(false),
        }
    }
}

impl MigrateFault for CrashAt {
    fn reached(&self, step: MigrateStep, _sequence: u64) -> io::Result<()> {
        if step == self.step && !self.fired.swap(true, Ordering::SeqCst) {
            return Err(io::Error::other("simulated crash"));
        }
        Ok(())
    }
}

#[tokio::test]
async fn every_event_reads_back_with_its_offset_and_id_and_no_plaintext_is_left() {
    // Arrange
    let fixture = plaintext_log().await;
    let before = raw(&fixture).await;
    assert!(contains(&file_bytes(fixture.dir.path()), SECRET));

    // Act
    let report = run(&fixture, &NoFault).unwrap();

    // Assert
    let after = opened(&fixture).await;
    assert_eq!(after.len(), EVENTS);
    for ((offset, original), (sealed_offset, event)) in before.iter().zip(&after) {
        assert_eq!(offset, sealed_offset);
        assert_eq!(original.event_id, event.event_id);
        assert_eq!(original.payload, event.payload);
    }
    assert!(report.partitions_rewritten >= 3);
    assert_eq!(report.events_sealed, EVENTS as u64);
    assert!(!contains(&file_bytes(fixture.dir.path()), SECRET));
    assert!(!fixture.dir.path().join(STATE_FILE).exists());
    assert!(parquet_path(fixture.dir.path(), 0).exists());
}

#[tokio::test]
async fn the_plaintext_file_is_zeroed_before_it_is_unlinked() {
    // Arrange
    let fixture = plaintext_log().await;
    let mut held = File::open(wal_path(fixture.dir.path(), 2)).unwrap();

    // Act
    run(&fixture, &NoFault).unwrap();

    // Assert
    let mut left = Vec::new();
    held.read_to_end(&mut left).unwrap();
    assert!(!left.is_empty());
    assert!(left.iter().all(|byte| *byte == 0));
}

#[tokio::test]
async fn a_crash_at_any_step_is_finished_by_the_next_run() {
    for step in [
        MigrateStep::Written,
        MigrateStep::Verified,
        MigrateStep::Zeroed,
    ] {
        // Arrange
        let fixture = plaintext_log().await;
        let crashed = run(&fixture, &CrashAt::new(step));

        // Act
        let resumed = run(&fixture, &NoFault);

        // Assert
        assert!(crashed.is_err(), "{step:?}");
        resumed.unwrap();
        let after = opened(&fixture).await;
        assert_eq!(after.len(), EVENTS, "{step:?}");
        for (index, (_, event)) in after.iter().enumerate() {
            assert_eq!(event.payload, fixture.plain[index].payload, "{step:?}");
        }
        assert!(
            !contains(&file_bytes(fixture.dir.path()), SECRET),
            "{step:?}"
        );
        assert!(!fixture.dir.path().join(STATE_FILE).exists(), "{step:?}");
    }
}

#[tokio::test]
async fn a_crash_before_the_copy_verified_leaves_the_plaintext_whole() {
    // Arrange
    let fixture = plaintext_log().await;

    // Act
    let crashed = run(&fixture, &CrashAt::new(MigrateStep::Written));

    // Assert
    assert!(crashed.is_err());
    let events = raw(&fixture).await;
    assert_eq!(events.len(), EVENTS);
    assert!(events.iter().zip(&fixture.plain).all(|((_, a), b)| a == b));
}

#[tokio::test]
async fn a_wal_shorter_than_its_parquet_twin_is_refused_and_the_twin_is_kept() {
    // Arrange
    let fixture = plaintext_log().await;
    let dir = fixture.dir.path();
    let parquet = parquet_path(dir, 0);
    let before = fs::read(&parquet).unwrap();
    fs::write(wal_path(dir, 0), frame_of(&fixture.plain[0], false)).unwrap();

    // Act
    let result = run(&fixture, &NoFault);

    // Assert
    assert!(
        matches!(
            result,
            Err(MigrateError::WalShorterThanParquet {
                sequence: 0,
                wal_events: 1,
                ..
            })
        ),
        "{result:?}"
    );
    assert_eq!(fs::read(&parquet).unwrap(), before);
}

#[tokio::test]
async fn a_second_run_changes_nothing() {
    // Arrange
    let fixture = plaintext_log().await;
    run(&fixture, &NoFault).unwrap();
    let before = file_bytes(fixture.dir.path());

    // Act
    let report = run(&fixture, &NoFault).unwrap();

    // Assert
    assert_eq!(report, MigrateReport::default());
    assert_eq!(file_bytes(fixture.dir.path()), before);
}

#[tokio::test]
async fn a_duplicate_pointer_keeps_its_target_and_loses_its_header_hash() {
    // Arrange
    let dir = tempfile::tempdir().unwrap();
    let keys = tempfile::tempdir().unwrap();
    let registry = Arc::new(KeyRegistry::open(keys.path(), Arc::new(TestMaster::new(2))).unwrap());
    let mut duplicate = node_event(1);
    duplicate.payload = LogPayload::DuplicateOf {
        first_event_id: "event-000".into(),
    };
    let mut writer = WalWriter::open_with_system_clock(
        dir.path(),
        WalConfig {
            segment_max_bytes: 1 << 20,
            rotate_interval_secs: u64::MAX,
        },
    )
    .unwrap();
    writer.append(&node_event(0)).unwrap();
    writer.append(&duplicate).unwrap();
    drop(writer);
    let fixture = Fixture {
        dir,
        _keys: keys,
        registry,
        plain: Vec::new(),
    };

    // Act
    run(&fixture, &NoFault).unwrap();

    // Assert
    let events = raw(&fixture).await;
    assert_eq!(events[1].1.content_hash, [0; 32]);
    assert_eq!(events[1].1.payload, duplicate.payload);
    assert!(matches!(events[0].1.payload, LogPayload::Sealed(_)));
}

#[tokio::test]
async fn a_log_is_said_to_hold_sealed_records_only_once_one_is_sealed() {
    // Arrange
    let fixture = plaintext_log().await;
    let before = holds_sealed_records(fixture.dir.path()).unwrap();

    // Act
    run(&fixture, &NoFault).unwrap();

    // Assert
    assert!(!before);
    assert!(holds_sealed_records(fixture.dir.path()).unwrap());
}

/// What one record of a hand-built WAL is, relative to the check under test.
#[derive(Clone, Copy)]
enum Record {
    /// A record the check looks for.
    Hit,
    /// A valid record the check does not match.
    Miss,
    /// A record whose payload was damaged after its checksum was written.
    Damaged,
}

/// How a check ends: `Some(found)` for a normal result, `None` for the
/// corruption error.
type Verdict = Option<bool>;

fn sealed_event(index: usize) -> LogEvent {
    let keys = tempfile::tempdir().unwrap();
    let registry = Arc::new(KeyRegistry::open(keys.path(), Arc::new(TestMaster::new(2))).unwrap());
    let plain = node_event(index);
    let hints = NodeKeyHints::default().hints(&plain);
    Sealer::new(registry).seal(&plain, &hints).unwrap()
}

fn frame_of(event: &LogEvent, damaged: bool) -> Vec<u8> {
    let payload = event.encode().unwrap();
    let mut frame = encode_frame(record_length(payload.len()).unwrap(), &payload);
    if damaged {
        *frame.last_mut().unwrap() ^= 0xFF;
    }
    frame
}

fn wal_holding(layout: &[Record], hit: &LogEvent, miss: &LogEvent) -> tempfile::TempDir {
    let dir = tempfile::tempdir().unwrap();
    let bytes: Vec<u8> = layout
        .iter()
        .flat_map(|record| match record {
            Record::Hit => frame_of(hit, false),
            Record::Miss => frame_of(miss, false),
            Record::Damaged => frame_of(miss, true),
        })
        .collect();
    fs::write(wal_path(dir.path(), 0), bytes).unwrap();
    dir
}

fn verdict(result: Result<bool, MigrateError>) -> Verdict {
    match result {
        Ok(found) => Some(found),
        Err(MigrateError::Wal(WalError::Corrupt { .. })) => None,
        Err(other) => panic!("unexpected error: {other}"),
    }
}

fn early_stop_table() -> Vec<(&'static str, Vec<Record>, Verdict)> {
    use Record::{Damaged, Hit, Miss};
    vec![
        (
            "a match before a corrupt tail",
            vec![Hit, Damaged, Miss],
            Some(true),
        ),
        (
            "no match and a corrupt tail",
            vec![Miss, Damaged, Miss],
            None,
        ),
        (
            "damage before the first match",
            vec![Damaged, Hit, Miss],
            None,
        ),
        ("a match after a miss", vec![Miss, Hit], Some(true)),
        ("an empty open partition", vec![], Some(false)),
    ]
}

#[test]
fn holds_sealed_records_stops_at_the_first_match_and_never_skips_earlier_damage() {
    for (name, layout, expected) in early_stop_table() {
        // Arrange
        let dir = wal_holding(&layout, &sealed_event(0), &node_event(1));

        // Act
        let found = verdict(holds_sealed_records(dir.path()));

        // Assert
        assert_eq!(found, expected, "{name}");
    }
}

#[test]
fn holds_unsealed_records_stops_at_the_first_match_and_never_skips_earlier_damage() {
    for (name, layout, expected) in early_stop_table() {
        // Arrange
        let dir = wal_holding(&layout, &node_event(1), &sealed_event(0));

        // Act
        let found = verdict(holds_unsealed_records(dir.path()));

        // Assert
        assert_eq!(found, expected, "{name}");
    }
}

const ZSTD_LEVEL: i32 = 3;
/// What a build without page text rows reads up to.
const ORDINARY_VERSION: u32 = 7;
const PAGE_TEXT_VERSION: u32 = 8;

/// A log holding a note and a page sealed before pages had keys of their own,
/// closed as Parquet.
async fn log_with_an_old_page() -> Fixture {
    let dir = tempfile::tempdir().unwrap();
    let keys = tempfile::tempdir().unwrap();
    let registry = Arc::new(KeyRegistry::open(keys.path(), Arc::new(TestMaster::new(2))).unwrap());
    let page = page("page");
    let note = node_event(1);
    let sealed = [
        seal_before_page_keys(&registry, &note),
        seal_before_page_keys(&registry, &page),
    ];
    let config = WalConfig {
        segment_max_bytes: 1,
        rotate_interval_secs: u64::MAX,
    };
    let mut writer = WalWriter::open_with_system_clock(dir.path(), config).unwrap();
    for event in &sealed {
        writer.append(event).unwrap();
    }
    drop(writer);
    compact_segments(dir.path(), &[0, 1]).await;
    Fixture {
        dir,
        _keys: keys,
        registry,
        plain: vec![note, page],
    }
}

fn split(fixture: &Fixture) -> u64 {
    split_page_texts(
        fixture.dir.path(),
        &Sealer::new(Arc::clone(&fixture.registry)),
        &fixture.registry,
        ZSTD_LEVEL,
    )
    .unwrap()
}

fn payloads(events: &[(crate::LogOffset, LogEvent)]) -> Vec<&LogPayload> {
    events.iter().map(|(_, event)| &event.payload).collect()
}

#[tokio::test]
async fn an_old_page_in_the_log_gets_a_text_key_once_and_reads_back_the_same() {
    // Arrange
    let fixture = log_with_an_old_page().await;
    let before = opened(&fixture).await;

    // Act
    let first = split(&fixture);
    let second = split(&fixture);

    // Assert
    let after = opened(&fixture).await;
    assert_eq!((first, second), (1, 0));
    assert_eq!(payloads(&after), payloads(&before));
    assert_eq!(after.len(), fixture.plain.len());
    assert!(after.iter().zip(&before).all(|(a, b)| a.0 == b.0));
}

#[tokio::test]
async fn an_old_page_in_the_archive_gets_a_text_key_too() {
    // Arrange
    let fixture = log_with_an_old_page().await;
    let archive = tempfile::tempdir().unwrap();
    let policy = crate::archive::ArchivePolicy {
        after_days: 0,
        zstd_level: ZSTD_LEVEL,
    };
    let moved = crate::archive::archive_partitions(
        fixture.dir.path(),
        archive.path(),
        policy,
        i64::MAX,
        &crate::archive::NoFault,
    )
    .unwrap();
    let before = opened(&fixture).await;

    // Act
    let first = split(&fixture);
    let second = split(&fixture);

    // Assert
    assert!(!moved.archived.is_empty());
    assert_eq!((first, second), (1, 0));
    assert_eq!(payloads(&opened(&fixture).await), payloads(&before));
}

/// The version each record of the log is stored under, by its raw bytes, in log
/// order: the WAL files, then the Parquet files at `parquet`.
fn stored_versions(dir: &Path, parquet: &[PathBuf]) -> Vec<u32> {
    let mut versions = Vec::new();
    for (_, wal) in segment_paths(dir).unwrap() {
        let bytes = fs::read(wal).unwrap();
        let mut at = 0;
        while at < bytes.len() {
            let length = u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap()) as usize;
            versions.push(u32::from(bytes[at + crate::wal::HEADER_BYTES]));
            at += crate::wal::HEADER_BYTES + length;
        }
    }
    for path in parquet {
        let (file, rows) = crate::compactor::tests::stamped_versions(path);
        assert_eq!(
            Some(&file),
            rows.iter().max(),
            "the file is as new as its rows"
        );
        versions.extend(rows);
    }
    versions
}

#[tokio::test]
async fn only_a_record_with_a_page_text_row_is_stored_under_the_newer_version() {
    // Arrange: a note, a page and a plain record, one partition each.
    let dir = tempfile::tempdir().unwrap();
    let keys = tempfile::tempdir().unwrap();
    let archive = tempfile::tempdir().unwrap();
    let registry = Arc::new(KeyRegistry::open(keys.path(), Arc::new(TestMaster::new(2))).unwrap());
    let sealer = Sealer::new(registry);
    let seal = |event: &LogEvent| sealer.seal(event, &KeyHints::default()).unwrap();
    let events = [
        seal(&node_event(1)),
        seal(&page("page")),
        crate::fixtures::event(2),
    ];
    let config = WalConfig {
        segment_max_bytes: 1,
        rotate_interval_secs: u64::MAX,
    };
    let mut writer = WalWriter::open_with_system_clock(dir.path(), config).unwrap();
    for event in &events {
        writer.append(event).unwrap();
    }
    drop(writer);
    let expected = [ORDINARY_VERSION, PAGE_TEXT_VERSION, ORDINARY_VERSION];

    // Act
    let appended = stored_versions(dir.path(), &[]);
    compact_segments(dir.path(), &[0, 1, 2]).await;
    let closed: Vec<PathBuf> = (0..3).map(|at| parquet_path(dir.path(), at)).collect();
    let compacted = stored_versions(dir.path(), &closed);
    let policy = crate::archive::ArchivePolicy {
        after_days: 0,
        zstd_level: ZSTD_LEVEL,
    };
    crate::archive::archive_partitions(
        dir.path(),
        archive.path(),
        policy,
        i64::MAX,
        &crate::archive::NoFault,
    )
    .unwrap();
    let moved: Vec<PathBuf> = read_manifest(dir.path())
        .unwrap()
        .into_iter()
        .map(|partition| partition.path)
        .collect();
    let archived = stored_versions(dir.path(), &moved);

    // Assert
    assert_eq!(appended, expected);
    assert_eq!(compacted, expected);
    assert_eq!(archived, expected);
}

#[tokio::test]
async fn splitting_a_page_off_raises_the_version_of_that_record_alone() {
    // Arrange
    let fixture = log_with_an_old_page().await;
    let closed: Vec<PathBuf> = (0..2)
        .map(|at| parquet_path(fixture.dir.path(), at))
        .collect();
    let before = stored_versions(fixture.dir.path(), &closed);

    // Act
    split(&fixture);

    // Assert
    let after = stored_versions(fixture.dir.path(), &closed);
    assert_eq!(before, [ORDINARY_VERSION, ORDINARY_VERSION]);
    assert_eq!(after, [ORDINARY_VERSION, PAGE_TEXT_VERSION]);
}

#[tokio::test]
async fn sealed_records_that_are_all_archived_are_still_found() {
    // Arrange
    let fixture = log_with_an_old_page().await;
    let archive = tempfile::tempdir().unwrap();
    let policy = crate::archive::ArchivePolicy {
        after_days: 0,
        zstd_level: ZSTD_LEVEL,
    };
    crate::archive::archive_partitions(
        fixture.dir.path(),
        archive.path(),
        policy,
        i64::MAX,
        &crate::archive::NoFault,
    )
    .unwrap();
    let left = numbered_files(fixture.dir.path(), PARQUET_EXTENSION).unwrap();

    // Act
    let found = holds_sealed_records(fixture.dir.path()).unwrap();

    // Assert
    assert!(left.is_empty(), "{left:?}");
    assert!(found);
}
