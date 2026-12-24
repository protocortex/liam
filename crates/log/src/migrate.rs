// SPDX-License-Identifier: Apache-2.0

//! Rewrites a plaintext log as sealed records, one partition at a time.
//!
//! A partition keeps its sequence, its event ids and its record order, so every
//! cursor into the log stays valid. The sealed copy is written beside the old
//! file and checked by opening every record; only then is the plaintext file
//! overwritten with zeros and replaced. A crash at any step is finished by the
//! next run.

use std::collections::HashMap;
use std::fs::{self, File, OpenOptions};
use std::io::{self, Write};
use std::path::{Path, PathBuf};

use crate::archive::{read_manifest, ArchiveError};
use crate::compactor::{
    archived_parquet_bytes, decode_parquet, segment_parquet_bytes, CompactError,
};
use crate::crypto::KeyRegistry;
use crate::envelope::{
    named_lineages, needs_sealing, open_record, outside_edge_sources, row_keys, KeyHints,
    OpenError, RowKind, SealError, Sealer, SplitError,
};
use crate::event::{EventError, LogEvent};
use crate::wal::frames::FrameReader;
use crate::wal::{
    encode_frame, numbered_files, read_segment, record_length, segment_paths, sync_dir,
    sync_dir_for, WalError, PARQUET_EXTENSION,
};

impl From<SplitError> for MigrateError {
    fn from(error: SplitError) -> Self {
        match error {
            SplitError::Seal(error) => error.into(),
            SplitError::Open(error) => error.into(),
        }
    }
}

/// The file that names the partition whose plaintext may already be gone.
pub const STATE_FILE: &str = "migration.state";
const TEMP_SUFFIX: &str = ".migrating";
/// Bytes overwritten per write when a plaintext file is zeroed.
const ZERO_CHUNK: usize = 64 * 1024;

#[derive(Debug, thiserror::Error)]
pub enum MigrateError {
    #[error("log io failed: {0}")]
    Io(#[from] io::Error),
    #[error(transparent)]
    Wal(#[from] WalError),
    #[error(transparent)]
    Compact(#[from] CompactError),
    #[error(transparent)]
    Event(#[from] EventError),
    #[error(transparent)]
    Seal(#[from] SealError),
    #[error(transparent)]
    Open(#[from] OpenError),
    #[error(transparent)]
    Archive(#[from] ArchiveError),
    #[error("the sealed copy of partition {sequence} does not match the original: {detail}")]
    Verify { sequence: u64, detail: String },
    #[error(
        "partition {sequence} holds {wal_events} events in its WAL but {parquet_events} in its \
         Parquet file, so nothing of it was replaced; move the damaged WAL file aside and run again"
    )]
    WalShorterThanParquet {
        sequence: u64,
        wal_events: usize,
        parquet_events: usize,
    },
    #[error("partition {sequence} cannot be read from {}: {source}", path.display())]
    ParquetUnreadable {
        sequence: u64,
        path: PathBuf,
        source: CompactError,
    },
    #[error("the migration state file {} does not name a partition", path.display())]
    StateCorrupt { path: PathBuf },
}

/// Where in a partition's rewrite a run can be stopped, to stand in for a crash.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MigrateStep {
    /// The sealed copy is on disk, the plaintext untouched.
    Written,
    /// The sealed copy verified and the state file names the partition.
    Verified,
    /// The plaintext is zeroed, the sealed copy not yet in its place.
    Zeroed,
}

pub trait MigrateFault: Send + Sync {
    fn reached(&self, step: MigrateStep, sequence: u64) -> io::Result<()>;
}

/// Never fails.
pub struct NoFault;

impl MigrateFault for NoFault {
    fn reached(&self, _step: MigrateStep, _sequence: u64) -> io::Result<()> {
        Ok(())
    }
}

/// Supplies the key hints a legacy event needs, which only the caller can read
/// from its own state. It sees every event in log order, sealed or not.
pub trait HintSource {
    fn hints(&mut self, plain: &LogEvent) -> KeyHints;
    fn learn(&mut self, event: &LogEvent);
}

/// Hints from the nodes the migration has met so far, and from the lineage keys
/// the caller read out of the store (`lineage_nodes` maps a lineage key to a
/// node of it).
#[derive(Debug, Default)]
pub struct NodeKeyHints {
    node_keys: HashMap<String, String>,
    lineage_nodes: HashMap<String, String>,
}

impl NodeKeyHints {
    pub fn new(lineage_nodes: HashMap<String, String>) -> Self {
        Self {
            node_keys: HashMap::new(),
            lineage_nodes,
        }
    }
}

impl HintSource for NodeKeyHints {
    fn hints(&mut self, plain: &LogEvent) -> KeyHints {
        let mut hints = KeyHints::default();
        for src in outside_edge_sources(&plain.payload) {
            if let Some(key_id) = self.node_keys.get(&src) {
                hints.edge_sources.insert(src, key_id.clone());
            }
        }
        for lineage in named_lineages(&plain.payload) {
            let key_id = self
                .lineage_nodes
                .get(&lineage)
                .and_then(|node_id| self.node_keys.get(node_id));
            if let Some(key_id) = key_id {
                hints.lineages.insert(lineage, key_id.clone());
            }
        }
        hints
    }

    fn learn(&mut self, event: &LogEvent) {
        for key in row_keys(event) {
            if key.kind == RowKind::Node {
                self.node_keys.insert(key.row_id, key.key_id);
            }
        }
    }
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct MigrateReport {
    pub partitions_rewritten: u64,
    pub events_sealed: u64,
}

/// The files of one partition.
struct Partition {
    sequence: u64,
    wal: Option<PathBuf>,
    parquet: Option<PathBuf>,
}

/// Seals every plaintext event of the log in `dir`. A log that is already
/// sealed is left as it is.
pub fn seal_log(
    dir: &Path,
    sealer: &Sealer,
    registry: &KeyRegistry,
    hints: &mut dyn HintSource,
    fault: &dyn MigrateFault,
) -> Result<MigrateReport, MigrateError> {
    finish_interrupted(dir)?;
    let mut report = MigrateReport::default();
    for partition in partitions(dir)? {
        let plain = read_events(&partition)?;
        let mut sealed = Vec::with_capacity(plain.len());
        for event in &plain {
            if matches!(event.payload, crate::event::LogPayload::Sealed(_)) {
                hints.learn(event);
                sealed.push(event.clone());
                continue;
            }
            let hinted = hints.hints(event);
            let one = sealer.seal(event, &hinted)?;
            hints.learn(&one);
            sealed.push(one);
        }
        if sealed == plain {
            continue;
        }
        rewrite(dir, &partition, &plain, &sealed, registry, fault)?;
        report.partitions_rewritten += 1;
        report.events_sealed += sealed.iter().zip(&plain).filter(|(s, p)| s != p).count() as u64;
    }
    Ok(report)
}

/// Moves the text of each entity page in the log to a key of its own, archived
/// partitions included, for pages sealed under their entity's key by a build
/// that had no page keys. A log with none left is not written to. Returns how
/// many records were sealed again.
pub fn split_page_texts(
    dir: &Path,
    sealer: &Sealer,
    registry: &KeyRegistry,
    archive_zstd_level: i32,
) -> Result<u64, MigrateError> {
    finish_interrupted(dir)?;
    let mut split = 0;
    for partition in partitions(dir)? {
        let events = read_events(&partition)?;
        if let Some((rewritten, count)) = with_split_pages(&events, sealer)? {
            rewrite(dir, &partition, &events, &rewritten, registry, &NoFault)?;
            split += count;
        }
    }
    for archived in read_manifest(dir)? {
        let sequence = archived.sequence;
        // The scan that follows reports an archive that cannot be reached.
        if !archived.path.exists() {
            continue;
        }
        let events = decode_parquet(File::open(&archived.path)?, sequence)?;
        let Some((rewritten, count)) = with_split_pages(&events, sealer)? else {
            continue;
        };
        let staged = temp_of(&archived.path);
        write_synced(
            &staged,
            &archived_parquet_bytes(sequence, &rewritten, archive_zstd_level)?,
        )?;
        let copy = decode_parquet(File::open(&staged)?, sequence)?;
        same_content(sequence, &events, &copy, registry)?;
        fs::rename(&staged, &archived.path)?;
        sync_dir(sync_dir_for(&archived.path))?;
        split += count;
    }
    Ok(split)
}

/// `events` with their page texts split off and how many changed, `None` when
/// none did.
fn with_split_pages(
    events: &[LogEvent],
    sealer: &Sealer,
) -> Result<Option<(Vec<LogEvent>, u64)>, MigrateError> {
    let mut count = 0;
    let mut rewritten = Vec::with_capacity(events.len());
    for event in events {
        match sealer.split_page_text(event)? {
            Some(split) => {
                count += 1;
                rewritten.push(split);
            }
            None => rewritten.push(event.clone()),
        }
    }
    Ok((count > 0).then_some((rewritten, count)))
}

/// Whether any record of the log in `dir` is sealed, archived partitions
/// included. It reads the files as they are, so it needs no key. An archived
/// file that cannot be reached is passed over, since only a reader of the whole
/// log can say what its absence means.
pub fn holds_sealed_records(dir: &Path) -> Result<bool, MigrateError> {
    let is_sealed = |event: &LogEvent| matches!(event.payload, crate::event::LogPayload::Sealed(_));
    for partition in partitions(dir)? {
        if any_event(&partition, is_sealed)? {
            return Ok(true);
        }
    }
    for archived in read_manifest(dir)? {
        if archived.path.exists()
            && decode_parquet(File::open(&archived.path)?, archived.sequence)?
                .iter()
                .any(is_sealed)
        {
            return Ok(true);
        }
    }
    Ok(false)
}

/// Whether any record of the log in `dir` still holds content that sealing
/// would encrypt. It reads the files as they are, so it needs no key.
pub fn holds_unsealed_records(dir: &Path) -> Result<bool, MigrateError> {
    for partition in partitions(dir)? {
        let unsealed = any_event(&partition, |event| needs_sealing(&event.payload))?;
        if unsealed {
            return Ok(true);
        }
    }
    Ok(false)
}

fn partitions(dir: &Path) -> Result<Vec<Partition>, MigrateError> {
    let mut by_sequence = std::collections::BTreeMap::new();
    for (sequence, path) in segment_paths(dir)? {
        by_sequence.insert(
            sequence,
            Partition {
                sequence,
                wal: Some(path),
                parquet: None,
            },
        );
    }
    for (sequence, path) in numbered_files(dir, PARQUET_EXTENSION)? {
        by_sequence
            .entry(sequence)
            .or_insert(Partition {
                sequence,
                wal: None,
                parquet: None,
            })
            .parquet = Some(path);
    }
    Ok(by_sequence.into_values().collect())
}

/// The WAL wins while it exists, as it does for the reader. One that holds
/// fewer events than its Parquet twin is refused, since the rewrite would
/// replace the twin with the shorter copy. A twin that does not decode is
/// ignored when the WAL was read.
fn read_events(partition: &Partition) -> Result<Vec<LogEvent>, MigrateError> {
    let sequence = partition.sequence;
    let wal = match &partition.wal {
        Some(wal) => read_segment(wal, false)?,
        None => None,
    };
    let parquet = match &partition.parquet {
        Some(path) => match decode_twin(path, sequence) {
            Ok(events) => Some(events),
            Err(error @ MigrateError::ParquetUnreadable { .. }) if wal.is_some() => {
                tracing::warn!(%error, "ignoring the Parquet file and reading the WAL");
                None
            }
            Err(error) => return Err(error),
        },
        None => None,
    };
    match (wal, parquet) {
        (Some(wal), Some(parquet)) if wal.len() < parquet.len() => {
            Err(MigrateError::WalShorterThanParquet {
                sequence,
                wal_events: wal.len(),
                parquet_events: parquet.len(),
            })
        }
        (wal, parquet) => Ok(wal.or(parquet).unwrap_or_default()),
    }
}

/// Whether any event of the partition matches. A WAL is read one record at a
/// time and the read stops at the first match, so damage after it goes
/// unreported here.
fn any_event(
    partition: &Partition,
    matches: impl Fn(&LogEvent) -> bool,
) -> Result<bool, MigrateError> {
    if let Some(wal) = &partition.wal {
        if let Some(mut reader) = FrameReader::open(wal)? {
            while let Some((_, event)) = reader.next_event()? {
                if matches(&event) {
                    return Ok(true);
                }
            }
            return Ok(false);
        }
    }
    match &partition.parquet {
        Some(parquet) => Ok(decode_twin(parquet, partition.sequence)?
            .iter()
            .any(matches)),
        None => Ok(false),
    }
}

fn decode_twin(path: &Path, sequence: u64) -> Result<Vec<LogEvent>, MigrateError> {
    decode_parquet(File::open(path)?, sequence).map_err(|source| MigrateError::ParquetUnreadable {
        sequence,
        path: path.to_path_buf(),
        source,
    })
}

fn temp_of(path: &Path) -> PathBuf {
    let mut name = path.as_os_str().to_owned();
    name.push(TEMP_SUFFIX);
    PathBuf::from(name)
}

fn rewrite(
    dir: &Path,
    partition: &Partition,
    plain: &[LogEvent],
    sealed: &[LogEvent],
    registry: &KeyRegistry,
    fault: &dyn MigrateFault,
) -> Result<(), MigrateError> {
    let sequence = partition.sequence;
    if let Some(wal) = &partition.wal {
        let mut bytes = Vec::new();
        for event in sealed {
            let payload = event.encode()?;
            bytes.extend(encode_frame(record_length(payload.len())?, &payload));
        }
        write_synced(&temp_of(wal), &bytes)?;
    }
    if let Some(parquet) = &partition.parquet {
        write_synced(&temp_of(parquet), &segment_parquet_bytes(sequence, sealed)?)?;
    }
    sync_dir(dir)?;
    fault.reached(MigrateStep::Written, sequence)?;
    verify(partition, plain, registry)?;
    write_marker(dir, sequence)?;
    fault.reached(MigrateStep::Verified, sequence)?;
    install(dir, partition, Some(fault))
}

/// Checks the sealed copy on disk against the plaintext it replaces.
fn verify(
    partition: &Partition,
    plain: &[LogEvent],
    registry: &KeyRegistry,
) -> Result<(), MigrateError> {
    let sequence = partition.sequence;
    let mismatch = |detail: String| MigrateError::Verify { sequence, detail };
    let mut copies = Vec::new();
    if let Some(wal) = &partition.wal {
        let events = read_segment(&temp_of(wal), true)?;
        copies.push(events.ok_or_else(|| mismatch("the sealed WAL copy is missing".into()))?);
    }
    if let Some(parquet) = &partition.parquet {
        copies.push(decode_parquet(File::open(temp_of(parquet))?, sequence)?);
    }
    for copy in copies {
        same_content(sequence, plain, &copy, registry)?;
    }
    Ok(())
}

/// Checks that `copy` opens to what `original` opens to, event by event.
fn same_content(
    sequence: u64,
    original: &[LogEvent],
    copy: &[LogEvent],
    registry: &KeyRegistry,
) -> Result<(), MigrateError> {
    let mismatch = |detail: String| MigrateError::Verify { sequence, detail };
    if copy.len() != original.len() {
        return Err(mismatch(format!(
            "{} events, expected {}",
            copy.len(),
            original.len()
        )));
    }
    for (before, stored) in original.iter().zip(copy) {
        let before = open_record(registry, before)?;
        let after = open_record(registry, stored)?;
        let same = after.shredded == before.shredded
            && after.event.event_id == before.event.event_id
            && after.event.payload == before.event.payload;
        if !same {
            return Err(mismatch(format!(
                "event {} reads back differently",
                before.event.event_id
            )));
        }
    }
    Ok(())
}

/// Zeroes each plaintext file and puts its sealed copy in its place.
fn install(
    dir: &Path,
    partition: &Partition,
    fault: Option<&dyn MigrateFault>,
) -> Result<(), MigrateError> {
    let files: Vec<&PathBuf> = [&partition.wal, &partition.parquet]
        .into_iter()
        .flatten()
        .collect();
    for path in &files {
        if temp_of(path).exists() && path.exists() {
            zero_file(path)?;
        }
    }
    if let Some(fault) = fault {
        fault.reached(MigrateStep::Zeroed, partition.sequence)?;
    }
    for path in files {
        let temp = temp_of(path);
        if temp.exists() {
            fs::rename(&temp, path)?;
        }
    }
    sync_dir(dir)?;
    fs::remove_file(dir.join(STATE_FILE))?;
    sync_dir(dir)?;
    Ok(())
}

/// Finishes a rewrite a crash cut short. Sealed copies that never verified are
/// discarded, since their plaintext is still whole. A caller that reads the log
/// before it rewrites it runs this first: until then a file can be all zeros.
pub fn finish_interrupted(dir: &Path) -> Result<(), MigrateError> {
    let state = dir.join(STATE_FILE);
    remove_if_present(&temp_of(&state))?;
    let verified = match fs::read_to_string(&state) {
        // No plaintext is zeroed before the marker is whole and synced, so an
        // empty one, left by a build that wrote it in place, verified nothing.
        Ok(text) if text.is_empty() => {
            fs::remove_file(&state)?;
            sync_dir(dir)?;
            None
        }
        Ok(text) => Some(
            text.trim()
                .parse::<u64>()
                .map_err(|_| MigrateError::StateCorrupt {
                    path: state.clone(),
                })?,
        ),
        Err(error) if error.kind() == io::ErrorKind::NotFound => None,
        Err(error) => return Err(error.into()),
    };
    for partition in partitions(dir)? {
        if verified == Some(partition.sequence) {
            install(dir, &partition, None)?;
            continue;
        }
        for path in [&partition.wal, &partition.parquet].into_iter().flatten() {
            remove_if_present(&temp_of(path))?;
        }
    }
    Ok(())
}

fn remove_if_present(path: &Path) -> io::Result<()> {
    match fs::remove_file(path) {
        Err(error) if error.kind() != io::ErrorKind::NotFound => Err(error),
        _ => Ok(()),
    }
}

/// Names partition `sequence` as verified. The marker appears whole or not at
/// all, since a partial one would stop every later run.
fn write_marker(dir: &Path, sequence: u64) -> io::Result<()> {
    let state = dir.join(STATE_FILE);
    let staged = temp_of(&state);
    write_synced(&staged, sequence.to_string().as_bytes())?;
    fs::rename(&staged, &state)?;
    sync_dir(dir)
}

fn write_synced(path: &Path, bytes: &[u8]) -> io::Result<()> {
    let mut file = OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(true)
        .open(path)?;
    file.write_all(bytes)?;
    file.sync_all()
}

/// Overwrites a file with zeros and syncs it, so its old contents are not left
/// in the blocks it held. Copy-on-write filesystems and SSDs may keep earlier
/// blocks regardless.
fn zero_file(path: &Path) -> io::Result<()> {
    let len = fs::metadata(path)?.len();
    let mut file = OpenOptions::new().write(true).open(path)?;
    let zeros = vec![0u8; ZERO_CHUNK];
    let mut left = len;
    while left > 0 {
        let chunk = left.min(ZERO_CHUNK as u64) as usize;
        file.write_all(&zeros[..chunk])?;
        left -= chunk as u64;
    }
    file.sync_all()
}

#[cfg(test)]
mod tests;
