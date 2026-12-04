// SPDX-License-Identifier: Apache-2.0
//! Builds the extraction part the daemon runs, from its configuration and the
//! files beside the database.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::Context;
use liam_daemon::event_log;
use liam_log::crypto::KeyRegistry;
use tracing::warn;

use super::hooks::ExtractionHooks;
use crate::config::ExtractionConfig;

/// Appended to the database path to name the pidfile an older daemon wrote for
/// its model server.
const LEFTOVER_PIDFILE_SUFFIX: &str = ".sidecar.pid";

/// What the daemon knows that the configuration does not say.
pub struct DaemonFiles<'a> {
    pub log_dir: &'a Path,
    /// The key registry of a sealed log.
    pub keys: Option<Arc<KeyRegistry>>,
}

fn leftover_pidfile(database_path: &Path) -> PathBuf {
    let mut name = database_path.as_os_str().to_owned();
    name.push(LEFTOVER_PIDFILE_SUFFIX);
    PathBuf::from(name)
}

/// The warning for a pidfile an older daemon left behind, or `None` when there
/// is none. The recorded process is never signalled: its pid may have been
/// reused by another program.
fn leftover_pidfile_warning(database_path: &Path) -> Option<String> {
    let pidfile = leftover_pidfile(database_path);
    pidfile.exists().then(|| {
        format!(
            "extraction: the pidfile {} was left by an older version that ran a model server. \
             Stop any leftover `llama-server` process by hand, then delete the pidfile",
            pidfile.display()
        )
    })
}

/// Warns once at startup about a pidfile an older daemon left behind, whether
/// or not extraction is on.
pub fn warn_leftover_pidfile(database_path: &Path) {
    if let Some(warning) = leftover_pidfile_warning(database_path) {
        warn!("{warning}");
    }
}

/// The extraction part for `config`.
///
/// # Errors
///
/// Fails when the event log cannot be opened.
pub fn build(config: &ExtractionConfig, files: DaemonFiles<'_>) -> anyhow::Result<ExtractionHooks> {
    let reader = event_log::log_reader(files.log_dir, files.keys.as_ref())
        .context("could not open the event log for extraction")?;
    Ok(ExtractionHooks {
        config: config.clone(),
        reader,
    })
}

#[cfg(test)]
mod tests {
    use tempfile::TempDir;

    use super::*;

    #[test]
    fn a_leftover_pidfile_warning_names_the_pidfile_and_says_to_stop_the_server_by_hand() {
        // Arrange
        let dir = TempDir::new().unwrap();
        let database = dir.path().join("liam.db");
        let pidfile = leftover_pidfile(&database);
        std::fs::write(&pidfile, "4242 100 8080\n").unwrap();

        // Act
        let warning = leftover_pidfile_warning(&database).unwrap();

        // Assert
        assert!(
            warning.contains(&pidfile.display().to_string()),
            "{warning}"
        );
        assert!(warning.contains("by hand"), "{warning}");
        assert!(pidfile.exists(), "the warning must not delete the pidfile");
    }

    #[test]
    fn no_pidfile_gives_no_leftover_warning() {
        // Arrange
        let dir = TempDir::new().unwrap();

        // Act
        let warning = leftover_pidfile_warning(&dir.path().join("liam.db"));

        // Assert
        assert_eq!(warning, None);
    }

    /// Writes the two sealed events and hands back the still-open writer, so a
    /// test that needs more appends never reopens the log. Reopening races any
    /// concurrently spawned child process: until it execs, the child holds a
    /// copy of the released lock descriptor, so the lock reads as held.
    fn sealed_log(
        dir: &TempDir,
        shred_second: bool,
        wal: liam_log::wal::WalConfig,
    ) -> (
        Arc<KeyRegistry>,
        Vec<liam_log::event::LogEvent>,
        liam_log::wal::WalWriter<liam_log::wal::SystemClock>,
    ) {
        use liam_log::envelope::{KeyHints, Sealer};
        use liam_log::event::{LogEvent, LogPayload, NodeRow, CURRENT_SCHEMA_VERSION};
        use liam_log::wal::WalWriter;
        use liam_log::LogWriter;

        let encryption = crate::config::EncryptionConfig {
            master_key: Some(crate::config::MasterKeySource::File),
            key_file: Some(dir.path().join("master.key").to_str().unwrap().to_owned()),
        };
        let registry = event_log::open_key_registry(dir.path(), &encryption)
            .unwrap()
            .unwrap();
        let sealer = Sealer::new(Arc::clone(&registry));
        let write = |id: &str, subject: &str| LogEvent {
            event_id: format!("event-{id}"),
            content_hash: [1; 32],
            source: "client".into(),
            trust_score: 1.0,
            observed_at: 1,
            ingested_at: 1,
            encryption_key_id: None,
            schema_version: CURRENT_SCHEMA_VERSION,
            payload: LogPayload::NodeWrite(NodeRow {
                id: id.into(),
                kind: "fact".into(),
                label: format!("label {id}"),
                content: format!("content {id}"),
                producer: "p".into(),
                attributes: "{}".into(),
                scope: None,
                subject: Some(subject.into()),
                confidence: 1.0,
                valid_from: 1,
                valid_from_supplied: true,
                valid_until: 2,
                tx_from: 1,
                tx_to: 2,
                derivation: None,
                basis: Vec::new(),
            }),
        };
        let events: Vec<_> = [write("a", "alice"), write("b", "bob")]
            .iter()
            .map(|event| sealer.seal(event, &KeyHints::default()).unwrap())
            .collect();
        let mut writer = WalWriter::open_with_system_clock(dir.path(), wal).unwrap();
        for event in &events {
            writer.append(event).unwrap();
        }
        if shred_second {
            let LogPayload::Sealed(record) = &events[1].payload else {
                unreachable!()
            };
            registry.destroy(&record.rows[0].key_id).unwrap();
        }
        (registry, events, writer)
    }

    #[tokio::test]
    async fn the_extraction_reader_opens_sealed_records_and_passes_a_shredded_one() {
        use futures_util::StreamExt;
        use liam_log::event::LogPayload;

        // Arrange
        let dir = tempfile::tempdir().unwrap();
        let (registry, _events, _writer) =
            sealed_log(&dir, true, crate::config::LogConfig::default().wal());
        let files = DaemonFiles {
            log_dir: dir.path(),
            keys: Some(registry),
        };
        let hooks = build(&ExtractionConfig::default(), files).unwrap();

        // Act
        let records: Vec<_> = hooks.reader.scan(None).collect().await;

        // Assert
        let first = records[0].as_ref().unwrap();
        assert!(matches!(first.event.payload, LogPayload::NodeWrite(_)));
        let second = records[1].as_ref().unwrap();
        assert_eq!(second.event.payload, LogPayload::EpisodeBatch(Vec::new()));
        assert_eq!(second.shredded.len(), 1);
    }

    #[tokio::test]
    async fn the_extraction_reader_stops_at_a_key_the_registry_lost() {
        use futures_util::StreamExt;
        use liam_log::reader::ReaderError;

        // Arrange
        let dir = tempfile::tempdir().unwrap();
        let _log = sealed_log(&dir, false, crate::config::LogConfig::default().wal());
        let elsewhere = tempfile::tempdir().unwrap();
        let lost = event_log::open_key_registry(
            elsewhere.path(),
            &crate::config::EncryptionConfig {
                master_key: Some(crate::config::MasterKeySource::File),
                key_file: Some(
                    elsewhere
                        .path()
                        .join("other.key")
                        .to_str()
                        .unwrap()
                        .to_owned(),
                ),
            },
        )
        .unwrap()
        .unwrap();
        let files = DaemonFiles {
            log_dir: dir.path(),
            keys: Some(lost),
        };
        let hooks = build(&ExtractionConfig::default(), files).unwrap();

        // Act
        let records: Vec<_> = hooks.reader.scan(None).collect().await;

        // Assert
        assert_eq!(records.len(), 1);
        assert!(matches!(records[0], Err(ReaderError::KeyMissing { .. })));
    }

    #[tokio::test]
    async fn the_extraction_reader_stops_at_an_archived_partition_that_went_missing() {
        use futures_util::StreamExt;
        use liam_log::archive::{archive_partitions, ArchivePolicy, NoFault};
        use liam_log::compactor::Compactor;
        use liam_log::reader::ReaderError;
        use liam_log::wal::WalConfig;
        use liam_log::LogWriter;

        // Arrange: segment 0 is compacted, archived, and then lost
        let dir = tempfile::tempdir().unwrap();
        let (registry, events, mut writer) = sealed_log(
            &dir,
            false,
            WalConfig {
                segment_max_bytes: 1,
                rotate_interval_secs: u64::MAX,
            },
        );
        let filler = liam_log::event::LogEvent {
            event_id: "filler".into(),
            encryption_key_id: None,
            payload: liam_log::event::LogPayload::Tombstone(Vec::new()),
            ..events[0].clone()
        };
        writer.append(&filler).unwrap();
        drop(writer);
        let first_wal = dir.path().join(format!("{:020}.wal", 0));
        Compactor::local(dir.path())
            .unwrap()
            .compact_segment(&first_wal)
            .await
            .unwrap();
        let archive = tempfile::tempdir().unwrap();
        let policy = ArchivePolicy {
            after_days: 0,
            zstd_level: 3,
        };
        archive_partitions(dir.path(), archive.path(), policy, i64::MAX, &NoFault).unwrap();
        for entry in std::fs::read_dir(archive.path()).unwrap() {
            std::fs::remove_file(entry.unwrap().path()).unwrap();
        }
        let files = DaemonFiles {
            log_dir: dir.path(),
            keys: Some(registry),
        };
        let hooks = build(&ExtractionConfig::default(), files).unwrap();

        // Act
        let records: Vec<_> = hooks.reader.scan(None).collect().await;

        // Assert
        assert_eq!(records.len(), 1);
        assert!(matches!(
            records[0],
            Err(ReaderError::PartitionUnreachable { .. })
        ));
    }
}
