// SPDX-License-Identifier: Apache-2.0
//! Assembling the event log over a directory, shared by `liamd` and `liam
//! rebuild` so both open a log the same way.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::Context;
use liam_log::crypto::{
    write_recovery_file, CryptoError, FileMaster, KeyRegistry, KeychainItems, KeychainMaster,
    MasterKeyProvider, REGISTRY_FILE,
};
use liam_log::dedup::{BloomConfig, HashBloom};
use liam_log::envelope::{OpeningReader, Sealer};
use liam_log::reader::{LogReader, SequentialScanReader};
use liam_log::wal::{
    SystemClock, WalConfig, WalWriter, LOCK_NAME, MANIFEST_NAME, PARQUET_EXTENSION,
    SEGMENT_EXTENSION,
};
use liam_log::LogWriter;
use liam_store::{EventLog, PoisonHook, SharedLog};

use crate::config::{EncryptionConfig, MasterKeySource};

/// Where the keychain keeps the master key.
const KEYCHAIN_SERVICE: &str = "liam";
const KEYCHAIN_ACCOUNT: &str = "log-master-key";
/// The key file used when the platform default is a file and none is named.
const DEFAULT_KEY_FILE: &str = "~/.liam/liam.key";

/// Opens the log directory for writing, creating it on first use. The writer
/// keeps the directory locked until it is dropped.
pub fn open_writer(log_dir: &Path, wal: WalConfig) -> anyhow::Result<WalWriter<SystemClock>> {
    WalWriter::open_with_system_clock(log_dir, wal)
        .with_context(|| format!("could not open the log in {}", log_dir.display()))
}

/// The login keychain, where there is one.
pub fn system_keychain() -> Arc<dyn KeychainItems> {
    #[cfg(target_os = "macos")]
    {
        Arc::new(liam_log::crypto::SecurityToolKeychain::new(
            liam_log::crypto::SECURITY_TOOL.into(),
            liam_log::crypto::DEFAULT_TIMEOUT,
        ))
    }
    #[cfg(not(target_os = "macos"))]
    {
        Arc::new(liam_log::crypto::NoKeychain)
    }
}

/// Names a log known to hold no unsealed record, so the next start skips the scan.
pub const SEALED_STAMP_FILE: &str = "sealed.stamp";

/// The key registry of the log in `log_dir`. Every log is sealed. A log that
/// holds plaintext records from v0.1 is refused, whatever the key source, because
/// `liam upgrade` is what encrypts it safely. The first start with no key makes
/// one, and no later start replaces it.
pub fn open_key_registry(
    log_dir: &Path,
    encryption: &EncryptionConfig,
) -> anyhow::Result<Option<Arc<KeyRegistry>>> {
    open_key_registry_with(log_dir, encryption, &system_keychain())
}

/// `open_key_registry` over a given keychain.
pub fn open_key_registry_with(
    log_dir: &Path,
    encryption: &EncryptionConfig,
    keychain: &Arc<dyn KeychainItems>,
) -> anyhow::Result<Option<Arc<KeyRegistry>>> {
    open_checked(log_dir, encryption, keychain, Stamp::Write)
}

/// `open_key_registry_with` for a caller that must write nothing to the log
/// directory: a passing check does not leave the sealed stamp.
pub fn open_key_registry_read_only(
    log_dir: &Path,
    encryption: &EncryptionConfig,
    keychain: &Arc<dyn KeychainItems>,
) -> anyhow::Result<Option<Arc<KeyRegistry>>> {
    open_checked(log_dir, encryption, keychain, Stamp::Skip)
}

fn open_checked(
    log_dir: &Path,
    encryption: &EncryptionConfig,
    keychain: &Arc<dyn KeychainItems>,
    stamp: Stamp,
) -> anyhow::Result<Option<Arc<KeyRegistry>>> {
    let has_registry = log_dir.join(REGISTRY_FILE).is_file();
    ensure_log_openable(
        log_dir,
        !has_registry && encryption.master_key.is_none(),
        stamp,
    )?;
    open_registry(log_dir, encryption, keychain, has_registry).map(Some)
}

/// Whether a passing check leaves the sealed stamp.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Stamp {
    Write,
    Skip,
}

/// Refuses a log that must not be opened as it is: one that holds records still
/// in plaintext, whatever the key source, and, when `registry_missing`, one that
/// holds sealed records but has lost its key registry. A log the stamp names as
/// sealed is not scanned for plaintext, which keeps a start cheap on a big log:
/// every append is sealed once the registry exists, so the stamp stays true.
/// A passing scan leaves the stamp when `stamp` says so.
pub fn ensure_log_openable(
    log_dir: &Path,
    registry_missing: bool,
    stamp: Stamp,
) -> anyhow::Result<()> {
    if !log_has_records(log_dir)? {
        return Ok(());
    }
    if registry_missing {
        anyhow::ensure!(
            !liam_log::migrate::holds_sealed_records(log_dir).with_context(|| format!(
                "could not read the log in {} to check whether it is sealed",
                log_dir.display()
            ))?,
            "the log in {} holds sealed records but its key registry {REGISTRY_FILE} is missing, \
             so it is not treated as plaintext and nothing is appended; restore {REGISTRY_FILE} \
             and the master key from your `liam key export` copy (see docs/operations/backup.md)",
            log_dir.display()
        );
    }
    if log_dir.join(SEALED_STAMP_FILE).is_file() {
        return Ok(());
    }
    anyhow::ensure!(
        !holds_unsealed_records(log_dir)?,
        "the log in {} holds plaintext records from liam v0.1 and is not encrypted, so it \
         is not opened; run `liam upgrade` to back it up, encrypt it and rebuild the \
         database, then start liamd again",
        log_dir.display()
    );
    if stamp == Stamp::Write {
        write_sealed_stamp(log_dir)?;
    }
    Ok(())
}

/// Records that the log in `log_dir` holds no unsealed record, through a
/// temporary file so a crash never leaves a half-written stamp.
pub fn write_sealed_stamp(log_dir: &Path) -> anyhow::Result<()> {
    let stamp = log_dir.join(SEALED_STAMP_FILE);
    let temp = log_dir.join(format!("{SEALED_STAMP_FILE}.tmp"));
    std::fs::File::create(&temp)
        .and_then(|file| file.sync_all())
        .and_then(|()| std::fs::rename(&temp, &stamp))
        .with_context(|| format!("could not write {}", stamp.display()))
}

/// Whether the log holds a record that is not sealed yet.
pub fn holds_unsealed_records(log_dir: &Path) -> anyhow::Result<bool> {
    if !log_has_records(log_dir)? {
        return Ok(false);
    }
    liam_log::migrate::holds_unsealed_records(log_dir).with_context(|| {
        format!(
            "could not read the log in {} to check whether it is sealed",
            log_dir.display()
        )
    })
}

/// The registry of a log that is about to be sealed, making the key when the
/// log has none. The caller has chosen to seal, so a plaintext log is not kept.
pub fn open_key_registry_for_sealing(
    log_dir: &Path,
    encryption: &EncryptionConfig,
    keychain: &Arc<dyn KeychainItems>,
) -> anyhow::Result<Arc<KeyRegistry>> {
    let has_registry = log_dir.join(REGISTRY_FILE).is_file();
    open_registry(log_dir, encryption, keychain, has_registry)
}

/// Reads the master key of the log in `log_dir`, making it when the log has no
/// registry yet. It writes nothing to the log, so a locked keychain stops a
/// caller here before it changes any file of the store.
pub fn ensure_master_key(
    log_dir: &Path,
    encryption: &EncryptionConfig,
    keychain: &Arc<dyn KeychainItems>,
) -> anyhow::Result<()> {
    let has_registry = log_dir.join(REGISTRY_FILE).is_file();
    master_key(encryption, keychain, has_registry).map(drop)
}

fn open_registry(
    log_dir: &Path,
    encryption: &EncryptionConfig,
    keychain: &Arc<dyn KeychainItems>,
    has_registry: bool,
) -> anyhow::Result<Arc<KeyRegistry>> {
    tracing::debug!(log_dir = %log_dir.display(), has_registry, "opening the key registry");
    let master = master_key(encryption, keychain, has_registry)?;
    let registry = KeyRegistry::open(log_dir, master)
        .with_context(|| format!("could not open the key registry in {}", log_dir.display()))?;
    Ok(Arc::new(registry))
}

/// Whether the log holds any record, in a closed segment or an open one.
/// A log a writer just made holds none.
pub fn log_has_records(log_dir: &Path) -> anyhow::Result<bool> {
    let entries = match std::fs::read_dir(log_dir) {
        Ok(entries) => entries,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(false),
        Err(error) => {
            return Err(error)
                .with_context(|| format!("could not read the log directory {}", log_dir.display()))
        }
    };
    for entry in entries {
        let path = entry
            .with_context(|| format!("could not read the log directory {}", log_dir.display()))?
            .path();
        let extension = path.extension();
        if extension == Some(std::ffi::OsStr::new(PARQUET_EXTENSION)) {
            return Ok(true);
        }
        if extension == Some(std::ffi::OsStr::new(SEGMENT_EXTENSION))
            && std::fs::metadata(&path)?.len() > 0
        {
            return Ok(true);
        }
    }
    Ok(false)
}

/// The key file of a file source: the configured one, else the default when
/// the platform default is a file.
fn key_file_path(encryption: &EncryptionConfig) -> anyhow::Result<PathBuf> {
    if let Some(configured) = encryption.key_file.as_deref() {
        return Ok(PathBuf::from(configured));
    }
    anyhow::ensure!(
        encryption.master_key.is_none(),
        "encryption.key_file is required when master_key = \"file\""
    );
    let home = std::env::var("HOME").unwrap_or_default();
    Ok(PathBuf::from(crate::models::resolve_path_with_home(
        "encryption.key_file",
        DEFAULT_KEY_FILE,
        &home,
    )?))
}

fn master_key(
    encryption: &EncryptionConfig,
    keychain: &Arc<dyn KeychainItems>,
    has_registry: bool,
) -> anyhow::Result<Arc<dyn MasterKeyProvider>> {
    match encryption.source() {
        MasterKeySource::File => {
            let path = key_file_path(encryption)?;
            if !has_registry && !path.exists() {
                tracing::info!(path = %path.display(), "making the master key file for a new key registry");
                if let Some(parent) = path.parent() {
                    std::fs::create_dir_all(parent).with_context(|| {
                        format!("could not make the key directory {}", parent.display())
                    })?;
                }
                FileMaster::generate(&path)
                    .with_context(|| format!("could not make the key file {}", path.display()))?;
            }
            let master = FileMaster::open(&path)
                .with_context(|| format!("could not read the key file {}", path.display()))?;
            Ok(Arc::new(master))
        }
        MasterKeySource::Keychain if has_registry => {
            let master =
                KeychainMaster::open_existing(keychain, KEYCHAIN_SERVICE, KEYCHAIN_ACCOUNT)
                    .map_err(|error| {
                        let missing = matches!(error, CryptoError::KeychainItemMissing);
                        let error = anyhow::Error::new(error).context(KEYCHAIN_READ_FAILED);
                        if missing {
                            error.context(EXISTING_STORE_NEEDS_ITS_KEY)
                        } else {
                            error
                        }
                    })?;
            Ok(Arc::new(master))
        }
        MasterKeySource::Keychain => {
            let master =
                KeychainMaster::open_or_create(keychain, KEYCHAIN_SERVICE, KEYCHAIN_ACCOUNT)
                    .context(KEYCHAIN_READ_FAILED)?;
            Ok(Arc::new(master))
        }
    }
}

const KEYCHAIN_READ_FAILED: &str = "could not read the master key from the keychain";
const EXISTING_STORE_NEEDS_ITS_KEY: &str =
    "this log already has a key registry, so no new master key is made for it; restore the key \
     from your `liam key export` copy (see docs/operations/backup.md)";

/// Writes a recovery copy of the master key to `dest`, which must not exist.
/// It only reads the key: a missing key is an error, never a reason to make one.
pub fn export_master_key(
    encryption: &EncryptionConfig,
    keychain: &Arc<dyn KeychainItems>,
    dest: &Path,
) -> anyhow::Result<()> {
    let master: Box<dyn MasterKeyProvider> = match encryption.source() {
        MasterKeySource::File => {
            let path = key_file_path(encryption)?;
            Box::new(
                FileMaster::open(&path)
                    .with_context(|| format!("could not read the key file {}", path.display()))?,
            )
        }
        MasterKeySource::Keychain => Box::new(
            KeychainMaster::open_existing(keychain, KEYCHAIN_SERVICE, KEYCHAIN_ACCOUNT)
                .context(KEYCHAIN_READ_FAILED)?,
        ),
    };
    write_recovery_file(master.as_ref(), dest)
        .with_context(|| format!("could not write the recovery copy {}", dest.display()))
}

/// A reader of the log in `log_dir` that opens sealed records when it has
/// `keys`. Every consumer of the log reads through it, so none sees a sealed
/// payload.
pub fn log_reader(
    log_dir: &Path,
    keys: Option<&Arc<KeyRegistry>>,
) -> anyhow::Result<Arc<dyn LogReader>> {
    let reader = SequentialScanReader::local(log_dir)
        .with_context(|| format!("could not read the log in {}", log_dir.display()))?;
    Ok(match keys {
        Some(registry) => Arc::new(OpeningReader::new(reader, Arc::clone(registry))),
        None => Arc::new(reader),
    })
}

/// The log over `writer` and a reader of the same directory. `on_poisoned` is
/// called whenever a write meets a poisoned log. With a key registry the log
/// seals what it appends and its reader opens sealed records.
pub fn shared_log(
    writer: impl LogWriter + 'static,
    log_dir: &Path,
    bloom: BloomConfig,
    on_poisoned: Option<PoisonHook>,
    keys: Option<Arc<KeyRegistry>>,
) -> anyhow::Result<SharedLog> {
    let reader = log_reader(log_dir, keys.as_ref())?;
    let mut log = EventLog::new(Box::new(writer), reader, HashBloom::new(bloom));
    if let Some(registry) = keys {
        log = log.with_sealer(Sealer::new(registry));
    }
    if let Some(hook) = on_poisoned {
        log = log.with_poison_hook(hook);
    }
    Ok(Arc::new(tokio::sync::Mutex::new(log)))
}

/// Whether `dir` already is a log, which its manifest says.
pub fn holds_log(dir: &Path) -> bool {
    dir.join(MANIFEST_NAME).is_file()
}

/// Refuses a directory that holds something other than a log, before a writer
/// puts any file there. Only a missing or empty directory may become a new log;
/// the lock file a crashed first start left behind does not count as content.
pub fn ensure_usable_as_log(dir: &Path) -> anyhow::Result<()> {
    if holds_log(dir) {
        return Ok(());
    }
    let entries = match std::fs::read_dir(dir) {
        Ok(entries) => entries,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(()),
        Err(error) => {
            return Err(error)
                .with_context(|| format!("could not read the log directory {}", dir.display()))
        }
    };
    for entry in entries {
        let entry =
            entry.with_context(|| format!("could not read the log directory {}", dir.display()))?;
        anyhow::ensure!(
            entry.file_name() == LOCK_NAME,
            "{} holds files but is not an event log, it has no {MANIFEST_NAME} file; point \
             [log] dir at an empty or new directory, or at the existing log",
            dir.display()
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::os::unix::fs::PermissionsExt;

    use liam_log::crypto::{KeyLookup, LockedKeychain, MemoryKeychain};
    use liam_log::wal::WalConfig;

    use super::*;

    fn file_config(key_file: &Path) -> EncryptionConfig {
        EncryptionConfig {
            master_key: Some(MasterKeySource::File),
            key_file: Some(key_file.to_str().expect("utf8 path").to_owned()),
        }
    }

    fn keychain_config() -> EncryptionConfig {
        EncryptionConfig {
            master_key: Some(MasterKeySource::Keychain),
            key_file: None,
        }
    }

    fn memory_keychain() -> (Arc<MemoryKeychain>, Arc<dyn KeychainItems>) {
        let memory = Arc::new(MemoryKeychain::default());
        let items: Arc<dyn KeychainItems> = memory.clone();
        (memory, items)
    }

    fn stored_key(memory: &MemoryKeychain) -> Option<Vec<u8>> {
        memory
            .read(KEYCHAIN_SERVICE, KEYCHAIN_ACCOUNT)
            .expect("read")
            .map(|key| key.to_vec())
    }

    /// A log directory a writer has made, with a record in its open segment.
    fn plaintext_log(dir: &Path) {
        append_event(dir, &node_event("old", "plaintext-old-record"), None);
    }

    const ROOMY_WAL: WalConfig = WalConfig {
        segment_max_bytes: u64::MAX,
        rotate_interval_secs: u64::MAX,
    };

    fn node_event(id: &str, content: &str) -> liam_log::event::LogEvent {
        use liam_log::event::{LogEvent, LogPayload, NodeRow, CURRENT_SCHEMA_VERSION};

        LogEvent {
            event_id: format!("event-{id}"),
            content_hash: [1; 32],
            source: "client".into(),
            trust_score: 0.9,
            observed_at: 1,
            ingested_at: 2,
            encryption_key_id: None,
            schema_version: CURRENT_SCHEMA_VERSION,
            payload: LogPayload::NodeWrite(NodeRow {
                id: format!("node-{id}"),
                kind: "fact".into(),
                label: "label".into(),
                content: content.into(),
                producer: "agent".into(),
                attributes: "{}".into(),
                scope: None,
                subject: Some("subject".into()),
                confidence: 0.5,
                valid_from: 1,
                valid_from_supplied: true,
                valid_until: 9,
                tx_from: 2,
                tx_to: 9,
                derivation: None,
                basis: Vec::new(),
            }),
        }
    }

    /// Appends `event` to the log in `dir`, sealed when `keys` is given.
    fn append_event(
        dir: &Path,
        event: &liam_log::event::LogEvent,
        keys: Option<&Arc<KeyRegistry>>,
    ) {
        use liam_log::envelope::KeyHints;

        let event = match keys {
            Some(keys) => Sealer::new(Arc::clone(keys))
                .seal(event, &KeyHints::default())
                .unwrap(),
            None => event.clone(),
        };
        let mut writer = open_writer(dir, ROOMY_WAL).unwrap();
        writer.append(&event).unwrap();
    }

    /// A sealed log with a registry, as a daemon leaves it, but never opened
    /// through the checked path, so it has no stamp.
    fn sealed_log(dir: &Path, items: &Arc<dyn KeychainItems>) -> Arc<KeyRegistry> {
        std::fs::create_dir_all(dir).unwrap();
        let keys = open_key_registry_for_sealing(dir, &keychain_config(), items).unwrap();
        append_event(dir, &node_event("a", "sealed-record"), Some(&keys));
        keys
    }

    const UNPARSABLE_PARTITION: &str = "00000000000000000099.parquet";

    #[test]
    fn a_passing_check_stamps_the_log_as_sealed() {
        // Arrange
        let dir = tempfile::tempdir().unwrap();
        let (_, items) = memory_keychain();
        sealed_log(dir.path(), &items);

        // Act
        open_key_registry_with(dir.path(), &keychain_config(), &items).unwrap();

        // Assert
        assert!(dir.path().join(SEALED_STAMP_FILE).is_file());
    }

    #[test]
    fn a_stamped_log_is_not_scanned_again() {
        // Arrange
        let dir = tempfile::tempdir().unwrap();
        let (_, items) = memory_keychain();
        sealed_log(dir.path(), &items);
        open_key_registry_with(dir.path(), &keychain_config(), &items).unwrap();
        std::fs::write(dir.path().join(UNPARSABLE_PARTITION), b"not parquet").unwrap();

        // Act
        let result = open_key_registry_with(dir.path(), &keychain_config(), &items);

        // Assert
        assert!(result.is_ok());
    }

    #[test]
    fn an_unstamped_log_is_scanned() {
        // Arrange
        let dir = tempfile::tempdir().unwrap();
        let (_, items) = memory_keychain();
        sealed_log(dir.path(), &items);
        std::fs::write(dir.path().join(UNPARSABLE_PARTITION), b"not parquet").unwrap();

        // Act
        let result = open_key_registry_with(dir.path(), &keychain_config(), &items);

        // Assert
        assert!(result.is_err());
    }

    #[test]
    fn a_plaintext_log_gets_no_stamp() {
        // Arrange
        let dir = tempfile::tempdir().unwrap();
        plaintext_log(dir.path());
        let (_, items) = memory_keychain();

        // Act
        assert!(open_key_registry_with(dir.path(), &keychain_config(), &items).is_err());

        // Assert
        assert!(!dir.path().join(SEALED_STAMP_FILE).exists());
    }

    #[test]
    fn a_plaintext_log_is_refused_naming_the_upgrade_command_and_makes_no_key() {
        // Arrange
        let dir = tempfile::tempdir().unwrap();
        plaintext_log(dir.path());
        let (memory, items) = memory_keychain();
        let config = EncryptionConfig::default();

        // Act
        let result = open_key_registry_with(dir.path(), &config, &items);

        // Assert
        let message = format!("{:#}", result.err().expect("must refuse"));
        assert!(message.contains("liam upgrade"), "{message}");
        assert!(
            message.contains(&dir.path().display().to_string()),
            "{message}"
        );
        assert!(!dir.path().join(REGISTRY_FILE).exists());
        assert!(stored_key(&memory).is_none(), "no key for a refused log");
    }

    #[test]
    fn a_new_log_is_sealed_and_the_first_start_makes_the_keychain_key() {
        // Arrange
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("00000000000000000000.wal"), b"").unwrap();
        let (memory, items) = memory_keychain();

        // Act
        let keys = open_key_registry_with(dir.path(), &keychain_config(), &items).unwrap();

        // Assert
        assert!(keys.is_some());
        assert_eq!(stored_key(&memory).expect("key").len(), 32);
        assert!(dir.path().join(REGISTRY_FILE).is_file());
    }

    #[test]
    fn a_second_start_leaves_the_keychain_key_bytes_unchanged() {
        // Arrange
        let dir = tempfile::tempdir().unwrap();
        let (memory, items) = memory_keychain();
        let first = open_key_registry_with(dir.path(), &keychain_config(), &items)
            .unwrap()
            .unwrap();
        let key_id = first.new_event_key().unwrap();
        drop(first);
        let before = stored_key(&memory);

        // Act
        let second = open_key_registry_with(dir.path(), &keychain_config(), &items)
            .unwrap()
            .unwrap();

        // Assert
        assert_eq!(stored_key(&memory), before);
        assert!(matches!(
            second.open_key(&key_id).unwrap(),
            KeyLookup::Active(_)
        ));
    }

    #[test]
    fn a_second_start_leaves_the_key_file_bytes_unchanged() {
        // Arrange
        let dir = tempfile::tempdir().unwrap();
        let key_file = dir.path().join("master.key");
        let log_dir = dir.path().join("log");
        std::fs::create_dir(&log_dir).unwrap();
        let (_, items) = memory_keychain();
        open_key_registry_with(&log_dir, &file_config(&key_file), &items).unwrap();
        let before = std::fs::read(&key_file).unwrap();

        // Act
        open_key_registry_with(&log_dir, &file_config(&key_file), &items).unwrap();

        // Assert
        assert_eq!(before.len(), 32);
        assert_eq!(std::fs::read(&key_file).unwrap(), before);
        assert_eq!(
            std::fs::metadata(&key_file).unwrap().permissions().mode() & 0o777,
            0o600
        );
    }

    #[test]
    fn the_default_key_file_is_liam_key_under_the_liam_directory() {
        // Act
        let path = crate::models::resolve_path_with_home(
            "encryption.key_file",
            DEFAULT_KEY_FILE,
            "/home/alice",
        )
        .unwrap();

        // Assert
        assert_eq!(path, "/home/alice/.liam/liam.key");
    }

    #[test]
    fn a_first_start_makes_the_key_directory_for_a_default_style_key_path() {
        // Arrange
        let dir = tempfile::tempdir().unwrap();
        let key_file = dir.path().join("home").join(".liam").join("master.key");
        let log_dir = dir.path().join("log");
        std::fs::create_dir(&log_dir).unwrap();
        let (_, items) = memory_keychain();

        // Act
        open_key_registry_with(&log_dir, &file_config(&key_file), &items).unwrap();

        // Assert
        assert!(key_file.is_file());
    }

    #[test]
    fn a_locked_keychain_stops_the_start_with_the_fix_and_asks_only_once() {
        // Arrange
        let dir = tempfile::tempdir().unwrap();
        let locked = Arc::new(LockedKeychain::default());
        let items: Arc<dyn KeychainItems> = locked.clone();

        // Act
        let result = open_key_registry_with(dir.path(), &keychain_config(), &items);

        // Assert
        let message = format!("{:#}", result.err().expect("must stop"));
        assert!(message.contains("keychain is locked"), "{message}");
        assert!(message.contains("security unlock-keychain"), "{message}");
        assert_eq!(locked.calls(), 1, "no retry");
        assert!(!dir.path().join(REGISTRY_FILE).exists());
    }

    #[test]
    fn a_locked_keychain_on_an_existing_store_shows_the_unlock_fix_not_the_restore_one() {
        // Arrange
        let dir = tempfile::tempdir().unwrap();
        let (_, items) = memory_keychain();
        open_key_registry_with(dir.path(), &keychain_config(), &items).unwrap();
        let locked = Arc::new(LockedKeychain::default());
        let locked_items: Arc<dyn KeychainItems> = locked.clone();

        // Act
        let result = open_key_registry_with(dir.path(), &keychain_config(), &locked_items);

        // Assert
        let message = format!("{:#}", result.err().expect("must stop"));
        assert!(message.starts_with(KEYCHAIN_READ_FAILED), "{message}");
        assert!(message.contains("security unlock-keychain"), "{message}");
        assert!(!message.contains("liam key export"), "{message}");
        assert_eq!(locked.calls(), 1, "no retry");
    }

    #[test]
    fn a_sealed_log_whose_registry_is_gone_is_refused_not_taken_for_plaintext() {
        // Arrange
        let dir = tempfile::tempdir().unwrap();
        let (_, items) = memory_keychain();
        let keys = open_key_registry_with(dir.path(), &keychain_config(), &items)
            .unwrap()
            .unwrap();
        append_event(dir.path(), &node_event("1", "secret"), Some(&keys));
        drop(keys);
        std::fs::remove_file(dir.path().join(REGISTRY_FILE)).unwrap();
        let (memory, empty_items) = memory_keychain();

        // Act
        let result = open_key_registry_with(dir.path(), &EncryptionConfig::default(), &empty_items);

        // Assert
        let message = format!("{:#}", result.err().expect("must refuse"));
        assert!(message.contains(REGISTRY_FILE), "{message}");
        assert!(message.contains("liam key export"), "{message}");
        assert!(stored_key(&memory).is_none(), "no key may be made");
        assert!(!dir.path().join(REGISTRY_FILE).exists());
    }

    #[test]
    fn a_missing_keychain_key_is_an_error_once_a_registry_exists() {
        // Arrange
        let dir = tempfile::tempdir().unwrap();
        let (_, items) = memory_keychain();
        open_key_registry_with(dir.path(), &keychain_config(), &items).unwrap();
        let (empty, empty_items) = memory_keychain();

        // Act
        let result = open_key_registry_with(dir.path(), &keychain_config(), &empty_items);

        // Assert
        let message = format!("{:#}", result.err().expect("must refuse"));
        assert!(message.contains("liam key export"), "{message}");
        assert!(stored_key(&empty).is_none(), "no new key may be made");
    }

    #[test]
    fn a_missing_key_file_is_an_error_once_a_registry_exists() {
        // Arrange
        let dir = tempfile::tempdir().unwrap();
        let key_file = dir.path().join("master.key");
        let (_, items) = memory_keychain();
        open_key_registry_with(dir.path(), &file_config(&key_file), &items).unwrap();
        std::fs::remove_file(&key_file).unwrap();

        // Act
        let result = open_key_registry_with(dir.path(), &file_config(&key_file), &items);

        // Assert
        assert!(result.is_err());
        assert!(
            !key_file.exists(),
            "no new key may be made for an existing registry"
        );
    }

    #[test]
    fn a_file_source_without_a_key_file_is_an_error() {
        // Arrange
        let dir = tempfile::tempdir().unwrap();
        let (_, items) = memory_keychain();
        let config = EncryptionConfig {
            master_key: Some(MasterKeySource::File),
            key_file: None,
        };

        // Act
        let result = open_key_registry_with(dir.path(), &config, &items);

        // Assert
        assert!(result.is_err());
    }

    #[test]
    fn a_log_that_holds_plaintext_is_refused_even_when_a_source_is_named() {
        // Arrange
        let dir = tempfile::tempdir().unwrap();
        plaintext_log(dir.path());
        let (memory, items) = memory_keychain();

        // Act
        let result = open_key_registry_with(dir.path(), &keychain_config(), &items);

        // Assert
        let message = format!("{:#}", result.err().expect("must refuse"));
        assert!(message.contains("liam upgrade"), "{message}");
        assert!(!dir.path().join(REGISTRY_FILE).exists());
        assert!(stored_key(&memory).is_none(), "no key for a refused log");
    }

    #[test]
    fn an_export_opens_the_registry_is_owner_only_and_never_replaces_a_file() {
        // Arrange
        let dir = tempfile::tempdir().unwrap();
        let log_dir = dir.path().join("log");
        std::fs::create_dir(&log_dir).unwrap();
        let (_, items) = memory_keychain();
        let first = open_key_registry_with(&log_dir, &keychain_config(), &items)
            .unwrap()
            .unwrap();
        let key_id = first.new_event_key().unwrap();
        drop(first);
        let recovery = dir.path().join("recovery.key");

        // Act
        export_master_key(&keychain_config(), &items, &recovery).unwrap();
        let again = export_master_key(&keychain_config(), &items, &recovery);
        let restored = open_key_registry_with(&log_dir, &file_config(&recovery), &items)
            .unwrap()
            .unwrap();

        // Assert
        assert_eq!(
            std::fs::metadata(&recovery).unwrap().permissions().mode() & 0o777,
            0o600
        );
        assert!(again.is_err(), "an existing file must not be replaced");
        assert!(matches!(
            restored.open_key(&key_id).unwrap(),
            KeyLookup::Active(_)
        ));
    }

    #[test]
    fn an_export_makes_no_key_when_there_is_none() {
        // Arrange
        let dir = tempfile::tempdir().unwrap();
        let (memory, items) = memory_keychain();
        let recovery = dir.path().join("recovery.key");

        // Act
        let result = export_master_key(&keychain_config(), &items, &recovery);

        // Assert
        assert!(result.is_err());
        assert!(stored_key(&memory).is_none());
        assert!(!recovery.exists());
    }

    #[test]
    fn a_log_directory_that_cannot_be_listed_is_an_error_naming_it() {
        // Arrange
        let dir = tempfile::tempdir().unwrap();
        let not_a_directory = dir.path().join("liam.log");
        std::fs::write(&not_a_directory, b"x").unwrap();

        // Act
        let result = log_has_records(&not_a_directory);

        // Assert
        let message = format!("{:#}", result.unwrap_err());
        assert!(
            message.contains("could not read the log directory"),
            "{message}"
        );
        assert!(
            message.contains(&not_a_directory.display().to_string()),
            "{message}"
        );
    }

    #[test]
    fn a_missing_log_directory_or_an_empty_segment_holds_no_records() {
        // Arrange
        let dir = tempfile::tempdir().unwrap();
        let empty_segment = dir.path().join("00000000000000000000.wal");
        std::fs::write(&empty_segment, b"").unwrap();

        // Act
        let missing = log_has_records(&dir.path().join("absent")).unwrap();
        let empty = log_has_records(dir.path()).unwrap();

        // Assert
        assert!(!missing);
        assert!(!empty);
    }

    #[cfg(not(target_os = "macos"))]
    #[test]
    fn the_keychain_source_is_refused_off_macos() {
        // Arrange
        let dir = tempfile::tempdir().unwrap();

        // Act
        let result = open_key_registry(dir.path(), &keychain_config());

        // Assert
        assert!(result.is_err());
    }
}
