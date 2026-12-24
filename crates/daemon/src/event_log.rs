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
use crate::storelock::StoreLock;

/// Where the keychain keeps the master key.
pub(crate) const KEYCHAIN_SERVICE: &str = "liam";
pub(crate) const KEYCHAIN_ACCOUNT: &str = "log-master-key";
/// The key file used when the platform default is a file and none is named.
const DEFAULT_KEY_FILE: &str = "~/.liam/liam.key";

/// Opens the log directory for writing, creating it on first use. The writer
/// keeps the directory locked until it is dropped.
pub fn open_writer(log_dir: &Path, wal: WalConfig) -> anyhow::Result<WalWriter<SystemClock>> {
    WalWriter::open_with_system_clock(log_dir, wal)
        .with_context(|| format!("could not open the log in {}", log_dir.display()))
}

/// The login keychain, where there is one.
pub fn system_keychain() -> Box<dyn KeychainItems> {
    #[cfg(target_os = "macos")]
    {
        Box::new(liam_log::crypto::SecurityToolKeychain::new(
            liam_log::crypto::SECURITY_TOOL.into(),
            liam_log::crypto::DEFAULT_TIMEOUT,
        ))
    }
    #[cfg(not(target_os = "macos"))]
    {
        Box::new(liam_log::crypto::NoKeychain)
    }
}

/// Names a log known to hold no unsealed record, so the next start skips the scan.
pub const SEALED_STAMP_FILE: &str = "sealed.stamp";

/// The key registry of the log in `log_dir`. Every log is sealed. A log that
/// holds plaintext records is refused, whatever the key source, because only
/// `liamd encrypt-log` seals one safely. The first start with no key makes one,
/// and no later start replaces it.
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
    keychain: &dyn KeychainItems,
) -> anyhow::Result<Option<Arc<KeyRegistry>>> {
    open_checked(log_dir, encryption, keychain, Stamp::Write)
}

/// `open_key_registry_with` for a caller that must write nothing to the log
/// directory: a passing check does not leave the sealed stamp.
pub fn open_key_registry_read_only(
    log_dir: &Path,
    encryption: &EncryptionConfig,
    keychain: &dyn KeychainItems,
) -> anyhow::Result<Option<Arc<KeyRegistry>>> {
    open_checked(log_dir, encryption, keychain, Stamp::Skip)
}

fn open_checked(
    log_dir: &Path,
    encryption: &EncryptionConfig,
    keychain: &dyn KeychainItems,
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
        "the log in {} holds plaintext records and is not encrypted, so it is not opened; \
         run `liamd encrypt-log` to seal it, then start liamd again",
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
    keychain: &dyn KeychainItems,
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
    keychain: &dyn KeychainItems,
) -> anyhow::Result<()> {
    let has_registry = log_dir.join(REGISTRY_FILE).is_file();
    master_key(encryption, keychain, has_registry).map(drop)
}

fn open_registry(
    log_dir: &Path,
    encryption: &EncryptionConfig,
    keychain: &dyn KeychainItems,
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

/// Where a key file for `liam key move --to file` goes: the configured
/// `key_file`, else the default location.
pub fn key_file_target(encryption: &EncryptionConfig) -> anyhow::Result<PathBuf> {
    match encryption.key_file.as_deref() {
        Some(configured) => Ok(PathBuf::from(configured)),
        None => {
            let home = std::env::var("HOME").unwrap_or_default();
            Ok(PathBuf::from(crate::models::resolve_path_with_home(
                "encryption.key_file",
                DEFAULT_KEY_FILE,
                &home,
            )?))
        }
    }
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
    keychain: &dyn KeychainItems,
    has_registry: bool,
) -> anyhow::Result<Box<dyn MasterKeyProvider>> {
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
            Ok(Box::new(master))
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
            Ok(Box::new(master))
        }
        MasterKeySource::Keychain => {
            let master =
                KeychainMaster::open_or_create(keychain, KEYCHAIN_SERVICE, KEYCHAIN_ACCOUNT)
                    .context(KEYCHAIN_READ_FAILED)?;
            Ok(Box::new(master))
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
    keychain: &dyn KeychainItems,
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

/// Where `liam key move` puts the master key.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MoveTarget {
    /// A new key file at this path.
    File(PathBuf),
    /// The login keychain.
    Keychain,
}

/// The store a key move works on.
pub struct KeyMoveStore<'a> {
    /// The `liam.toml` whose `[encryption]` section names the key source.
    pub config_path: &'a Path,
    /// The database the daemon locks while it runs.
    pub database: &'a Path,
    /// The event log directory holding the key registry.
    pub log_dir: &'a Path,
}

/// Moves the master key to `target`: refuses while a daemon holds the store,
/// checks the key against the registry fingerprint, writes the new copy,
/// rewrites the `[encryption]` lines of `liam.toml`, and removes the old copy
/// last. A failure before the config rewrite removes the new copy.
pub fn move_master_key(
    store: &KeyMoveStore<'_>,
    encryption: &EncryptionConfig,
    keychain: &dyn KeychainItems,
    target: &MoveTarget,
) -> anyhow::Result<()> {
    let from = encryption.source();
    anyhow::ensure!(
        from != target.source(),
        "the master key is already kept in the {}",
        target.source().describe()
    );
    let _lock = StoreLock::acquire(store.database).with_context(|| {
        format!(
            "could not take the store lock on {}; stop liamd before moving the master key",
            store.database.display()
        )
    })?;
    tracing::info!(
        step = "validate",
        "checking the move before writing anything"
    );
    let config_text = rewritten_config_text(store.config_path, target)?;
    anyhow::ensure!(
        store.log_dir.join(REGISTRY_FILE).is_file(),
        "there is no key registry in {}, so there is no key to move",
        store.log_dir.display()
    );
    if let MoveTarget::File(path) = target {
        anyhow::ensure!(
            !path.exists(),
            "the key file {} already exists; it is not replaced",
            path.display()
        );
    }
    tracing::info!(step = "read", "moving the master key");
    let master = master_key(encryption, keychain, true)?;
    tracing::info!(step = "check", "checking the key against the registry");
    let master = check_master_key(store.log_dir, master)?;
    tracing::info!(step = "write", "writing the new copy of the master key");
    write_new_key_copy(master.as_ref(), keychain, target)?;
    tracing::info!(step = "config", "pointing liam.toml at the new copy");
    if let Err(error) = write_config(store.config_path, &config_text) {
        tracing::warn!(step = "rollback", "removing the new copy of the master key");
        if let Err(cleanup) = remove_key_copy(target_location(target), keychain) {
            tracing::warn!(error = %cleanup, "could not remove the new copy of the master key");
        }
        return Err(error);
    }
    tracing::info!(step = "remove", "removing the old copy of the master key");
    let old = match from {
        MasterKeySource::File => KeyLocation::File(key_file_path(encryption)?),
        MasterKeySource::Keychain => KeyLocation::Keychain,
    };
    remove_key_copy(old, keychain).context(
        "the master key moved and liam.toml is updated, but the old copy could not be removed; \
         remove it by hand",
    )
}

/// Checks `master` against the fingerprint in the key registry of `log_dir`
/// and hands it back.
pub(crate) fn check_master_key(
    log_dir: &Path,
    master: Box<dyn MasterKeyProvider>,
) -> anyhow::Result<Box<dyn MasterKeyProvider>> {
    let registry = KeyRegistry::open(log_dir, master).with_context(|| {
        format!(
            "the master key does not open the key registry in {}",
            log_dir.display()
        )
    })?;
    Ok(registry.into_master())
}

impl MoveTarget {
    fn source(&self) -> MasterKeySource {
        match self {
            Self::File(_) => MasterKeySource::File,
            Self::Keychain => MasterKeySource::Keychain,
        }
    }
}

impl MasterKeySource {
    pub(crate) fn describe(self) -> &'static str {
        match self {
            Self::File => "key file",
            Self::Keychain => "keychain",
        }
    }
}

/// One place a master key copy lives.
pub(crate) enum KeyLocation {
    File(PathBuf),
    Keychain,
}

fn target_location(target: &MoveTarget) -> KeyLocation {
    match target {
        MoveTarget::File(path) => KeyLocation::File(path.clone()),
        MoveTarget::Keychain => KeyLocation::Keychain,
    }
}

fn write_new_key_copy(
    master: &dyn MasterKeyProvider,
    keychain: &dyn KeychainItems,
    target: &MoveTarget,
) -> anyhow::Result<()> {
    match target {
        MoveTarget::File(path) => {
            if let Some(parent) = path
                .parent()
                .filter(|parent| !parent.as_os_str().is_empty())
            {
                std::fs::create_dir_all(parent).with_context(|| {
                    format!("could not make the key directory {}", parent.display())
                })?;
            }
            write_recovery_file(master, path)
                .with_context(|| format!("could not write the key file {}", path.display()))
        }
        MoveTarget::Keychain => keychain
            .add(
                KEYCHAIN_SERVICE,
                KEYCHAIN_ACCOUNT,
                master.export_secret().as_slice(),
            )
            .context("could not add the master key to the keychain"),
    }
}

pub(crate) fn remove_key_copy(
    location: KeyLocation,
    keychain: &dyn KeychainItems,
) -> anyhow::Result<()> {
    match location {
        KeyLocation::File(path) => std::fs::remove_file(&path)
            .with_context(|| format!("could not remove the key file {}", path.display())),
        KeyLocation::Keychain => keychain
            .remove(KEYCHAIN_SERVICE, KEYCHAIN_ACCOUNT)
            .context("could not remove the master key from the keychain"),
    }
}

const ENCRYPTION_SECTION: &str = "[encryption]";
const MASTER_KEY_FIELD: &str = "master_key";
const KEY_FILE_FIELD: &str = "key_file";

fn rewritten_config_text(config_path: &Path, target: &MoveTarget) -> anyhow::Result<String> {
    let text = std::fs::read_to_string(config_path)
        .with_context(|| format!("could not read {}", config_path.display()))?;
    rewrite_encryption_text(&text, target).with_context(|| {
        format!(
            "{} has no {MASTER_KEY_FIELD} line under {ENCRYPTION_SECTION}, so it is left as it is",
            config_path.display()
        )
    })
}

/// Replaces `config_path` with `text`, keeping the file's mode, and syncs the
/// file and its folder so the new text is on disk before the old key copy goes.
fn write_config(config_path: &Path, text: &str) -> anyhow::Result<()> {
    let temp = config_path.with_extension("toml.tmp");
    write_synced_copy(config_path, &temp, text)
        .and_then(|()| std::fs::rename(&temp, config_path))
        .and_then(|()| sync_parent_dir(config_path))
        .map_err(|error| {
            let _ = std::fs::remove_file(&temp);
            anyhow::Error::new(error).context(format!("could not write {}", config_path.display()))
        })
}

fn write_synced_copy(original: &Path, temp: &Path, text: &str) -> std::io::Result<()> {
    use std::io::Write;
    use std::os::unix::fs::{OpenOptionsExt, PermissionsExt};

    let permissions = std::fs::metadata(original)?.permissions();
    let mut file = std::fs::OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(true)
        .mode(permissions.mode())
        .open(temp)?;
    // The open mode is filtered by the umask, so set it again.
    file.set_permissions(permissions)?;
    file.write_all(text.as_bytes())?;
    file.sync_all()
}

fn sync_parent_dir(path: &Path) -> std::io::Result<()> {
    let parent = path
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    std::fs::File::open(parent)?.sync_all()
}

/// The config text with the `[encryption]` source lines pointing at `target`,
/// or `None` when that section has no `master_key` line.
fn rewrite_encryption_text(text: &str, target: &MoveTarget) -> Option<String> {
    let field = |line: &str| {
        let line = line.trim_start();
        line.strip_prefix(MASTER_KEY_FIELD)
            .map(|rest| ("master", rest))
            .or_else(|| line.strip_prefix(KEY_FILE_FIELD).map(|rest| ("file", rest)))
            .filter(|(_, rest)| rest.trim_start().starts_with('='))
            .map(|(name, _)| name)
    };
    let mut in_section = false;
    let mut replaced = false;
    let mut out = String::with_capacity(text.len());
    for line in text.split_inclusive('\n') {
        let trimmed = line.trim();
        if trimmed.starts_with('[') {
            in_section = trimmed == ENCRYPTION_SECTION;
        }
        match in_section.then(|| field(line)).flatten() {
            Some("master") => {
                replaced = true;
                out.push_str(&master_key_lines(target));
            }
            Some(_) => {}
            None => out.push_str(line),
        }
    }
    replaced.then_some(out)
}

fn master_key_lines(target: &MoveTarget) -> String {
    match target {
        MoveTarget::Keychain => format!("{MASTER_KEY_FIELD} = \"keychain\"\n"),
        MoveTarget::File(path) => format!(
            "{MASTER_KEY_FIELD} = \"file\"\n{KEY_FILE_FIELD} = {}\n",
            toml::Value::String(path.display().to_string())
        ),
    }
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
    fn sealed_log(dir: &Path, items: &dyn KeychainItems) -> Arc<KeyRegistry> {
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
    fn a_plaintext_log_is_refused_naming_the_encrypt_command_and_makes_no_key() {
        // Arrange
        let dir = tempfile::tempdir().unwrap();
        plaintext_log(dir.path());
        let (memory, items) = memory_keychain();
        let config = EncryptionConfig::default();

        // Act
        let result = open_key_registry_with(dir.path(), &config, &items);

        // Assert
        let message = format!("{:#}", result.err().expect("must refuse"));
        assert!(message.contains("liamd encrypt-log"), "{message}");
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
    fn ensuring_the_master_key_of_a_new_log_makes_it_in_the_keychain_without_touching_the_log() {
        // Arrange
        let dir = tempfile::tempdir().unwrap();
        let (memory, items) = memory_keychain();

        // Act
        ensure_master_key(dir.path(), &keychain_config(), &items).unwrap();

        // Assert
        assert!(stored_key(&memory).is_some());
        assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 0);
    }

    #[test]
    fn ensuring_the_master_key_of_a_log_with_a_registry_needs_the_key_to_exist() {
        // Arrange
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join(REGISTRY_FILE), b"registry").unwrap();
        let (memory, items) = memory_keychain();

        // Act
        let result = ensure_master_key(dir.path(), &keychain_config(), &items);

        // Assert
        let message = format!("{:#}", result.expect_err("must stop"));
        assert!(message.contains("liam key export"), "{message}");
        assert_eq!(stored_key(&memory), None);
    }

    #[test]
    fn ensuring_the_master_key_with_a_locked_keychain_stops_with_the_unlock_fix() {
        // Arrange
        let dir = tempfile::tempdir().unwrap();
        let locked: Arc<dyn KeychainItems> = Arc::new(LockedKeychain::default());

        // Act
        let result = ensure_master_key(dir.path(), &keychain_config(), &locked);

        // Assert
        let message = format!("{:#}", result.expect_err("must stop"));
        assert!(message.contains("security unlock-keychain"), "{message}");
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
        assert!(message.contains("liamd encrypt-log"), "{message}");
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

    const MOVE_DATABASE: &str = "liam.db";
    const MOVE_LOG_DIR: &str = "log";
    const MOVE_CONFIG: &str = "liam.toml";
    const MOVE_KEY_FILE: &str = "master.key";
    const OWNER_ONLY: u32 = 0o600;
    const KEYCHAIN_CONFIG_TEXT: &str = "[encryption]\nmaster_key = \"keychain\"\n";

    fn file_config_text(key_file: &Path) -> String {
        format!(
            "[encryption]\nmaster_key = \"file\"\nkey_file = \"{}\"\n",
            key_file.display()
        )
    }

    /// A temp folder with a sealed log, its `liam.toml` and the paths to move
    /// the key of.
    struct MoveFixture {
        dir: tempfile::TempDir,
    }

    impl MoveFixture {
        fn new(config_text: &str) -> Self {
            let dir = tempfile::tempdir().unwrap();
            std::fs::create_dir(dir.path().join(MOVE_LOG_DIR)).unwrap();
            std::fs::write(dir.path().join(MOVE_CONFIG), config_text).unwrap();
            Self { dir }
        }

        fn key_file(&self) -> PathBuf {
            self.dir.path().join(MOVE_KEY_FILE)
        }

        fn config_path(&self) -> PathBuf {
            self.dir.path().join(MOVE_CONFIG)
        }

        fn log_dir(&self) -> PathBuf {
            self.dir.path().join(MOVE_LOG_DIR)
        }

        fn config_text(&self) -> String {
            std::fs::read_to_string(self.config_path()).unwrap()
        }

        fn mv(
            &self,
            encryption: &EncryptionConfig,
            items: &dyn KeychainItems,
            target: &MoveTarget,
        ) -> anyhow::Result<()> {
            let database = self.dir.path().join(MOVE_DATABASE);
            let config_path = self.config_path();
            let log_dir = self.log_dir();
            let store = KeyMoveStore {
                config_path: &config_path,
                database: &database,
                log_dir: &log_dir,
            };
            move_master_key(&store, encryption, items, target)
        }
    }

    #[test]
    fn moving_the_key_from_a_file_to_the_keychain_leaves_one_copy_and_opens_the_store() {
        // Arrange
        let fixture = MoveFixture::new("");
        let key_file = fixture.key_file();
        std::fs::write(fixture.config_path(), file_config_text(&key_file)).unwrap();
        let (memory, items) = memory_keychain();
        open_key_registry_with(&fixture.log_dir(), &file_config(&key_file), &items).unwrap();
        let key_before = std::fs::read(&key_file).unwrap();

        // Act
        fixture
            .mv(&file_config(&key_file), &items, &MoveTarget::Keychain)
            .unwrap();

        // Assert
        assert_eq!(stored_key(&memory), Some(key_before));
        assert!(!key_file.exists(), "the old key file must be removed");
        assert_eq!(fixture.config_text(), KEYCHAIN_CONFIG_TEXT);
        assert!(open_key_registry_with(&fixture.log_dir(), &keychain_config(), &items).is_ok());
    }

    #[test]
    fn moving_the_key_from_the_keychain_to_a_file_leaves_one_copy_and_opens_the_store() {
        // Arrange
        let fixture = MoveFixture::new(KEYCHAIN_CONFIG_TEXT);
        let key_file = fixture.key_file();
        let (memory, items) = memory_keychain();
        open_key_registry_with(&fixture.log_dir(), &keychain_config(), &items).unwrap();
        let key_before = stored_key(&memory).expect("the keychain holds the key");

        // Act
        fixture
            .mv(
                &keychain_config(),
                &items,
                &MoveTarget::File(key_file.clone()),
            )
            .unwrap();

        // Assert
        assert_eq!(std::fs::read(&key_file).unwrap(), key_before);
        assert_eq!(
            std::fs::metadata(&key_file).unwrap().permissions().mode() & 0o777,
            OWNER_ONLY
        );
        assert!(
            stored_key(&memory).is_none(),
            "the keychain item must be removed"
        );
        assert_eq!(fixture.config_text(), file_config_text(&key_file));
        assert!(
            open_key_registry_with(&fixture.log_dir(), &file_config(&key_file), &items).is_ok()
        );
    }

    #[test]
    fn the_rewritten_config_keeps_the_mode_of_the_original() {
        // Arrange
        const SHARED_MODE: u32 = 0o640;
        let fixture = MoveFixture::new(KEYCHAIN_CONFIG_TEXT);
        std::fs::set_permissions(
            fixture.config_path(),
            std::fs::Permissions::from_mode(SHARED_MODE),
        )
        .unwrap();
        let (_, items) = memory_keychain();
        open_key_registry_with(&fixture.log_dir(), &keychain_config(), &items).unwrap();

        // Act
        fixture
            .mv(
                &keychain_config(),
                &items,
                &MoveTarget::File(fixture.key_file()),
            )
            .unwrap();

        // Assert
        let mode = std::fs::metadata(fixture.config_path())
            .unwrap()
            .permissions()
            .mode();
        assert_eq!(mode & 0o777, SHARED_MODE);
    }

    #[test]
    fn a_key_that_does_not_match_the_registry_is_refused_and_nothing_changes() {
        // Arrange
        let fixture = MoveFixture::new(KEYCHAIN_CONFIG_TEXT);
        let (memory, items) = memory_keychain();
        open_key_registry_with(&fixture.log_dir(), &keychain_config(), &items).unwrap();
        let other = fixture.dir.path().join("other.key");
        FileMaster::generate(&other).unwrap();
        let wrong_key = std::fs::read(&other).unwrap();
        memory.remove(KEYCHAIN_SERVICE, KEYCHAIN_ACCOUNT).unwrap();
        memory
            .add(KEYCHAIN_SERVICE, KEYCHAIN_ACCOUNT, &wrong_key)
            .unwrap();
        let target = fixture.key_file();

        // Act
        let result = fixture.mv(
            &keychain_config(),
            &items,
            &MoveTarget::File(target.clone()),
        );

        // Assert
        assert!(result.is_err());
        assert_eq!(fixture.config_text(), KEYCHAIN_CONFIG_TEXT);
        assert!(!target.exists(), "no key file may be written");
        assert_eq!(stored_key(&memory), Some(wrong_key));
    }

    /// A keychain over `MemoryKeychain` that counts `add` calls and can fail them.
    struct RecordingKeychain {
        inner: MemoryKeychain,
        fail_add: bool,
        add_calls: std::sync::atomic::AtomicUsize,
    }

    impl RecordingKeychain {
        fn new(fail_add: bool) -> Arc<Self> {
            Arc::new(Self {
                inner: MemoryKeychain::default(),
                fail_add,
                add_calls: std::sync::atomic::AtomicUsize::new(0),
            })
        }

        fn add_calls(&self) -> usize {
            self.add_calls.load(std::sync::atomic::Ordering::SeqCst)
        }

        fn holds_key(&self) -> bool {
            self.inner
                .read(KEYCHAIN_SERVICE, KEYCHAIN_ACCOUNT)
                .expect("read")
                .is_some()
        }
    }

    impl KeychainItems for RecordingKeychain {
        fn read(
            &self,
            service: &str,
            account: &str,
        ) -> Result<Option<zeroize::Zeroizing<Vec<u8>>>, CryptoError> {
            self.inner.read(service, account)
        }

        fn add(&self, service: &str, account: &str, secret: &[u8]) -> Result<(), CryptoError> {
            self.add_calls
                .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            if self.fail_add {
                return Err(CryptoError::Keychain("add refused".to_owned()));
            }
            self.inner.add(service, account, secret)
        }

        fn remove(&self, service: &str, account: &str) -> Result<(), CryptoError> {
            self.inner.remove(service, account)
        }
    }

    /// Seals a log with a fresh key file, then returns the fixture, the key
    /// file and its bytes.
    fn file_sealed_fixture(config_text: Option<&str>) -> (MoveFixture, PathBuf, Vec<u8>) {
        let fixture = MoveFixture::new("");
        let key_file = fixture.key_file();
        let text = config_text.map_or_else(|| file_config_text(&key_file), str::to_owned);
        std::fs::write(fixture.config_path(), text).unwrap();
        let (_, items) = memory_keychain();
        open_key_registry_with(&fixture.log_dir(), &file_config(&key_file), &items).unwrap();
        let bytes = std::fs::read(&key_file).unwrap();
        (fixture, key_file, bytes)
    }

    #[test]
    fn a_failing_keychain_write_leaves_the_old_key_file_the_config_and_the_keychain_unchanged() {
        // Arrange
        let (fixture, key_file, key_before) = file_sealed_fixture(None);
        let config_before = std::fs::read(fixture.config_path()).unwrap();
        let recording = RecordingKeychain::new(true);
        let items: Arc<dyn KeychainItems> = recording.clone();

        // Act
        let result = fixture.mv(&file_config(&key_file), &items, &MoveTarget::Keychain);

        // Assert
        assert!(result.is_err());
        assert_eq!(std::fs::read(&key_file).unwrap(), key_before);
        assert_eq!(std::fs::read(fixture.config_path()).unwrap(), config_before);
        assert!(!recording.holds_key());
    }

    #[test]
    fn a_config_with_no_master_key_line_is_refused_before_a_keychain_write() {
        // Arrange
        let (fixture, key_file, key_before) = file_sealed_fixture(Some("[encryption]\n"));
        let recording = RecordingKeychain::new(false);
        let items: Arc<dyn KeychainItems> = recording.clone();

        // Act
        let result = fixture.mv(&file_config(&key_file), &items, &MoveTarget::Keychain);

        // Assert
        assert!(result.is_err());
        assert_eq!(recording.add_calls(), 0, "nothing may be written first");
        assert!(!recording.holds_key());
        assert_eq!(std::fs::read(&key_file).unwrap(), key_before);
        assert_eq!(fixture.config_text(), "[encryption]\n");
    }

    #[test]
    fn a_config_with_no_master_key_line_is_refused_before_a_key_file_write() {
        // Arrange
        let fixture = MoveFixture::new("[encryption]\n");
        let (memory, items) = memory_keychain();
        open_key_registry_with(&fixture.log_dir(), &keychain_config(), &items).unwrap();
        let key_before = stored_key(&memory).expect("the keychain holds the key");
        let target = fixture.key_file();

        // Act
        let result = fixture.mv(
            &keychain_config(),
            &items,
            &MoveTarget::File(target.clone()),
        );

        // Assert
        assert!(result.is_err());
        assert!(!target.exists(), "no key file may be written");
        assert_eq!(stored_key(&memory), Some(key_before));
        assert_eq!(fixture.config_text(), "[encryption]\n");
    }

    #[test]
    fn a_failing_config_write_removes_the_new_copy_and_keeps_the_old_source() {
        // Arrange
        let fixture = MoveFixture::new(KEYCHAIN_CONFIG_TEXT);
        let (memory, items) = memory_keychain();
        open_key_registry_with(&fixture.log_dir(), &keychain_config(), &items).unwrap();
        let key_before = stored_key(&memory).expect("the keychain holds the key");
        std::fs::create_dir(fixture.config_path().with_extension("toml.tmp")).unwrap();
        let target = fixture.key_file();

        // Act
        let result = fixture.mv(
            &keychain_config(),
            &items,
            &MoveTarget::File(target.clone()),
        );

        // Assert
        assert!(result.is_err());
        assert!(!target.exists(), "the new key file must be removed");
        assert_eq!(stored_key(&memory), Some(key_before));
        assert_eq!(fixture.config_text(), KEYCHAIN_CONFIG_TEXT);
    }

    #[test]
    fn a_log_dir_with_no_key_registry_is_refused_and_nothing_is_written() {
        // Arrange
        let fixture = MoveFixture::new("");
        let key_file = fixture.key_file();
        std::fs::write(fixture.config_path(), file_config_text(&key_file)).unwrap();
        FileMaster::generate(&key_file).unwrap();
        let key_before = std::fs::read(&key_file).unwrap();
        let recording = RecordingKeychain::new(false);
        let items: Arc<dyn KeychainItems> = recording.clone();

        // Act
        let result = fixture.mv(&file_config(&key_file), &items, &MoveTarget::Keychain);

        // Assert
        assert!(result.is_err());
        assert!(
            !fixture.log_dir().join(REGISTRY_FILE).exists(),
            "no registry may be created"
        );
        assert_eq!(recording.add_calls(), 0);
        assert_eq!(std::fs::read(&key_file).unwrap(), key_before);
        assert_eq!(fixture.config_text(), file_config_text(&key_file));
    }

    #[test]
    fn a_target_key_file_that_already_exists_is_refused_and_left_unchanged() {
        // Arrange
        let fixture = MoveFixture::new(KEYCHAIN_CONFIG_TEXT);
        let (memory, items) = memory_keychain();
        open_key_registry_with(&fixture.log_dir(), &keychain_config(), &items).unwrap();
        let key_before = stored_key(&memory).expect("the keychain holds the key");
        let target = fixture.key_file();
        std::fs::write(&target, b"not the master key").unwrap();

        // Act
        let result = fixture.mv(
            &keychain_config(),
            &items,
            &MoveTarget::File(target.clone()),
        );

        // Assert
        assert!(result.is_err());
        assert_eq!(std::fs::read(&target).unwrap(), b"not the master key");
        assert_eq!(stored_key(&memory), Some(key_before));
        assert_eq!(fixture.config_text(), KEYCHAIN_CONFIG_TEXT);
    }
}
