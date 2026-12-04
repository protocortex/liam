// SPDX-License-Identifier: Apache-2.0

//! Master key providers: the secret that wraps every data key in the registry.
//! The master key never sits beside the log, so a copy of the log directory
//! alone opens nothing.

use std::collections::HashMap;
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, PoisonError};

use zeroize::Zeroizing;

use super::{
    aead_open, aead_seal, hmac_sha256, random_array, CryptoError, DataKey, KEY_LEN, NONCE_LEN,
};

/// What a master key wraps: a nonce followed by the sealed body.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Wrapped(Vec<u8>);

impl Wrapped {
    pub fn from_bytes(bytes: Vec<u8>) -> Self {
        Self(bytes)
    }

    pub fn as_bytes(&self) -> &[u8] {
        &self.0
    }
}

/// Wraps and unwraps small secrets under a master key. `aad` binds a wrapped
/// secret to what it is for, so one cannot be moved to another record.
pub trait MasterKeyProvider: Send + Sync {
    /// A fingerprint of the master key (not the key), recorded beside each
    /// wrapped secret so a registry opened with the wrong master says so.
    fn master_key_id(&self) -> &str;
    fn wrap(&self, aad: &[u8], secret: &[u8]) -> Result<Wrapped, CryptoError>;
    fn unwrap(&self, aad: &[u8], wrapped: &Wrapped) -> Result<Zeroizing<Vec<u8>>, CryptoError>;
    /// The master key itself, for a recovery copy. Handle it as the secret it is.
    fn export_secret(&self) -> Zeroizing<[u8; KEY_LEN]>;
}

/// Domain separator for the master key fingerprint.
const FINGERPRINT_LABEL: &[u8] = b"liam master key id v1";
/// Hex characters of the fingerprint kept as the id.
const FINGERPRINT_CHARS: usize = 16;
/// Random bytes in the name of a staged key file.
const STAGED_SUFFIX_BYTES: usize = 8;

/// The wrapping logic every provider shares: AES-256-GCM under a 32-byte master.
struct Master {
    id: String,
    key: DataKey,
}

impl Master {
    fn new(key: DataKey) -> Self {
        let fingerprint = hmac_sha256(key.as_bytes(), FINGERPRINT_LABEL);
        let id = fingerprint
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect::<String>()[..FINGERPRINT_CHARS]
            .to_owned();
        Self { id, key }
    }

    fn wrap(&self, aad: &[u8], secret: &[u8]) -> Result<Wrapped, CryptoError> {
        let sealed = aead_seal(&self.key, aad, secret)?;
        let mut bytes = Vec::with_capacity(NONCE_LEN + sealed.body.len());
        bytes.extend_from_slice(&sealed.nonce);
        bytes.extend_from_slice(&sealed.body);
        Ok(Wrapped(bytes))
    }

    fn export_secret(&self) -> Zeroizing<[u8; KEY_LEN]> {
        Zeroizing::new(*self.key.as_bytes())
    }

    fn unwrap(&self, aad: &[u8], wrapped: &Wrapped) -> Result<Zeroizing<Vec<u8>>, CryptoError> {
        let (nonce, body) = wrapped
            .0
            .split_at_checked(NONCE_LEN)
            .ok_or(CryptoError::Tampered)?;
        let nonce: [u8; NONCE_LEN] = nonce.try_into().map_err(|_| CryptoError::Tampered)?;
        aead_open(&self.key, aad, &nonce, body)
    }
}

macro_rules! master_provider {
    ($name:ident) => {
        impl MasterKeyProvider for $name {
            fn master_key_id(&self) -> &str {
                &self.0.id
            }

            fn wrap(&self, aad: &[u8], secret: &[u8]) -> Result<Wrapped, CryptoError> {
                self.0.wrap(aad, secret)
            }

            fn unwrap(
                &self,
                aad: &[u8],
                wrapped: &Wrapped,
            ) -> Result<Zeroizing<Vec<u8>>, CryptoError> {
                self.0.unwrap(aad, wrapped)
            }

            fn export_secret(&self) -> Zeroizing<[u8; KEY_LEN]> {
                self.0.export_secret()
            }
        }
    };
}

/// A master key read from a file that only its owner may access.
pub struct FileMaster(Master);

master_provider!(FileMaster);

impl FileMaster {
    /// Reads the key file. A missing file is an error, never a reason to make
    /// a key: generating one silently would orphan every key wrapped before.
    pub fn open(path: &Path) -> Result<Self, CryptoError> {
        let metadata = fs::metadata(path).map_err(|error| match error.kind() {
            std::io::ErrorKind::NotFound => CryptoError::KeyFileMissing {
                path: path.to_path_buf(),
            },
            _ => CryptoError::Io(error),
        })?;
        refuse_loose_mode(path, &metadata)?;
        let bytes = Zeroizing::new(fs::read(path)?);
        let key: [u8; KEY_LEN] =
            bytes
                .as_slice()
                .try_into()
                .map_err(|_| CryptoError::KeyFileLength {
                    path: path.to_path_buf(),
                    found: bytes.len(),
                })?;
        Ok(Self(Master::new(DataKey::from_bytes(key))))
    }

    /// Writes a new random key file, readable by its owner only. Fails if the
    /// file exists, so an existing key is never replaced.
    pub fn generate(path: &Path) -> Result<(), CryptoError> {
        Self::generate_with(path, |_staged| Ok(()))
    }

    /// `generate` with a step run after the key is staged and before it is
    /// published, so a test can fail there as a crash would.
    fn generate_with(
        path: &Path,
        before_publish: impl FnOnce(&Path) -> Result<(), CryptoError>,
    ) -> Result<(), CryptoError> {
        let key = Zeroizing::new(random_array::<KEY_LEN>()?);
        publish_key_file(path, key.as_slice(), before_publish)
    }
}

/// Writes the master key of `master` to a new file at `path`, readable by its
/// owner only, as a recovery copy that `FileMaster::open` reads back. Fails if
/// the file exists.
pub fn write_recovery_file(master: &dyn MasterKeyProvider, path: &Path) -> Result<(), CryptoError> {
    let secret = master.export_secret();
    publish_key_file(path, secret.as_slice(), |_staged| Ok(()))
}

/// Stages `bytes` in a private temporary file beside `path`, then links it to
/// `path`. A link fails when `path` exists, so an existing key is never
/// replaced, and `path` never holds a partly written key: it appears whole or
/// not at all. The staged name is removed on every outcome that returns.
///
/// Where the filesystem refuses hard links (exFAT, FAT), the key is instead
/// written straight to `path`, created exclusively. That path can then hold a
/// partly written key if the process dies mid-write.
fn publish_key_file(
    path: &Path,
    bytes: &[u8],
    before_publish: impl FnOnce(&Path) -> Result<(), CryptoError>,
) -> Result<(), CryptoError> {
    publish_key_file_with(path, bytes, before_publish, |staged, path| {
        fs::hard_link(staged, path)
    })
}

fn publish_key_file_with(
    path: &Path,
    bytes: &[u8],
    before_publish: impl FnOnce(&Path) -> Result<(), CryptoError>,
    link: impl FnOnce(&Path, &Path) -> std::io::Result<()>,
) -> Result<(), CryptoError> {
    let staged = staged_name(path)?;
    let result = stage_and_link(path, &staged, bytes, before_publish, link);
    // Best effort: a leftover staged copy holds the same secret as the key.
    let _ = fs::remove_file(&staged);
    result
}

fn private_new_file(path: &Path) -> std::io::Result<fs::File> {
    let mut options = OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    std::os::unix::fs::OpenOptionsExt::mode(&mut options, 0o600);
    options.open(path)
}

fn key_file_exists(path: &Path, error: std::io::Error) -> CryptoError {
    match error.kind() {
        std::io::ErrorKind::AlreadyExists => CryptoError::KeyFileExists {
            path: path.to_path_buf(),
        },
        _ => CryptoError::Io(error),
    }
}

/// Whether a failed link means the filesystem has no hard links, as opposed to
/// a problem with this one path.
fn link_unsupported(error: &std::io::Error) -> bool {
    matches!(
        error.kind(),
        std::io::ErrorKind::Unsupported | std::io::ErrorKind::PermissionDenied
    )
}

fn stage_and_link(
    path: &Path,
    staged: &Path,
    bytes: &[u8],
    before_publish: impl FnOnce(&Path) -> Result<(), CryptoError>,
    link: impl FnOnce(&Path, &Path) -> std::io::Result<()>,
) -> Result<(), CryptoError> {
    let mut file = private_new_file(staged)?;
    file.write_all(bytes)?;
    file.sync_all()?;
    drop(file);
    before_publish(staged)?;
    match link(staged, path) {
        Ok(()) => {}
        Err(error) if link_unsupported(&error) => write_in_place(path, bytes)?,
        Err(error) => return Err(key_file_exists(path, error)),
    }
    if let Some(dir) = path.parent().filter(|dir| !dir.as_os_str().is_empty()) {
        fs::File::open(dir)?.sync_all()?;
    }
    Ok(())
}

/// The fallback publish: `create_new` refuses an existing file and a symlink.
fn write_in_place(path: &Path, bytes: &[u8]) -> Result<(), CryptoError> {
    let mut file = private_new_file(path).map_err(|error| key_file_exists(path, error))?;
    let written = file.write_all(bytes).and_then(|()| file.sync_all());
    if let Err(error) = written {
        drop(file);
        // A partial key must not stay behind as if it were a good copy.
        let _ = fs::remove_file(path);
        return Err(CryptoError::Io(error));
    }
    Ok(())
}

/// A hidden sibling of `path` that no other start shares.
fn staged_name(path: &Path) -> Result<PathBuf, CryptoError> {
    let name = path
        .file_name()
        .ok_or_else(|| std::io::Error::other("the key file path has no file name"))?;
    let mut staged = std::ffi::OsString::from(".");
    staged.push(name);
    staged.push(format!(
        ".{}.tmp",
        hex(&random_array::<STAGED_SUFFIX_BYTES>()?)
    ));
    Ok(path.with_file_name(staged))
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|byte| format!("{byte:02x}")).collect()
}

#[cfg(unix)]
fn refuse_loose_mode(path: &Path, metadata: &fs::Metadata) -> Result<(), CryptoError> {
    use std::os::unix::fs::PermissionsExt;

    /// Any bit for group or others.
    const OTHERS_AND_GROUP: u32 = 0o077;
    let mode = metadata.permissions().mode() & 0o777;
    if mode & OTHERS_AND_GROUP != 0 {
        return Err(CryptoError::KeyFileMode {
            path: path.to_path_buf(),
            mode,
        });
    }
    Ok(())
}

#[cfg(not(unix))]
fn refuse_loose_mode(_path: &Path, _metadata: &fs::Metadata) -> Result<(), CryptoError> {
    Ok(())
}

/// Where a keychain keeps a secret, so tests need no real keychain.
pub trait KeychainItems: Send + Sync {
    fn read(&self, service: &str, account: &str)
        -> Result<Option<Zeroizing<Vec<u8>>>, CryptoError>;
    /// Adds an item and fails with `KeychainItemExists` when there is one, so
    /// a key that is already stored is never replaced.
    fn add(&self, service: &str, account: &str, secret: &[u8]) -> Result<(), CryptoError>;
    fn remove(&self, service: &str, account: &str) -> Result<(), CryptoError>;
}

/// An in-memory keychain for tests.
#[derive(Default)]
pub struct MemoryKeychain {
    items: Mutex<HashMap<(String, String), Vec<u8>>>,
}

impl KeychainItems for MemoryKeychain {
    fn read(
        &self,
        service: &str,
        account: &str,
    ) -> Result<Option<Zeroizing<Vec<u8>>>, CryptoError> {
        let items = self.items.lock().unwrap_or_else(PoisonError::into_inner);
        Ok(items
            .get(&(service.to_owned(), account.to_owned()))
            .cloned()
            .map(Zeroizing::new))
    }

    fn add(&self, service: &str, account: &str, secret: &[u8]) -> Result<(), CryptoError> {
        let mut items = self.items.lock().unwrap_or_else(PoisonError::into_inner);
        match items.entry((service.to_owned(), account.to_owned())) {
            std::collections::hash_map::Entry::Occupied(_) => Err(CryptoError::KeychainItemExists),
            std::collections::hash_map::Entry::Vacant(slot) => {
                slot.insert(secret.to_vec());
                Ok(())
            }
        }
    }

    fn remove(&self, service: &str, account: &str) -> Result<(), CryptoError> {
        let mut items = self.items.lock().unwrap_or_else(PoisonError::into_inner);
        items.remove(&(service.to_owned(), account.to_owned()));
        Ok(())
    }
}

/// The macOS login keychain.
#[cfg(target_os = "macos")]
pub struct SystemKeychain;

#[cfg(target_os = "macos")]
impl SystemKeychain {
    /// `errSecItemNotFound`: the item does not exist, which is not a failure.
    const ITEM_NOT_FOUND: i32 = -25300;
    /// `errSecDuplicateItem`: an item with this service and account exists.
    const DUPLICATE_ITEM: i32 = -25299;
    /// `errSecInteractionNotAllowed`, `errSecAuthFailed` and `errUserCanceled`:
    /// the keychain is locked and was not unlocked.
    const LOCKED: [i32; 3] = [-25308, -25293, -128];

    fn failure(error: &security_framework::base::Error) -> CryptoError {
        if Self::LOCKED.contains(&error.code()) {
            CryptoError::KeychainLocked
        } else {
            CryptoError::Keychain(error.to_string())
        }
    }
}

#[cfg(target_os = "macos")]
impl KeychainItems for SystemKeychain {
    fn read(
        &self,
        service: &str,
        account: &str,
    ) -> Result<Option<Zeroizing<Vec<u8>>>, CryptoError> {
        match security_framework::passwords::get_generic_password(service, account) {
            Ok(secret) => Ok(Some(Zeroizing::new(secret))),
            Err(error) if error.code() == Self::ITEM_NOT_FOUND => Ok(None),
            Err(error) => Err(Self::failure(&error)),
        }
    }

    #[allow(deprecated)]
    fn add(&self, service: &str, account: &str, secret: &[u8]) -> Result<(), CryptoError> {
        // Not `set_generic_password`, which replaces an existing item.
        let keychain = security_framework::os::macos::keychain::SecKeychain::default()
            .map_err(|error| Self::failure(&error))?;
        keychain
            .add_generic_password(service, account, secret)
            .map_err(|error| match error.code() {
                Self::DUPLICATE_ITEM => CryptoError::KeychainItemExists,
                _ => Self::failure(&error),
            })
    }

    fn remove(&self, service: &str, account: &str) -> Result<(), CryptoError> {
        match security_framework::passwords::delete_generic_password(service, account) {
            Ok(()) => Ok(()),
            Err(error) if error.code() == Self::ITEM_NOT_FOUND => Ok(()),
            Err(error) => Err(Self::failure(&error)),
        }
    }
}

/// Stands in for the keychain where there is none: every call says so.
#[cfg(not(target_os = "macos"))]
pub struct NoKeychain;

#[cfg(not(target_os = "macos"))]
impl NoKeychain {
    fn refuse<T>() -> Result<T, CryptoError> {
        Err(CryptoError::Keychain(
            "the keychain is only available on macOS; set encryption.master_key = \"file\""
                .to_owned(),
        ))
    }
}

#[cfg(not(target_os = "macos"))]
impl KeychainItems for NoKeychain {
    fn read(&self, _: &str, _: &str) -> Result<Option<Zeroizing<Vec<u8>>>, CryptoError> {
        Self::refuse()
    }

    fn add(&self, _: &str, _: &str, _: &[u8]) -> Result<(), CryptoError> {
        Self::refuse()
    }

    fn remove(&self, _: &str, _: &str) -> Result<(), CryptoError> {
        Self::refuse()
    }
}

/// A master key kept in a keychain item, made on first use.
pub struct KeychainMaster(Master);

master_provider!(KeychainMaster);

impl KeychainMaster {
    /// Reads the item, or makes and stores a random key when there is none.
    /// Choosing the keychain in the configuration is the consent to make one.
    /// The item is added, never replaced: when another process made it between
    /// the read and the add, that key is the one used. A failed read is never
    /// retried, so a locked keychain stops here.
    pub fn open_or_create(
        items: &Arc<dyn KeychainItems>,
        service: &str,
        account: &str,
    ) -> Result<Self, CryptoError> {
        if let Some(key) = read_key(items.as_ref(), service, account)? {
            return Ok(Self(Master::new(key)));
        }
        let key = DataKey::random()?;
        match items.add(service, account, key.as_bytes()) {
            Ok(()) => Ok(Self(Master::new(key))),
            Err(CryptoError::KeychainItemExists) => {
                let stored = read_key(items.as_ref(), service, account)?
                    .ok_or(CryptoError::KeychainItemMissing)?;
                Ok(Self(Master::new(stored)))
            }
            Err(error) => Err(error),
        }
    }

    /// Reads the item and fails when there is none, so a command that only
    /// copies the key never makes one.
    pub fn open_existing(
        items: &Arc<dyn KeychainItems>,
        service: &str,
        account: &str,
    ) -> Result<Self, CryptoError> {
        let key =
            read_key(items.as_ref(), service, account)?.ok_or(CryptoError::KeychainItemMissing)?;
        Ok(Self(Master::new(key)))
    }
}

fn read_key(
    items: &dyn KeychainItems,
    service: &str,
    account: &str,
) -> Result<Option<DataKey>, CryptoError> {
    let Some(stored) = items.read(service, account)? else {
        return Ok(None);
    };
    let bytes: [u8; KEY_LEN] = stored.as_slice().try_into().map_err(|_| {
        CryptoError::Keychain(format!(
            "the keychain item holds {} bytes, expected {KEY_LEN}",
            stored.len()
        ))
    })?;
    Ok(Some(DataKey::from_bytes(bytes)))
}

/// A keychain that fails every call as a locked one does, counting the calls,
/// for tests in this and other crates.
#[cfg(any(test, feature = "test-support"))]
#[derive(Default)]
pub struct LockedKeychain {
    calls: std::sync::atomic::AtomicUsize,
}

#[cfg(any(test, feature = "test-support"))]
impl LockedKeychain {
    /// How many times the keychain was asked for anything.
    pub fn calls(&self) -> usize {
        self.calls.load(std::sync::atomic::Ordering::SeqCst)
    }

    fn refuse<T>(&self) -> Result<T, CryptoError> {
        self.calls.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        Err(CryptoError::KeychainLocked)
    }
}

#[cfg(any(test, feature = "test-support"))]
impl KeychainItems for LockedKeychain {
    fn read(&self, _: &str, _: &str) -> Result<Option<Zeroizing<Vec<u8>>>, CryptoError> {
        self.refuse()
    }

    fn add(&self, _: &str, _: &str, _: &[u8]) -> Result<(), CryptoError> {
        self.refuse()
    }

    fn remove(&self, _: &str, _: &str) -> Result<(), CryptoError> {
        self.refuse()
    }
}

/// A master key made from a fixed byte, for tests in this and other crates.
#[cfg(any(test, feature = "test-support"))]
pub struct TestMaster(Master);

#[cfg(any(test, feature = "test-support"))]
master_provider!(TestMaster);

#[cfg(any(test, feature = "test-support"))]
impl TestMaster {
    pub fn new(seed: u8) -> Self {
        Self(Master::new(DataKey::from_bytes([seed; KEY_LEN])))
    }
}

#[cfg(test)]
mod tests {
    use std::os::unix::fs::PermissionsExt;

    use super::*;

    fn key_file(dir: &Path, mode: u32) -> std::path::PathBuf {
        let path = dir.join("master.key");
        fs::write(&path, [9u8; KEY_LEN]).expect("write key file");
        fs::set_permissions(&path, fs::Permissions::from_mode(mode)).expect("set mode");
        path
    }

    fn round_trips(provider: &dyn MasterKeyProvider) {
        // Arrange
        let secret = [5u8; KEY_LEN];

        // Act
        let wrapped = provider.wrap(b"slot", &secret).expect("wrap");
        let unwrapped = provider.unwrap(b"slot", &wrapped).expect("unwrap");

        // Assert
        assert_eq!(unwrapped.as_slice(), secret);
        assert_ne!(wrapped.as_bytes(), secret);
    }

    fn rejects_a_flipped_bit(provider: &dyn MasterKeyProvider) {
        // Arrange
        let wrapped = provider.wrap(b"slot", &[5u8; KEY_LEN]).expect("wrap");
        let mut bytes = wrapped.as_bytes().to_vec();
        bytes[NONCE_LEN + 3] ^= 1;

        // Act
        let result = provider.unwrap(b"slot", &Wrapped::from_bytes(bytes));

        // Assert
        assert!(matches!(result, Err(CryptoError::Tampered)));
    }

    #[test]
    fn each_provider_wraps_and_unwraps_and_rejects_a_flipped_bit() {
        // Arrange
        let dir = tempfile::tempdir().expect("temp dir");
        let items: Arc<dyn KeychainItems> = Arc::new(MemoryKeychain::default());
        let file = FileMaster::open(&key_file(dir.path(), 0o600)).expect("file master");
        let keychain = KeychainMaster::open_or_create(&items, "svc", "acct").expect("keychain");
        let test = TestMaster::new(1);

        // Act and Assert
        for provider in [&file as &dyn MasterKeyProvider, &keychain, &test] {
            round_trips(provider);
            rejects_a_flipped_bit(provider);
        }
    }

    #[test]
    fn a_wrapped_secret_is_bound_to_its_aad() {
        // Arrange
        let master = TestMaster::new(2);
        let wrapped = master.wrap(b"key-a", &[1u8; KEY_LEN]).expect("wrap");

        // Act
        let result = master.unwrap(b"key-b", &wrapped);

        // Assert
        assert!(matches!(result, Err(CryptoError::Tampered)));
    }

    #[test]
    fn a_truncated_wrapped_blob_is_tampered_not_a_panic() {
        // Arrange
        let master = TestMaster::new(2);

        // Act
        let result = master.unwrap(b"", &Wrapped::from_bytes(vec![1, 2, 3]));

        // Assert
        assert!(matches!(result, Err(CryptoError::Tampered)));
    }

    #[test]
    fn master_key_ids_differ_between_keys_and_match_for_one_key() {
        // Arrange and Act
        let first = TestMaster::new(1);
        let again = TestMaster::new(1);
        let other = TestMaster::new(2);

        // Assert
        assert_eq!(first.master_key_id(), again.master_key_id());
        assert_ne!(first.master_key_id(), other.master_key_id());
        assert_eq!(first.master_key_id().len(), FINGERPRINT_CHARS);
    }

    #[test]
    fn file_master_refuses_a_key_file_open_to_others() {
        // Arrange
        let dir = tempfile::tempdir().expect("temp dir");
        let path = key_file(dir.path(), 0o644);

        // Act
        let result = FileMaster::open(&path);

        // Assert
        assert!(matches!(
            result,
            Err(CryptoError::KeyFileMode { mode: 0o644, .. })
        ));
    }

    #[test]
    fn file_master_does_not_make_a_missing_key_file() {
        // Arrange
        let dir = tempfile::tempdir().expect("temp dir");
        let path = dir.path().join("missing.key");

        // Act
        let result = FileMaster::open(&path);

        // Assert
        assert!(matches!(result, Err(CryptoError::KeyFileMissing { .. })));
        assert!(!path.exists());
    }

    #[test]
    fn file_master_refuses_a_key_file_of_the_wrong_length() {
        // Arrange
        let dir = tempfile::tempdir().expect("temp dir");
        let path = dir.path().join("short.key");
        fs::write(&path, [1u8; 5]).expect("write");
        fs::set_permissions(&path, fs::Permissions::from_mode(0o600)).expect("mode");

        // Act
        let result = FileMaster::open(&path);

        // Assert
        assert!(matches!(
            result,
            Err(CryptoError::KeyFileLength { found: 5, .. })
        ));
    }

    #[test]
    fn generate_writes_an_owner_only_key_and_never_replaces_one() {
        // Arrange
        let dir = tempfile::tempdir().expect("temp dir");
        let path = dir.path().join("new.key");

        // Act
        FileMaster::generate(&path).expect("generate");
        let first = fs::read(&path).expect("read");
        let again = FileMaster::generate(&path);
        let opened = FileMaster::open(&path);

        // Assert
        assert_eq!(first.len(), KEY_LEN);
        assert_eq!(
            fs::metadata(&path).unwrap().permissions().mode() & 0o777,
            0o600
        );
        assert!(again.is_err(), "an existing key must not be replaced");
        assert_eq!(fs::read(&path).unwrap(), first);
        assert!(opened.is_ok());
    }

    #[test]
    fn keychain_master_makes_a_key_once_and_reuses_it() {
        // Arrange
        let items: Arc<dyn KeychainItems> = Arc::new(MemoryKeychain::default());

        // Act
        let first = KeychainMaster::open_or_create(&items, "svc", "acct").expect("first");
        let second = KeychainMaster::open_or_create(&items, "svc", "acct").expect("second");

        // Assert
        assert_eq!(first.master_key_id(), second.master_key_id());
    }

    #[test]
    fn keychain_master_refuses_an_item_of_the_wrong_length() {
        // Arrange
        let memory = MemoryKeychain::default();
        memory.add("svc", "acct", &[1, 2, 3]).expect("write");
        let items: Arc<dyn KeychainItems> = Arc::new(memory);

        // Act
        let result = KeychainMaster::open_or_create(&items, "svc", "acct");

        // Assert
        assert!(matches!(result, Err(CryptoError::Keychain(_))));
    }

    /// A keychain whose first read sees nothing and whose item appears before
    /// the add, as when another process makes the key in between.
    struct RacedKeychain {
        inner: MemoryKeychain,
        reads: std::sync::atomic::AtomicUsize,
    }

    impl KeychainItems for RacedKeychain {
        fn read(
            &self,
            service: &str,
            account: &str,
        ) -> Result<Option<Zeroizing<Vec<u8>>>, CryptoError> {
            let seen = self.reads.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            if seen == 0 {
                self.inner.add(service, account, &[7u8; KEY_LEN])?;
                return Ok(None);
            }
            self.inner.read(service, account)
        }

        fn add(&self, service: &str, account: &str, secret: &[u8]) -> Result<(), CryptoError> {
            self.inner.add(service, account, secret)
        }

        fn remove(&self, service: &str, account: &str) -> Result<(), CryptoError> {
            self.inner.remove(service, account)
        }
    }

    #[test]
    fn a_locked_keychain_fails_at_once_without_a_retry_or_a_write() {
        // Arrange
        let locked = Arc::new(LockedKeychain::default());
        let items: Arc<dyn KeychainItems> = locked.clone();

        // Act
        let result = KeychainMaster::open_or_create(&items, "svc", "acct");

        // Assert
        assert!(matches!(result, Err(CryptoError::KeychainLocked)));
        assert_eq!(locked.calls(), 1, "one read, no retry, no write");
    }

    #[test]
    fn the_locked_keychain_message_names_the_fix() {
        // Act
        let message = CryptoError::KeychainLocked.to_string();

        // Assert
        assert!(message.contains("unlock"), "{message}");
        assert!(message.contains("security unlock-keychain"), "{message}");
    }

    #[test]
    fn adding_a_keychain_item_never_replaces_one() {
        // Arrange
        let items = MemoryKeychain::default();
        items
            .add("svc", "acct", &[1u8; KEY_LEN])
            .expect("first add");

        // Act
        let again = items.add("svc", "acct", &[2u8; KEY_LEN]);

        // Assert
        assert!(matches!(again, Err(CryptoError::KeychainItemExists)));
        let stored = items.read("svc", "acct").expect("read").expect("item");
        assert_eq!(stored.as_slice(), [1u8; KEY_LEN]);
    }

    #[test]
    fn a_key_made_by_another_process_in_between_is_used_not_replaced() {
        // Arrange
        let raced = Arc::new(RacedKeychain {
            inner: MemoryKeychain::default(),
            reads: std::sync::atomic::AtomicUsize::new(0),
        });
        let items: Arc<dyn KeychainItems> = raced.clone();

        // Act
        let master = KeychainMaster::open_or_create(&items, "svc", "acct").expect("open");

        // Assert
        let theirs = Master::new(DataKey::from_bytes([7u8; KEY_LEN]));
        assert_eq!(master.master_key_id(), theirs.id);
    }

    #[test]
    fn open_existing_does_not_make_a_missing_keychain_key() {
        // Arrange
        let memory = Arc::new(MemoryKeychain::default());
        let items: Arc<dyn KeychainItems> = memory.clone();

        // Act
        let result = KeychainMaster::open_existing(&items, "svc", "acct");

        // Assert
        assert!(matches!(result, Err(CryptoError::KeychainItemMissing)));
        assert!(memory.read("svc", "acct").expect("read").is_none());
    }

    #[test]
    fn a_crash_between_writing_and_publishing_leaves_no_key_file() {
        // Arrange
        let dir = tempfile::tempdir().expect("temp dir");
        let path = dir.path().join("new.key");

        // Act
        let crashed = FileMaster::generate_with(&path, |_staged| {
            Err(CryptoError::Io(std::io::Error::other("crash")))
        });

        // Assert
        assert!(crashed.is_err());
        assert!(!path.exists(), "no key file may exist at the final path");
    }

    #[test]
    fn a_failed_start_leaves_nothing_behind_and_the_next_start_makes_the_key() {
        // Arrange
        let dir = tempfile::tempdir().expect("temp dir");
        let path = dir.path().join("new.key");
        let _ = FileMaster::generate_with(&path, |_staged| {
            Err(CryptoError::Io(std::io::Error::other("crash")))
        });

        // Act
        let leftovers = fs::read_dir(dir.path()).expect("list").count();
        FileMaster::generate(&path).expect("generate after a failure");

        // Assert
        assert_eq!(leftovers, 0, "a staged copy must not stay behind");
        assert_eq!(fs::read(&path).expect("read").len(), KEY_LEN);
        assert!(FileMaster::open(&path).is_ok());
    }

    #[test]
    fn a_recovery_file_is_owner_only_refuses_to_replace_a_file_and_opens_the_same_master() {
        // Arrange
        let dir = tempfile::tempdir().expect("temp dir");
        let source = key_file(dir.path(), 0o600);
        let master = FileMaster::open(&source).expect("master");
        let recovery = dir.path().join("recovery.key");

        // Act
        write_recovery_file(&master, &recovery).expect("export");
        let again = write_recovery_file(&master, &recovery);
        let reopened = FileMaster::open(&recovery).expect("open the recovery copy");

        // Assert
        assert_eq!(
            fs::metadata(&recovery).unwrap().permissions().mode() & 0o777,
            0o600
        );
        assert!(matches!(again, Err(CryptoError::KeyFileExists { .. })));
        assert_eq!(reopened.master_key_id(), master.master_key_id());
        let wrapped = master.wrap(b"slot", &[3u8; KEY_LEN]).expect("wrap");
        let opened = reopened.unwrap(b"slot", &wrapped).expect("unwrap");
        assert_eq!(opened.as_slice(), [3u8; KEY_LEN]);
    }

    fn link_refused(kind: std::io::ErrorKind) -> impl FnOnce(&Path, &Path) -> std::io::Result<()> {
        move |_staged, _path| Err(std::io::Error::from(kind))
    }

    #[test]
    fn a_filesystem_that_refuses_hard_links_still_gets_an_owner_only_export() {
        // Arrange
        let dir = tempfile::tempdir().expect("temp dir");
        let path = dir.path().join("recovery.key");

        // Act
        publish_key_file_with(
            &path,
            &[7u8; KEY_LEN],
            |_staged| Ok(()),
            link_refused(std::io::ErrorKind::Unsupported),
        )
        .expect("publish");

        // Assert
        assert_eq!(fs::read(&path).unwrap(), [7u8; KEY_LEN]);
        assert_eq!(
            fs::metadata(&path).unwrap().permissions().mode() & 0o777,
            0o600
        );
        let names: Vec<_> = fs::read_dir(dir.path()).unwrap().collect();
        assert_eq!(names.len(), 1, "no staged copy may stay behind");
    }

    #[test]
    fn the_fallback_for_a_refused_link_never_replaces_a_file() {
        // Arrange
        let dir = tempfile::tempdir().expect("temp dir");
        let path = dir.path().join("recovery.key");
        fs::write(&path, b"old").unwrap();

        // Act
        let result = publish_key_file_with(
            &path,
            &[7u8; KEY_LEN],
            |_staged| Ok(()),
            link_refused(std::io::ErrorKind::Unsupported),
        );

        // Assert
        assert!(matches!(result, Err(CryptoError::KeyFileExists { .. })));
        assert_eq!(fs::read(&path).unwrap(), b"old");
    }

    #[test]
    fn the_fallback_for_a_refused_link_never_follows_a_symlink() {
        // Arrange
        let dir = tempfile::tempdir().expect("temp dir");
        let target = dir.path().join("elsewhere");
        let path = dir.path().join("recovery.key");
        std::os::unix::fs::symlink(&target, &path).unwrap();

        // Act
        let result = publish_key_file_with(
            &path,
            &[7u8; KEY_LEN],
            |_staged| Ok(()),
            link_refused(std::io::ErrorKind::Unsupported),
        );

        // Assert
        assert!(matches!(result, Err(CryptoError::KeyFileExists { .. })));
        assert!(
            !target.exists(),
            "the key must not be written through a link"
        );
    }

    #[test]
    fn a_link_that_fails_for_another_reason_is_an_error_with_no_fallback() {
        // Arrange
        let dir = tempfile::tempdir().expect("temp dir");
        let path = dir.path().join("recovery.key");

        // Act
        let result = publish_key_file_with(
            &path,
            &[7u8; KEY_LEN],
            |_staged| Ok(()),
            link_refused(std::io::ErrorKind::Interrupted),
        );

        // Assert
        assert!(matches!(result, Err(CryptoError::Io(_))));
        assert!(!path.exists());
    }

    /// The one check against the real login keychain. It is ignored so a plain
    /// test run never touches it; the keychain workflow runs it by hand.
    #[cfg(target_os = "macos")]
    #[test]
    #[ignore = "uses the real macOS login keychain; run by the keychain workflow"]
    fn the_system_keychain_stores_and_removes_an_item() {
        // Arrange
        let items = SystemKeychain;
        let service = format!("liam-test-{}", uuid::Uuid::now_v7());
        let cleanup = || items.remove(&service, "master").expect("remove");

        // Act
        let missing = items.read(&service, "master").expect("read missing");
        items.add(&service, "master", &[4u8; KEY_LEN]).expect("add");
        let stored = items.read(&service, "master").expect("read stored");
        let duplicate = items.add(&service, "master", &[5u8; KEY_LEN]);
        let kept = items.read(&service, "master").expect("read kept");
        cleanup();
        let gone = items.read(&service, "master").expect("read gone");

        // Assert
        assert!(missing.is_none());
        assert_eq!(stored.expect("stored").as_slice(), [4u8; KEY_LEN]);
        assert!(matches!(duplicate, Err(CryptoError::KeychainItemExists)));
        assert_eq!(kept.expect("kept").as_slice(), [4u8; KEY_LEN]);
        assert!(gone.is_none());
    }
}
