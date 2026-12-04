// SPDX-License-Identifier: Apache-2.0
//! A response cache for the model, kept in a file beside the database so a
//! snapshot restore or a rebuild neither reverts nor deletes it.
//!
//! Each line holds extracted user text, so the file is created readable by its
//! owner only, and nothing here logs a response or a prompt.

use std::collections::{HashMap, HashSet};
use std::fs::{self, OpenOptions};
use std::io::{self, Write};
use std::os::unix::fs::OpenOptionsExt;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, MutexGuard, PoisonError};

use serde::{Deserialize, Serialize};
use tracing::{debug, warn};

const FILE_SUFFIX: &str = ".extraction-cache.jsonl";
const TEMP_SUFFIX: &str = ".tmp";
const OWNER_ONLY: u32 = 0o600;
const LINE_END: u8 = b'\n';
/// Where the cache for the database at `database_path` lives.
pub fn cache_path(database_path: &Path) -> PathBuf {
    let mut name = database_path.as_os_str().to_owned();
    name.push(FILE_SUFFIX);
    PathBuf::from(name)
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct Entry {
    key: String,
    response: String,
    model_id: String,
    // Absent in no shipped file; the default only keeps an old line parseable.
    #[serde(default)]
    model_sha256: String,
    prompt_version: String,
    source_event_ids: Vec<String>,
    created_at: u64,
}

type RenameFn = fn(&Path, &Path) -> io::Result<()>;
type SyncDirFn = fn(&Path) -> io::Result<()>;

/// The file writes, swappable so tests can force their failures.
#[derive(Clone, Copy)]
struct FileOps {
    rename: RenameFn,
    sync_dir: SyncDirFn,
}

impl FileOps {
    const REAL: Self = Self {
        rename: rename_file,
        sync_dir: sync_parent_dir,
    };
}

struct State {
    entries: HashMap<String, Entry>,
}

pub struct CacheStore {
    path: PathBuf,
    state: Mutex<State>,
    ops: FileOps,
}

impl CacheStore {
    /// Loads the file at `path`, or starts empty when there is none.
    pub fn open(path: PathBuf) -> io::Result<Self> {
        Self::load(path, FileOps::REAL)
    }

    fn load(path: PathBuf, ops: FileOps) -> io::Result<Self> {
        let bytes = match fs::read(&path) {
            Ok(bytes) => bytes,
            Err(error) if error.kind() == io::ErrorKind::NotFound => Vec::new(),
            Err(error) => return Err(error),
        };
        let entries = parse_lines(&bytes);
        debug!(entries = entries.len(), "extraction cache loaded");
        Ok(Self {
            path,
            state: Mutex::new(State { entries }),
            ops,
        })
    }

    /// The keys of the entries that cite one of `event_ids`, sorted.
    pub fn keys_citing(&self, event_ids: &HashSet<String>) -> Vec<String> {
        let mut keys: Vec<String> = self
            .lock()
            .entries
            .values()
            .filter(|entry| cites(entry, event_ids))
            .map(|entry| entry.key.clone())
            .collect();
        keys.sort();
        keys
    }

    /// A store whose file replacement always fails, so a test can check that
    /// the original survives.
    #[cfg(test)]
    pub(crate) fn open_with_refused_rename(path: PathBuf) -> io::Result<Self> {
        let ops = FileOps {
            rename: |_, _| Err(io::Error::other("rename refused")),
            ..FileOps::REAL
        };
        Self::load(path, ops)
    }

    /// Drops every entry that cites one of `event_ids` and returns how many
    /// went.
    pub fn remove_by_event_ids(&self, event_ids: &HashSet<String>) -> io::Result<usize> {
        let mut state = self.lock();
        let before = state.entries.len();
        let kept: Vec<Entry> = state
            .entries
            .values()
            .filter(|entry| !cites(entry, event_ids))
            .cloned()
            .collect();
        let removed = before - kept.len();
        if removed > 0 {
            self.rewrite(&mut state, kept)?;
        }
        Ok(removed)
    }

    /// Replaces the file with `kept` through a temp file and a rename, so a
    /// crash leaves the old file or the new one, then syncs the directory so
    /// the rename itself survives a power cut.
    fn rewrite(&self, state: &mut State, mut kept: Vec<Entry>) -> io::Result<()> {
        kept.sort_by(|a, b| (a.created_at, &a.key).cmp(&(b.created_at, &b.key)));
        let mut bytes = Vec::new();
        for entry in &kept {
            serde_json::to_writer(&mut bytes, entry).map_err(io::Error::other)?;
            bytes.push(LINE_END);
        }
        let temp = temp_path(&self.path);
        let swapped =
            write_new_file(&temp, &bytes).and_then(|()| (self.ops.rename)(&temp, &self.path));
        if let Err(error) = swapped {
            let _ = fs::remove_file(&temp);
            return Err(error);
        }
        state.entries = kept
            .into_iter()
            .map(|entry| (entry.key.clone(), entry))
            .collect();
        (self.ops.sync_dir)(&self.path)
    }

    fn lock(&self) -> MutexGuard<'_, State> {
        // Each write replaces or extends the state whole, so a panic in
        // another holder cannot leave it half-written.
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

fn cites(entry: &Entry, event_ids: &HashSet<String>) -> bool {
    entry
        .source_event_ids
        .iter()
        .any(|id| event_ids.contains(id))
}

/// Later lines win. A blank, torn or corrupt line is skipped.
fn parse_lines(bytes: &[u8]) -> HashMap<String, Entry> {
    let mut entries = HashMap::new();
    for (number, line) in bytes.split(|byte| *byte == LINE_END).enumerate() {
        if line.is_empty() {
            continue;
        }
        match serde_json::from_slice::<Entry>(line) {
            Ok(entry) => {
                entries.insert(entry.key.clone(), entry);
            }
            Err(error) => warn!(line = number + 1, %error, "skipping an unreadable cache line"),
        }
    }
    entries
}

fn rename_file(from: &Path, to: &Path) -> io::Result<()> {
    fs::rename(from, to)
}

fn sync_parent_dir(path: &Path) -> io::Result<()> {
    let dir = path
        .parent()
        .filter(|dir| !dir.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    fs::File::open(dir)?.sync_all()
}

fn write_new_file(path: &Path, bytes: &[u8]) -> io::Result<()> {
    let mut file = OpenOptions::new()
        .create(true)
        .write(true)
        .truncate(true)
        .mode(OWNER_ONLY)
        .open(path)?;
    file.write_all(bytes)?;
    file.sync_all()
}

fn temp_path(path: &Path) -> PathBuf {
    let mut name = path.as_os_str().to_owned();
    name.push(TEMP_SUFFIX);
    PathBuf::from(name)
}

#[cfg(test)]
impl CacheStore {
    pub fn get(&self, key: &str) -> Option<String> {
        self.lock()
            .entries
            .get(key)
            .map(|entry| entry.response.clone())
    }
}

/// Writes entry lines straight to a cache file, the way an earlier run left them.
#[cfg(test)]
pub(crate) mod fixture {
    use super::*;

    const FIXTURE_MODEL_ID: &str = "model-a";
    const FIXTURE_MODEL_SHA256: &str = "sha-a";
    const FIXTURE_PROMPT_VERSION: &str = "prompt-1";

    pub(crate) fn entry_line(
        key: &str,
        response: &str,
        events: &[&str],
        created_at: u64,
    ) -> String {
        let entry = Entry {
            key: key.into(),
            response: response.into(),
            model_id: FIXTURE_MODEL_ID.into(),
            model_sha256: FIXTURE_MODEL_SHA256.into(),
            prompt_version: FIXTURE_PROMPT_VERSION.into(),
            source_event_ids: events.iter().map(|id| (*id).into()).collect(),
            created_at,
        };
        format!("{}\n", serde_json::to_string(&entry).unwrap())
    }

    /// Adds one entry line to the file at `path`, creating it owner-only.
    pub(crate) fn plant(path: &Path, key: &str, response: &str, events: &[&str]) {
        let mut file = OpenOptions::new()
            .create(true)
            .append(true)
            .mode(OWNER_ONLY)
            .open(path)
            .unwrap();
        file.write_all(entry_line(key, response, events, 1).as_bytes())
            .unwrap();
    }
}

#[cfg(test)]
mod tests {
    use std::os::unix::fs::PermissionsExt;

    use tempfile::TempDir;

    use super::fixture::{entry_line, plant};
    use super::*;

    fn cache_file(dir: &TempDir) -> PathBuf {
        cache_path(&dir.path().join("liam.db"))
    }

    fn store_at(path: &Path) -> CacheStore {
        CacheStore::open(path.to_path_buf()).unwrap()
    }

    fn ids(values: &[&str]) -> HashSet<String> {
        values.iter().map(|id| (*id).into()).collect()
    }

    #[test]
    fn an_empty_response_round_trips_and_an_absent_key_is_a_miss() {
        // Arrange
        let dir = TempDir::new().unwrap();
        let path = cache_file(&dir);
        plant(&path, "empty", "", &[]);
        // Act
        let store = store_at(&path);
        // Assert
        assert_eq!(store.get("empty"), Some(String::new()));
        assert_eq!(store.get("absent"), None);
    }

    #[test]
    fn the_later_of_two_duplicate_keys_wins() {
        // Arrange
        let dir = TempDir::new().unwrap();
        let path = cache_file(&dir);
        let lines = entry_line("k", "old", &[], 1) + &entry_line("k", "new", &[], 1);
        fs::write(&path, lines).unwrap();
        // Act
        let store = store_at(&path);
        // Assert
        assert_eq!(store.get("k"), Some("new".into()));
    }

    #[test]
    fn damaged_lines_are_skipped() {
        // Arrange
        let dir = TempDir::new().unwrap();
        let path = cache_file(&dir);
        let mut bytes = Vec::new();
        bytes.extend(entry_line("first", "a", &[], 1).bytes());
        bytes.extend(b"\n{not json}\n");
        bytes.extend(entry_line("last", "b", &[], 1).bytes());
        // The tail is cut inside the two-byte "é".
        let torn = entry_line("torn", "é", &[], 1);
        let cut = torn.find('é').unwrap() + 1;
        bytes.extend(&torn.as_bytes()[..cut]);
        fs::write(&path, bytes).unwrap();
        // Act
        let store = store_at(&path);
        // Assert
        let found: Vec<_> = ["first", "last", "torn"]
            .iter()
            .map(|key| store.get(key))
            .collect();
        assert_eq!(found, [Some("a".into()), Some("b".into()), None]);
    }

    #[test]
    fn a_file_with_only_a_torn_line_opens_empty() {
        // Arrange
        let dir = TempDir::new().unwrap();
        let path = cache_file(&dir);
        fs::write(&path, b"{\"key\":\"k\",\"resp").unwrap();
        // Act
        let store = store_at(&path);
        // Assert
        assert_eq!(store.get("k"), None);
    }

    #[test]
    fn a_missing_file_opens_empty() {
        // Arrange
        let dir = TempDir::new().unwrap();

        // Act
        let store = store_at(&cache_file(&dir));

        // Assert
        assert!(store.keys_citing(&ids(&["e1"])).is_empty());
    }

    #[test]
    fn keys_citing_lists_the_matching_keys_sorted() {
        // Arrange
        let dir = TempDir::new().unwrap();
        let path = cache_file(&dir);
        plant(&path, "b", "1", &["e1"]);
        plant(&path, "a", "2", &["e1", "e2"]);
        plant(&path, "c", "3", &["e3"]);
        // Act
        let keys = store_at(&path).keys_citing(&ids(&["e1"]));
        // Assert
        assert_eq!(keys, ["a", "b"]);
    }

    #[test]
    fn removing_by_event_id_drops_only_matching_entries() {
        // Arrange
        let dir = TempDir::new().unwrap();
        let path = cache_file(&dir);
        plant(&path, "a", "1", &["e1", "e2"]);
        plant(&path, "b", "2", &["e3"]);
        plant(&path, "c", "3", &["e2"]);
        let store = store_at(&path);
        // Act
        let removed = store.remove_by_event_ids(&ids(&["e2"])).unwrap();
        // Assert
        assert_eq!(removed, 2);
        assert_eq!(store.get("b"), Some("2".into()));
        let reopened = store_at(&path);
        assert_eq!((reopened.get("a"), reopened.get("c")), (None, None));
        assert_eq!(reopened.get("b"), Some("2".into()));
        assert!(!temp_path(&path).exists());
        let mode = fs::metadata(&path).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode, OWNER_ONLY);
    }

    #[test]
    fn a_failed_rename_keeps_the_original_file() {
        // Arrange
        let dir = TempDir::new().unwrap();
        let path = cache_file(&dir);
        plant(&path, "a", "1", &["e1"]);
        let store = CacheStore::open_with_refused_rename(path.clone()).unwrap();
        let before = fs::read(&path).unwrap();
        // Act
        let result = store.remove_by_event_ids(&ids(&["e1"]));
        // Assert
        assert!(result.is_err());
        assert_eq!(fs::read(&path).unwrap(), before);
        assert!(!temp_path(&path).exists());
        assert_eq!(store.get("a"), Some("1".into()));
        assert_eq!(store_at(&path).get("a"), Some("1".into()));
    }

    #[test]
    fn a_leftover_temp_file_is_not_read_as_the_cache() {
        // Arrange
        let dir = TempDir::new().unwrap();
        let path = cache_file(&dir);
        fs::write(&path, entry_line("real", "r", &[], 1)).unwrap();
        fs::write(temp_path(&path), entry_line("stray", "s", &[], 1)).unwrap();
        // Act
        let store = store_at(&path);
        // Assert
        assert_eq!(
            (store.get("real"), store.get("stray")),
            (Some("r".into()), None)
        );
    }

    #[test]
    fn the_directory_is_synced_after_the_rename() {
        // Arrange
        let dir = TempDir::new().unwrap();
        let path = cache_file(&dir);
        plant(&path, "a", "1", &["e1"]);
        let ops = FileOps {
            sync_dir: |_| Err(io::Error::other("dir sync refused")),
            ..FileOps::REAL
        };
        let store = CacheStore::load(path.clone(), ops).unwrap();
        // Act
        let result = store.remove_by_event_ids(&ids(&["e1"]));
        // Assert
        assert!(result.is_err());
        assert_eq!(store_at(&path).get("a"), None);
    }
}
