// SPDX-License-Identifier: Apache-2.0
//! Lineage stores that live in files beside the database: the extraction
//! response cache, the dedup filter file, the consolidation snapshots, and the
//! manifest and cooldown file that name lineages.

use std::collections::HashSet;
use std::ffi::OsString;
use std::fs::{self, OpenOptions};
use std::io::{self, Write};
use std::os::unix::ffi::OsStringExt;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use async_trait::async_trait;
use liam_store::{
    Backend, Error, Graph, LineageHits, LineageStore, LineageTarget, PurgeReport, Residual, Result,
};

use liam_daemon::config::{expand_tilde, DEFAULT_DATABASE_PATH};
use liam_daemon::consolidation::manifest::{manifest_path_for, RunManifest};
use liam_daemon::consolidation::run_dirs::{self, same_file, Owner, RunDirs};
use liam_daemon::consolidation::tier_history::{self, TierHistory};

use super::job::{job_file_path_for, JobStore};
use crate::extraction::cache::CacheStore;

const CACHE_STORE: &str = "extraction_cache";
const CACHE_ENTRY: &str = "cache_entry";
const FILTER_STORE: &str = "dedup_filter";
const FILTER_KIND: &str = "filter";
const SNAPSHOT_STORE: &str = "snapshots";
const SNAPSHOT_FILE: &str = "snapshot_file";
const SNAPSHOT_UNREADABLE: &str = "snapshot_unreadable";
const STATE_STORE: &str = "state_files";
const MANIFEST_ENTRY: &str = "manifest_tier_moved_lineages";
const COOLDOWN_ENTRY: &str = "tier_history_cooldown";
const ZERO_BLOCK: [u8; 8192] = [0; 8192];

pub(super) fn failed(store: &str, reason: impl std::fmt::Display) -> Error {
    Error::LineageStore {
        store: store.to_owned(),
        reason: reason.to_string(),
    }
}

pub(super) fn residual(store: &str, kind: &str, id: impl Into<String>) -> Residual {
    Residual {
        store: store.to_owned(),
        kind: kind.to_owned(),
        id: id.into(),
    }
}

pub(super) fn hits(kind: &str, count: usize) -> LineageHits {
    let mut found = LineageHits::default();
    if count > 0 {
        found.rows.insert(kind.to_owned(), count);
    }
    found
}

/// The response cache, minus the entries that cite a deleted event.
pub struct CacheStoreLineage {
    cache: Arc<CacheStore>,
}

impl CacheStoreLineage {
    pub fn new(cache: Arc<CacheStore>) -> Self {
        Self { cache }
    }

    fn citing(&self, target: &LineageTarget) -> Vec<String> {
        let events: HashSet<String> = target.event_ids.iter().cloned().collect();
        self.cache.keys_citing(&events)
    }
}

#[async_trait]
impl LineageStore for CacheStoreLineage {
    fn name(&self) -> &str {
        CACHE_STORE
    }

    async fn find(&self, target: &LineageTarget) -> Result<LineageHits> {
        Ok(hits(CACHE_ENTRY, self.citing(target).len()))
    }

    async fn purge(&self, target: &LineageTarget) -> Result<PurgeReport> {
        let events: HashSet<String> = target.event_ids.iter().cloned().collect();
        let removed = self
            .cache
            .remove_by_event_ids(&events)
            .map_err(|error| failed(CACHE_STORE, error))?;
        Ok(PurgeReport { removed })
    }

    async fn verify(&self, target: &LineageTarget) -> Result<Vec<Residual>> {
        Ok(self
            .citing(target)
            .into_iter()
            .map(|key| residual(CACHE_STORE, CACHE_ENTRY, key))
            .collect())
    }
}

/// The dedup filter, rebuilt from the database once a purge has emptied it of
/// the deleted hashes, and its file when there is one. Add it after the
/// database store.
pub struct BloomLineage<'a, B: Backend> {
    graph: &'a Graph<B>,
    filter_file: Option<PathBuf>,
}

impl<'a, B: Backend> BloomLineage<'a, B> {
    pub fn new(graph: &'a Graph<B>, filter_file: Option<PathBuf>) -> Self {
        Self { graph, filter_file }
    }

    async fn is_current(&self) -> Result<bool> {
        if !self.graph.dedup_filter_matches_index().await? {
            return Ok(false);
        }
        match &self.filter_file {
            Some(path) => self.graph.dedup_filter_file_matches_index(path).await,
            None => Ok(true),
        }
    }
}

#[async_trait]
impl<B: Backend> LineageStore for BloomLineage<'_, B> {
    fn name(&self) -> &str {
        FILTER_STORE
    }

    async fn find(&self, _target: &LineageTarget) -> Result<LineageHits> {
        Ok(hits(FILTER_KIND, usize::from(!self.is_current().await?)))
    }

    async fn purge(&self, _target: &LineageTarget) -> Result<PurgeReport> {
        if self.is_current().await? {
            return Ok(PurgeReport::default());
        }
        self.graph
            .rebuild_dedup_filter(self.filter_file.as_deref())
            .await?;
        Ok(PurgeReport { removed: 1 })
    }

    async fn verify(&self, _target: &LineageTarget) -> Result<Vec<Residual>> {
        if self.is_current().await? {
            return Ok(Vec::new());
        }
        Ok(vec![residual(FILTER_STORE, FILTER_KIND, FILTER_KIND)])
    }
}

/// What the name of every folder `liam upgrade` keeps a store copy in starts
/// with: before an upgrade, and after one that failed. Each holds a database
/// copy, a log copy and the key registry of that moment, whose keys would open
/// rows a delete shredded.
const UPGRADE_COPY_PREFIXES: [&str; 2] = ["upgrade-snapshot", "upgrade-failed"];
/// The file in an upgrade's store copy that holds the path of the database it
/// was taken of, as raw bytes. Copies made by 0.2.0 or earlier have none.
const DATABASE_RECORD: &str = "database-path";

/// Whose store an upgrade's copy was taken of.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CopySource {
    ThisDatabase,
    /// Another database, which is still there.
    AnotherDatabase,
    Unknown,
}

/// The store copies upgrades left in `state_dir`, as seen by a delete from
/// `database`.
struct UpgradeCopies {
    state_dir: PathBuf,
    database: PathBuf,
}

impl UpgradeCopies {
    fn taken_of(&self, source: CopySource) -> io::Result<Vec<PathBuf>> {
        let mut dirs = Vec::new();
        for entry in fs::read_dir(&self.state_dir)? {
            let entry = entry?;
            let name = entry.file_name();
            let name = name.to_string_lossy();
            let is_copy = UPGRADE_COPY_PREFIXES
                .iter()
                .any(|prefix| name.starts_with(prefix));
            if is_copy && entry.file_type()?.is_dir() && self.source_of(&entry.path())? == source {
                dirs.push(entry.path());
            }
        }
        dirs.sort();
        Ok(dirs)
    }

    fn source_of(&self, copy: &Path) -> io::Result<CopySource> {
        let recorded = match fs::read(copy.join(DATABASE_RECORD)) {
            Ok(bytes) => PathBuf::from(OsString::from_vec(bytes)),
            Err(error) if error.kind() == io::ErrorKind::NotFound => {
                return Ok(if self.is_default_database() {
                    CopySource::ThisDatabase
                } else {
                    CopySource::Unknown
                });
            }
            Err(error) => return Err(error),
        };
        // A relative path names a different file from each working directory, so
        // it says nothing about whose copy this is, even when the text matches.
        if recorded.is_relative() {
            return Ok(CopySource::Unknown);
        }
        Ok(if same_file(&recorded, &self.database) {
            CopySource::ThisDatabase
        } else if recorded.exists() {
            CopySource::AnotherDatabase
        } else {
            // The database may have been moved here since the copy was made.
            CopySource::Unknown
        })
    }

    fn is_default_database(&self) -> bool {
        self.state_dir.parent().is_some_and(|home| {
            let default = expand_tilde(DEFAULT_DATABASE_PATH, &home.to_string_lossy());
            same_file(Path::new(&default), &self.database)
        })
    }
}

fn kept_copy_notice(copy: &Path) -> String {
    format!(
        "{} may hold a copy of the deleted data and was kept, because it is not known which \
         database it was taken of; if it was this one, delete the folder yourself",
        copy.display()
    )
}

/// Snapshots of the database: the consolidation runs' and the ones an upgrade
/// kept. Every one predates a delete, which runs with the daemon stopped, so a
/// delete zeroes and unlinks all that are known to be this database's.
pub struct SnapshotLineage {
    dir: PathBuf,
    database: PathBuf,
    /// `None` to leave out the copies upgrades made.
    upgrades: Option<UpgradeCopies>,
}

impl SnapshotLineage {
    pub fn new(dir: PathBuf, database: &Path) -> Self {
        Self {
            dir,
            database: database.to_path_buf(),
            upgrades: None,
        }
    }

    /// Also covers the copies of `database` an upgrade left in `state_dir`.
    pub fn with_upgrades_in(mut self, state_dir: &Path) -> Self {
        self.upgrades = Some(UpgradeCopies {
            state_dir: state_dir.to_path_buf(),
            database: self.database.clone(),
        });
        self
    }

    fn upgrade_dirs(&self, source: CopySource) -> Result<Vec<PathBuf>> {
        self.upgrades
            .as_ref()
            .map_or_else(|| Ok(Vec::new()), |upgrades| upgrades.taken_of(source))
            .map_err(|error| failed(SNAPSHOT_STORE, error))
    }

    fn run_dirs(&self, owner: Owner) -> Result<Vec<PathBuf>> {
        let manifest = RunManifest::load(&manifest_path_for(&self.database))
            .map_err(|error| failed(SNAPSHOT_STORE, error))?;
        RunDirs::new(&self.dir, &self.database, manifest.map(|run| run.run_id))
            .owned_by(owner)
            .map_err(|error| failed(SNAPSHOT_STORE, error))
    }

    fn files(&self) -> Result<Vec<PathBuf>> {
        let mut found = Vec::new();
        for dir in self.upgrade_dirs(CopySource::ThisDatabase)? {
            collect_files(&dir, &mut found).map_err(|error| failed(SNAPSHOT_STORE, error))?;
        }
        for dir in self.run_dirs(Owner::ThisDatabase)? {
            let files =
                run_dirs::snapshot_files(&dir).map_err(|error| failed(SNAPSHOT_STORE, error))?;
            found.extend(files);
        }
        found.sort();
        found.dedup();
        Ok(found)
    }

    fn relative(&self, file: &Path) -> String {
        let state_dir = self.upgrades.as_ref().map(|upgrades| &upgrades.state_dir);
        file.strip_prefix(&self.dir)
            .or_else(|_| file.strip_prefix(state_dir.unwrap_or(&self.dir)))
            .unwrap_or(file)
            .display()
            .to_string()
    }

    /// Removes `files` and returns how many went. One that stays is logged.
    fn remove(&self, files: &[PathBuf]) -> usize {
        let mut removed = 0;
        for file in files {
            match zero_and_unlink(file) {
                Ok(()) => removed += 1,
                Err(error) => tracing::warn!(
                    file = %self.relative(file),
                    %error,
                    "a snapshot could not be removed, verify will report it"
                ),
            }
        }
        removed
    }

    /// Says in the log and in job `job_id`, which the command prints, which
    /// copies stay because nothing tells whose they are.
    fn report_kept_copies(&self, job_id: &str) -> Result<()> {
        let mut kept = self.upgrade_dirs(CopySource::Unknown)?;
        kept.extend(self.run_dirs(Owner::Unknown)?);
        if kept.is_empty() {
            return Ok(());
        }
        let notices: Vec<String> = kept.iter().map(|copy| kept_copy_notice(copy)).collect();
        for notice in &notices {
            tracing::warn!("{notice}");
        }
        JobStore::new(job_file_path_for(&self.database))
            .add_notices(job_id, &notices)
            .map_err(|error| failed(SNAPSHOT_STORE, error))
    }
}

fn collect_files(dir: &Path, found: &mut Vec<PathBuf>) -> io::Result<()> {
    let entries = match fs::read_dir(dir) {
        Ok(entries) => entries,
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(()),
        Err(error) => return Err(error),
    };
    for entry in entries {
        let entry = entry?;
        // A link is never followed: its target may lie outside the directory.
        let kind = entry.file_type()?;
        if kind.is_dir() {
            collect_files(&entry.path(), found)?;
        } else if kind.is_file() {
            found.push(entry.path());
        }
    }
    Ok(())
}

/// Overwrites the file with zeros, syncs it, and unlinks it, so its bytes are
/// not left in a block the file system hands back.
fn zero_and_unlink(path: &Path) -> io::Result<()> {
    let length = fs::metadata(path)?.len();
    let mut file = OpenOptions::new().write(true).open(path)?;
    let mut left = length;
    while left > 0 {
        let block = left.min(ZERO_BLOCK.len() as u64) as usize;
        file.write_all(&ZERO_BLOCK[..block])?;
        left -= block as u64;
    }
    file.sync_all()?;
    fs::remove_file(path)
}

fn remove_empty_dirs(dir: &Path) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if entry.file_type().is_ok_and(|kind| kind.is_dir()) {
            remove_empty_dirs(&path);
            // Fails while the directory still holds a file, which is the point.
            let _ = fs::remove_dir(&path);
        }
    }
}

#[async_trait]
impl LineageStore for SnapshotLineage {
    fn name(&self) -> &str {
        SNAPSHOT_STORE
    }

    async fn find(&self, _target: &LineageTarget) -> Result<LineageHits> {
        Ok(hits(SNAPSHOT_FILE, self.files()?.len()))
    }

    async fn purge(&self, target: &LineageTarget) -> Result<PurgeReport> {
        self.report_kept_copies(&target.job_id)?;
        let copies = self.upgrade_dirs(CopySource::ThisDatabase)?;
        // A copy's record goes last: without it, a purge that stopped halfway
        // could not tell that the rest of the copy is this database's.
        let (records, files): (Vec<_>, Vec<_>) = self.files()?.into_iter().partition(|file| {
            copies
                .iter()
                .any(|copy| *file == copy.join(DATABASE_RECORD))
        });
        // Listed first: an emptied folder of an earlier version no longer shows
        // that it was a run's.
        let runs = self.run_dirs(Owner::ThisDatabase)?;
        let mut removed = self.remove(&files);
        for run in &runs {
            run_dirs::release(run).map_err(|error| failed(SNAPSHOT_STORE, error))?;
        }
        for copy in &copies {
            remove_empty_dirs(copy);
        }
        for record in records {
            let copy = record.parent().unwrap_or(&record);
            let left = fs::read_dir(copy).map_err(|error| failed(SNAPSHOT_STORE, error))?;
            if left.count() == 1 {
                removed += self.remove(std::slice::from_ref(&record));
            }
        }
        for copy in &copies {
            // Fails while the directory still holds a file, which is the point.
            let _ = fs::remove_dir(copy);
        }
        Ok(PurgeReport { removed })
    }

    async fn verify(&self, _target: &LineageTarget) -> Result<Vec<Residual>> {
        Ok(self
            .files()?
            .iter()
            .map(|file| {
                let kind = match fs::File::open(file) {
                    Ok(_) => SNAPSHOT_FILE,
                    Err(_) => SNAPSHOT_UNREADABLE,
                };
                residual(SNAPSHOT_STORE, kind, self.relative(file))
            })
            .collect())
    }
}

/// The last run's manifest and the cooldown file, both of which name lineages
/// and so carry subject text. Takes the lineage keys from the resolved target.
pub struct StateFileLineage {
    manifest: PathBuf,
    history: PathBuf,
}

impl StateFileLineage {
    pub fn new(manifest: PathBuf, history: PathBuf) -> Self {
        Self { manifest, history }
    }

    fn read(&self) -> Result<(Option<RunManifest>, TierHistory)> {
        let manifest = RunManifest::load(&self.manifest).map_err(|e| failed(STATE_STORE, e))?;
        let history = tier_history::load(&self.history).map_err(|e| failed(STATE_STORE, e))?;
        Ok((manifest, history))
    }
}

fn named(keys: &[String], key: &str) -> bool {
    keys.iter().any(|named| named == key)
}

#[async_trait]
impl LineageStore for StateFileLineage {
    fn name(&self) -> &str {
        STATE_STORE
    }

    async fn find(&self, target: &LineageTarget) -> Result<LineageHits> {
        let (manifest, history) = self.read()?;
        let in_manifest = manifest.map_or(0, |manifest| {
            let moved = &manifest.tier_moved_lineages;
            moved
                .iter()
                .filter(|key| named(&target.lineage_keys, key))
                .count()
        });
        let cooling = history
            .cooldown
            .iter()
            .filter(|entry| named(&target.lineage_keys, &entry.lineage_key))
            .count();
        let mut found = hits(MANIFEST_ENTRY, in_manifest);
        found.rows.extend(hits(COOLDOWN_ENTRY, cooling).rows);
        Ok(found)
    }

    async fn purge(&self, target: &LineageTarget) -> Result<PurgeReport> {
        let (manifest, mut history) = self.read()?;
        let mut removed = 0;
        if let Some(mut manifest) = manifest {
            let before = manifest.tier_moved_lineages.len();
            manifest
                .tier_moved_lineages
                .retain(|key| !named(&target.lineage_keys, key));
            let dropped = before - manifest.tier_moved_lineages.len();
            if dropped > 0 {
                manifest
                    .save(&self.manifest)
                    .map_err(|e| failed(STATE_STORE, e))?;
                removed += dropped;
            }
        }
        let before = history.cooldown.len();
        history
            .cooldown
            .retain(|entry| !named(&target.lineage_keys, &entry.lineage_key));
        let dropped = before - history.cooldown.len();
        if dropped > 0 {
            tier_history::save(&self.history, &history).map_err(|e| failed(STATE_STORE, e))?;
            removed += dropped;
        }
        Ok(PurgeReport { removed })
    }

    async fn verify(&self, target: &LineageTarget) -> Result<Vec<Residual>> {
        let (manifest, history) = self.read()?;
        let mut left = Vec::new();
        if let Some(manifest) = manifest {
            for (index, key) in manifest.tier_moved_lineages.iter().enumerate() {
                if named(&target.lineage_keys, key) {
                    left.push(residual(STATE_STORE, MANIFEST_ENTRY, index.to_string()));
                }
            }
        }
        for (index, entry) in history.cooldown.iter().enumerate() {
            if named(&target.lineage_keys, &entry.lineage_key) {
                left.push(residual(STATE_STORE, COOLDOWN_ENTRY, index.to_string()));
            }
        }
        Ok(left)
    }
}

#[cfg(test)]
mod tests {
    use std::os::unix::ffi::OsStrExt;
    use std::os::unix::fs::PermissionsExt;

    use liam_daemon::consolidation::manifest::RunManifest;
    use liam_daemon::embedder_fingerprint::EmbedderFingerprint;
    use liam_store::Millis;
    use tempfile::TempDir;

    use super::*;
    use crate::deletion::job::DeleteJob;
    use crate::deletion::target::DeleteTarget;
    use crate::deletion::test_support::sealed_subjects;
    use crate::extraction::cache::cache_path;
    use crate::extraction::cache::fixture::plant;

    const OWNER_ONLY: u32 = 0o600;
    const RUN_1: &str = "01ARZ3NDEKTSV4RRFFQ69G5FA1";
    const RUN_2: &str = "01ARZ3NDEKTSV4RRFFQ69G5FA2";
    const SNAPSHOT_DB: &str = "01ARZ3NDEKTSV4RRFFQ69G5FAV.db";
    const SNAPSHOT_META: &str = "01ARZ3NDEKTSV4RRFFQ69G5FAV.json";

    /// A run folder under `dir` as a run of `database` leaves it.
    fn run_folder(dir: &Path, name: &str, database: &Path) -> PathBuf {
        let run = dir.join(name);
        run_dirs::claim(&run, database).unwrap();
        fs::write(run.join(SNAPSHOT_DB), b"text").unwrap();
        run
    }

    fn target(events: &[&str], lineages: &[&str]) -> LineageTarget {
        LineageTarget {
            job_id: "job".into(),
            event_ids: events.iter().map(|id| (*id).into()).collect(),
            lineage_keys: lineages.iter().map(|key| (*key).into()).collect(),
            ..LineageTarget::default()
        }
    }

    #[tokio::test]
    async fn the_cache_purge_removes_exactly_the_entries_that_cite_a_deleted_event() {
        // Arrange
        let dir = TempDir::new().unwrap();
        let path = cache_path(&dir.path().join("liam.db"));
        plant(&path, "a", "{}", &["e1", "e2"]);
        plant(&path, "b", "{}", &["e3"]);
        plant(&path, "c", "{}", &["e2"]);
        let cache = Arc::new(CacheStore::open(path.clone()).unwrap());
        let store = CacheStoreLineage::new(Arc::clone(&cache));
        let doomed = target(&["e2"], &[]);

        // Act
        let found = store.find(&doomed).await.unwrap();
        let report = store.purge(&doomed).await.unwrap();
        let again = store.purge(&doomed).await.unwrap();

        // Assert
        assert_eq!(found.total(), 2);
        assert_eq!((report.removed, again.removed), (2, 0));
        assert!(store.verify(&doomed).await.unwrap().is_empty());
        assert_eq!(cache.get("b"), Some("{}".into()));
        let mode = fs::metadata(&path).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode, OWNER_ONLY);
    }

    #[tokio::test]
    async fn a_failed_cache_rewrite_keeps_the_file_and_verify_still_reports_the_entries() {
        // Arrange
        let dir = TempDir::new().unwrap();
        let path = cache_path(&dir.path().join("liam.db"));
        plant(&path, "a", "{}", &["e1"]);
        let cache = Arc::new(CacheStore::open_with_refused_rename(path.clone()).unwrap());
        let before = fs::read(&path).unwrap();
        let store = CacheStoreLineage::new(cache);
        let doomed = target(&["e1"], &[]);

        // Act
        let result = store.purge(&doomed).await;

        // Assert
        assert!(
            matches!(result, Err(Error::LineageStore { .. })),
            "{result:?}"
        );
        assert_eq!(fs::read(&path).unwrap(), before);
        let left = store.verify(&doomed).await.unwrap();
        assert_eq!(left, vec![residual(CACHE_STORE, CACHE_ENTRY, "a")]);
    }

    #[tokio::test]
    async fn a_snapshot_is_zeroed_and_unlinked_and_an_unreadable_one_is_reported() {
        // Arrange
        let dir = TempDir::new().unwrap();
        let database = dir.path().join("liam.db");
        let run = run_folder(dir.path(), RUN_1, &database);
        fs::write(run.join(SNAPSHOT_DB), vec![7u8; 20_000]).unwrap();
        fs::write(run.join(SNAPSHOT_META), b"{}").unwrap();
        let locked = run_folder(dir.path(), RUN_2, &database).join(SNAPSHOT_DB);
        fs::set_permissions(&locked, fs::Permissions::from_mode(0o000)).unwrap();
        let store = SnapshotLineage::new(dir.path().to_path_buf(), &database);

        // Act
        let found = store.find(&target(&[], &[])).await.unwrap();
        let report = store.purge(&target(&[], &[])).await.unwrap();
        let left = store.verify(&target(&[], &[])).await.unwrap();

        // Assert
        assert_eq!(found.total(), 3);
        assert_eq!(report.removed, 2);
        assert!(!run.exists(), "the emptied run directory goes too");
        assert_eq!(
            left,
            vec![residual(
                SNAPSHOT_STORE,
                SNAPSHOT_UNREADABLE,
                format!("{RUN_2}/{SNAPSHOT_DB}")
            )]
        );
    }

    #[tokio::test]
    async fn the_run_folder_of_another_database_survives_a_delete() {
        // Arrange
        let dir = TempDir::new().unwrap();
        let other = dir.path().join("other.db");
        fs::write(&other, b"live").unwrap();
        let run = run_folder(dir.path(), RUN_1, &other);
        let store = SnapshotLineage::new(dir.path().to_path_buf(), &dir.path().join("liam.db"));

        // Act
        let report = store.purge(&target(&[], &[])).await.unwrap();

        // Assert
        assert_eq!(report.removed, 0);
        assert_eq!(fs::read(run.join(SNAPSHOT_DB)).unwrap(), b"text");
    }

    #[tokio::test]
    async fn a_file_added_to_a_run_folder_survives_a_delete() {
        // Arrange
        let dir = TempDir::new().unwrap();
        let database = dir.path().join("liam.db");
        let run = run_folder(dir.path(), RUN_1, &database);
        fs::write(run.join("notes.txt"), b"mine").unwrap();
        let store = SnapshotLineage::new(dir.path().to_path_buf(), &database);

        // Act
        let report = store.purge(&target(&[], &[])).await.unwrap();

        // Assert
        assert_eq!(report.removed, 1);
        assert_eq!(fs::read(run.join("notes.txt")).unwrap(), b"mine");
        assert!(!run.join(SNAPSHOT_DB).exists());
    }

    #[tokio::test]
    async fn an_earlier_versions_run_folder_goes_only_from_the_default_directory() {
        for (name, expected) in [("liam.snapshots", 1), ("shared", 0)] {
            // Arrange
            let dir = TempDir::new().unwrap();
            let database = dir.path().join("liam.db");
            let run = dir.path().join(name).join(RUN_1);
            fs::create_dir_all(&run).unwrap();
            fs::write(run.join(SNAPSHOT_DB), b"text").unwrap();
            let store = SnapshotLineage::new(dir.path().join(name), &database);
            let jobs = JobStore::new(job_file_path_for(&database));
            let subject = DeleteTarget::Subject {
                subject: "alice".into(),
                scope: None,
                include_children: false,
            };
            jobs.save(&DeleteJob::new("job".into(), subject, 0, 1))
                .unwrap();

            // Act
            let report = store.purge(&target(&[], &[])).await.unwrap();
            let unknown = store.run_dirs(Owner::Unknown).unwrap();

            // Assert
            assert_eq!(report.removed, expected, "{name}");
            assert_eq!(unknown.len(), 1 - expected, "{name}");
            let notices = jobs.get("job").unwrap().unwrap().notices;
            assert_eq!(notices.len(), 1 - expected, "{name}");
        }
    }

    #[tokio::test]
    async fn the_store_copies_an_upgrade_left_go_whole_and_nothing_beside_them_does() {
        // Arrange
        let state = TempDir::new().unwrap();
        let database = state.path().join("liam.db");
        let kept = state.path().join("upgrade-snapshot-kept-1");
        let current = state.path().join("upgrade-snapshot");
        for dir in [&kept, &current] {
            fs::create_dir_all(dir.join("log")).unwrap();
            fs::write(dir.join("snapshot.db"), b"text").unwrap();
            fs::write(dir.join("log/keys.registry"), b"keys").unwrap();
            fs::write(dir.join(DATABASE_RECORD), database.as_os_str().as_bytes()).unwrap();
        }
        fs::write(&database, b"live").unwrap();
        let none = SnapshotLineage::new(state.path().join("snapshots"), &database);
        let store = SnapshotLineage::new(state.path().join("snapshots"), &database)
            .with_upgrades_in(state.path());

        // Act
        let without = none.find(&target(&[], &[])).await.unwrap();
        let found = store.find(&target(&[], &[])).await.unwrap();
        let report = store.purge(&target(&[], &[])).await.unwrap();

        // Assert
        assert_eq!((without.total(), found.total(), report.removed), (0, 6, 6));
        assert!(!kept.exists() && !current.exists());
        assert!(state.path().join("liam.db").exists());
        assert!(store.verify(&target(&[], &[])).await.unwrap().is_empty());
    }

    #[tokio::test]
    async fn a_copy_recorded_under_a_relative_path_is_kept_whatever_the_current_path_is() {
        // Arrange
        let state = TempDir::new().unwrap();
        let relative = Path::new("data/liam.db");
        let absolute = state.path().join("liam.db");
        let copy = state.path().join("upgrade-snapshot");
        fs::create_dir(&copy).unwrap();
        fs::write(copy.join("snapshot.db"), b"text").unwrap();
        fs::write(copy.join(DATABASE_RECORD), relative.as_os_str().as_bytes()).unwrap();

        for database in [relative, absolute.as_path()] {
            let store = SnapshotLineage::new(state.path().join("snapshots"), database)
                .with_upgrades_in(state.path());

            // Act
            let found = store.find(&target(&[], &[])).await.unwrap();
            let unknown = store.upgrade_dirs(CopySource::Unknown).unwrap();

            // Assert
            assert_eq!(found.total(), 0, "{database:?}");
            assert_eq!(unknown, vec![copy.clone()], "{database:?}");
        }
    }

    #[tokio::test]
    async fn a_copy_that_could_not_be_removed_whole_keeps_its_record_and_is_still_reported() {
        // Arrange
        let state = TempDir::new().unwrap();
        let database = state.path().join("liam.db");
        let copy = state.path().join("upgrade-snapshot");
        fs::create_dir(&copy).unwrap();
        fs::write(copy.join(DATABASE_RECORD), database.as_os_str().as_bytes()).unwrap();
        let locked = copy.join("snapshot.db");
        fs::write(&locked, b"text").unwrap();
        fs::set_permissions(&locked, fs::Permissions::from_mode(0o000)).unwrap();
        let store = SnapshotLineage::new(state.path().join("snapshots"), &database)
            .with_upgrades_in(state.path());

        // Act
        let report = store.purge(&target(&[], &[])).await.unwrap();

        // Assert
        assert_eq!(report.removed, 0);
        assert_eq!(store.verify(&target(&[], &[])).await.unwrap().len(), 2);
    }

    #[tokio::test]
    async fn a_link_out_of_the_snapshot_directory_is_not_followed() {
        // Arrange
        let outside = TempDir::new().unwrap();
        fs::write(outside.path().join("keep.txt"), b"keep").unwrap();
        let dir = TempDir::new().unwrap();
        std::os::unix::fs::symlink(outside.path(), dir.path().join("link")).unwrap();
        std::os::unix::fs::symlink(
            outside.path().join("keep.txt"),
            dir.path().join("file-link"),
        )
        .unwrap();
        let store = SnapshotLineage::new(dir.path().to_path_buf(), &dir.path().join("liam.db"));

        // Act
        let report = store.purge(&target(&[], &[])).await.unwrap();

        // Assert
        assert_eq!(report.removed, 0);
        assert_eq!(fs::read(outside.path().join("keep.txt")).unwrap(), b"keep");
    }

    #[tokio::test]
    async fn files_the_daemon_did_not_write_survive_a_delete() {
        // Arrange
        let dir = TempDir::new().unwrap();
        let loose = dir.path().join("notes.txt");
        let project = dir.path().join("project").join("data.db");
        fs::create_dir_all(project.parent().unwrap()).unwrap();
        fs::write(&loose, b"mine").unwrap();
        fs::write(&project, b"mine").unwrap();
        let store = SnapshotLineage::new(dir.path().to_path_buf(), &dir.path().join("liam.db"));

        // Act
        let report = store.purge(&target(&[], &[])).await.unwrap();

        // Assert
        assert_eq!(report.removed, 0);
        assert_eq!(fs::read(&loose).unwrap(), b"mine");
        assert_eq!(fs::read(&project).unwrap(), b"mine");
    }

    #[tokio::test]
    async fn a_snapshot_directory_that_does_not_exist_holds_nothing() {
        // Arrange
        let dir = TempDir::new().unwrap();
        let store = SnapshotLineage::new(dir.path().join("none"), &dir.path().join("liam.db"));

        // Act
        let report = store.purge(&target(&[], &[])).await.unwrap();

        // Assert
        assert_eq!(report.removed, 0);
        assert!(store.verify(&target(&[], &[])).await.unwrap().is_empty());
    }

    fn manifest_naming(lineages: &[&str]) -> RunManifest {
        let embedder = EmbedderFingerprint {
            provider: "mock".into(),
            model: "mock-model".into(),
            dims: 8,
            prompt_scheme: 1,
        };
        let mut manifest = RunManifest::new("run".into(), 1, embedder, Millis(1));
        manifest.tier_moved_lineages = lineages.iter().map(|key| (*key).into()).collect();
        manifest
    }

    #[tokio::test]
    async fn the_manifest_and_the_cooldown_file_are_rewritten_without_a_deleted_lineage() {
        // Arrange
        let dir = TempDir::new().unwrap();
        let manifest_path = dir.path().join("liam.db.consolidation.json");
        let history_path = dir.path().join("liam.db.tier-history.json");
        manifest_naming(&["e:alice", "e:bob"])
            .save(&manifest_path)
            .unwrap();
        let mut history = TierHistory::default();
        history.after_rollback(&["e:alice".to_owned(), "e:bob".to_owned()], 3);
        tier_history::save(&history_path, &history).unwrap();
        let store = StateFileLineage::new(manifest_path.clone(), history_path.clone());
        let doomed = target(&[], &["e:alice"]);

        // Act
        let found = store.find(&doomed).await.unwrap();
        let before = store.verify(&doomed).await.unwrap();
        let report = store.purge(&doomed).await.unwrap();
        let again = store.purge(&doomed).await.unwrap();

        // Assert
        assert_eq!(found.total(), 2);
        assert_eq!(before.len(), 2);
        assert_eq!((report.removed, again.removed), (2, 0));
        assert!(store.verify(&doomed).await.unwrap().is_empty());
        let manifest = RunManifest::load(&manifest_path).unwrap().unwrap();
        assert_eq!(manifest.tier_moved_lineages, vec!["e:bob".to_owned()]);
        let history = tier_history::load(&history_path).unwrap();
        assert_eq!(history.cooldown.len(), 1);
        assert_eq!(history.cooldown[0].lineage_key, "e:bob");
    }

    #[tokio::test]
    async fn absent_state_files_hold_nothing() {
        // Arrange
        let dir = TempDir::new().unwrap();
        let store = StateFileLineage::new(dir.path().join("m.json"), dir.path().join("h.json"));

        // Act
        let report = store.purge(&target(&[], &["e:alice"])).await.unwrap();

        // Assert
        assert_eq!(report.removed, 0);
    }

    #[tokio::test]
    async fn the_dedup_filter_is_rebuilt_once_the_database_purge_has_emptied_the_index() {
        // Arrange
        let dir = TempDir::new().unwrap();
        let subjects = sealed_subjects(dir.path()).await;
        let filter_file = dir.path().join("dedup.filter");
        let store = Arc::new(subjects.store);
        let filter = BloomLineage::new(&store, Some(filter_file.clone()));
        let before = filter.find(&subjects.target).await.unwrap();
        store.purge(&subjects.target).await.unwrap();

        // Act
        let stale = filter.verify(&subjects.target).await.unwrap();
        let report = filter.purge(&subjects.target).await.unwrap();
        let again = filter.purge(&subjects.target).await.unwrap();

        // Assert
        assert_eq!(
            before.total(),
            0,
            "a filter built from the index is current"
        );
        assert_eq!(
            stale,
            vec![residual(FILTER_STORE, FILTER_KIND, FILTER_KIND)]
        );
        assert_eq!((report.removed, again.removed), (1, 0));
        assert!(filter.verify(&subjects.target).await.unwrap().is_empty());
        assert!(filter_file.exists(), "the filter file is rewritten");
    }
}
