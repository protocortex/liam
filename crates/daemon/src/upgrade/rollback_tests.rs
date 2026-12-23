// SPDX-License-Identifier: Apache-2.0
//! The rollback after a failed readiness check, over a real store and event log.
//! Only launchd, the download and the daemon process are stand-ins.

use std::cell::Cell;
use std::future::Future;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicBool, Ordering};

use liam_store::{NewNode, NodeId};

use super::release::STAGING_PREFIX;
use super::system::open_for_test;
use super::*;
use crate::delete_job::target::DeleteTarget;
use crate::delete_job::{job_file_path_for, DeleteJob, JobState, JobStore};
use crate::service::Plist;

const OLD: &str = "0.1.0";
const NEW: &str = "0.2.0";
/// The subject of every delete job, which no report may name.
const DELETED_SUBJECT: &str = "alice";
const JOB_BEFORE: &str = "job-before-the-upgrade";
/// More effects than any run has, so a run with this many never dies.
const NEVER: usize = usize::MAX;

fn block_on<T>(future: impl Future<Output = T>) -> T {
    tokio::runtime::Runtime::new().unwrap().block_on(future)
}

fn now_millis() -> i64 {
    liam_store::Millis::now().0
}

/// The delete job that finished while the new daemon ran for the nth time.
fn job_after(run: usize) -> String {
    format!("job-after-the-upgrade-{run}")
}

/// Kills the run, with a panic, before or after its nth outside effect.
struct Effects(Cell<usize>);

impl Effects {
    fn tick(&self) {
        let left = self.0.get();
        assert!(left != 0, "killed");
        self.0.set(left - 1);
    }

    fn around<T>(&self, effect: impl FnOnce() -> T) -> T {
        self.tick();
        let done = effect();
        self.tick();
        done
    }
}

/// How the stand-in daemons behave.
#[derive(Clone, Copy, PartialEq)]
enum OldDaemon {
    Ready,
    /// It cannot start while the log holds what the new daemon wrote.
    RefusesNewerLog,
    NeverReady,
}

struct Install {
    home: tempfile::TempDir,
    bin: tempfile::TempDir,
    old_daemon: OldDaemon,
    method: InstallMethod,
    before: NodeId,
    /// What the new daemon wrote, one memory for each time it ran.
    newer: Mutex<Vec<NodeId>>,
    /// Whether copying the current store fails, as on a full disk.
    fail_save: AtomicBool,
    out: Mutex<Vec<u8>>,
}

fn config_text(database: &Path, key: &Path, log_dir: Option<&Path>) -> String {
    let log = log_dir.map_or_else(String::new, |dir| format!("[log]\ndir = {dir:?}\n"));
    format!(
        "embedding_dims = 8\ndatabase_path = {database:?}\n[embedder]\nprovider = \"mock\"\n\
         [encryption]\nmaster_key = \"file\"\nkey_file = {key:?}\n{log}"
    )
}

fn insert(config_path: &Path, text: &str) -> anyhow::Result<NodeId> {
    block_on(async {
        let store = open_for_test(config_path).await?;
        Ok(store.insert(NewNode::now("fact", "label", text)).await?)
    })
}

fn holds(config_path: &Path, id: &NodeId) -> anyhow::Result<bool> {
    block_on(async {
        let store = open_for_test(config_path).await?;
        Ok(store.get(id, store.now()).await?.is_some())
    })
}

impl Install {
    fn new(old_daemon: OldDaemon) -> Self {
        let home = tempfile::tempdir().unwrap();
        let bin = tempfile::tempdir().unwrap();
        std::fs::write(bin.path().join("liam"), OLD).unwrap();
        std::fs::write(bin.path().join("liamd"), OLD).unwrap();
        std::fs::create_dir(home.path().join(LIAM_DIR)).unwrap();
        std::fs::create_dir(home.path().join("data")).unwrap();
        let config_path = home.path().join(LIAM_DIR).join(DEFAULT_CONFIG);
        let text = config_text(
            &home.path().join("data/liam.db"),
            &home.path().join("key"),
            None,
        );
        std::fs::write(&config_path, text).unwrap();
        let before = insert(&config_path, "written before the upgrade").unwrap();
        let install = Self {
            home,
            bin,
            old_daemon,
            method: InstallMethod::Script,
            before,
            newer: Mutex::default(),
            fail_save: AtomicBool::new(false),
            out: Mutex::default(),
        };
        install.write_receipt();
        install.finish_delete_job(JOB_BEFORE);
        install
    }

    fn write_receipt(&self) {
        receipt::write(
            self.home.path(),
            &Receipt {
                method: self.method,
                bin_dir: self.bin.path().to_path_buf(),
                version: OLD.to_owned(),
            },
        )
        .unwrap();
    }

    fn config_path(&self) -> PathBuf {
        self.home.path().join(LIAM_DIR).join(DEFAULT_CONFIG)
    }

    fn installed(&self, name: &str) -> String {
        std::fs::read_to_string(self.bin.path().join(name)).unwrap()
    }

    /// Runs `liam upgrade` with `latest` published, killed at the nth effect.
    fn run(&self, latest: &str, kill_at: usize) -> anyhow::Result<Outcome> {
        let effects = Effects(Cell::new(kill_at));
        let world = Effectful {
            install: self,
            effects: &effects,
            store: LiveStore::new(self.config_path()),
            latest,
        };
        let version = self.installed("liam");
        let exe = self.bin.path().join("liam");
        upgrade(&world.env(&exe, &version), UpgradeOptions { yes: true })
    }

    fn jobs(&self) -> JobStore {
        JobStore::new(job_file_path_for(&self.home.path().join("data/liam.db")))
    }

    /// Leaves the job file as `liamd delete` does once a job is done.
    fn finish_delete_job(&self, id: &str) {
        let target = DeleteTarget::Subject {
            subject: DELETED_SUBJECT.to_owned(),
            scope: None,
            include_children: false,
        };
        let mut job = DeleteJob::new(id.to_owned(), target, now_millis(), 30);
        job.state = JobState::Done;
        job.key_ids = vec!["destroyed".to_owned()];
        job.destroy_started = true;
        self.jobs().save(&job).unwrap();
    }

    fn job(&self, id: &str) -> DeleteJob {
        self.jobs().get(id).unwrap().unwrap()
    }

    fn live_holds(&self, id: &NodeId) -> bool {
        holds(&self.config_path(), id).unwrap()
    }

    fn newer(&self) -> Vec<NodeId> {
        self.newer.lock().unwrap().clone()
    }

    fn saved_folder(&self) -> Option<PathBuf> {
        let failure = failure::read(self.home.path()).unwrap()?;
        failure.saved.map(PathBuf::from)
    }
    /// Whether the copy in `folder` opens and holds `id`.
    fn copy_holds(&self, folder: &Path, id: &NodeId) -> bool {
        let scratch = tempfile::tempdir().unwrap();
        let config_path = scratch.path().join("liam.toml");
        let text = config_text(
            &folder.join("liam.db"),
            &self.home.path().join("key"),
            Some(&folder.join("event-log")),
        );
        std::fs::write(&config_path, text).unwrap();
        holds(&config_path, id).unwrap()
    }
}

/// The outside world of one run, each effect of which can be the last.
struct Effectful<'a> {
    install: &'a Install,
    effects: &'a Effects,
    store: LiveStore,
    latest: &'a str,
}

impl Effectful<'_> {
    fn env<'e>(&'e self, exe: &'e Path, version: &'e str) -> UpgradeEnv<'e> {
        UpgradeEnv {
            home: self.install.home.path(),
            exe,
            version,
            releases: self,
            confirm: self,
            stdin_is_terminal: false,
            service: self,
            store: self,
            migrator: self,
            readiness: self,
            locker: self,
            disk: self,
            out: &self.install.out,
            lock_wait: Duration::from_secs(5),
        }
    }
}

impl Releases for Effectful<'_> {
    fn latest_version(&self) -> anyhow::Result<String> {
        Ok(self.latest.to_owned())
    }
    fn download(&self, _tag: &str, dest_dir: &Path) -> anyhow::Result<Staged> {
        let dir = dest_dir.join(format!("{STAGING_PREFIX}1-1"));
        std::fs::create_dir_all(&dir)?;
        std::fs::write(dir.join("liam"), NEW)?;
        std::fs::write(dir.join("liamd"), NEW)?;
        Ok(Staged {
            liam: dir.join("liam"),
            liamd: dir.join("liamd"),
            dir,
        })
    }
}

impl Confirm for Effectful<'_> {
    fn confirm(&self, _question: &str) -> bool {
        true
    }
}

impl ServiceManager for Effectful<'_> {
    fn install(&self, _plist: &Plist) -> anyhow::Result<()> {
        Ok(())
    }
    fn remove(&self) -> anyhow::Result<()> {
        Ok(())
    }
    fn is_loaded(&self) -> anyhow::Result<bool> {
        Ok(true)
    }
    fn stop(&self) -> anyhow::Result<()> {
        self.effects.around(|| Ok(()))
    }
    fn start(&self) -> anyhow::Result<()> {
        self.effects.around(|| Ok(()))
    }
}

impl Store for Effectful<'_> {
    fn database_path(&self) -> anyhow::Result<PathBuf> {
        self.store.database_path()
    }
    fn snapshot(&self, dir: &Path) -> anyhow::Result<()> {
        self.effects.around(|| self.store.snapshot(dir))
    }
    fn check_restorable(&self, dir: &Path) -> anyhow::Result<()> {
        self.store.check_restorable(dir)
    }
    fn restore(&self, dir: &Path) -> anyhow::Result<()> {
        self.effects.around(|| self.store.restore(dir))
    }
    fn check_rollback(&self, dir: &Path) -> anyhow::Result<()> {
        self.store.check_rollback(dir)
    }
    fn save_current(&self, dir: &Path) -> anyhow::Result<()> {
        self.effects.around(|| {
            anyhow::ensure!(
                !self.install.fail_save.load(Ordering::SeqCst),
                "the disk is full"
            );
            self.store.save_current(dir)
        })
    }
    fn restore_database(&self, dir: &Path) -> anyhow::Result<()> {
        self.effects.around(|| self.store.restore_database(dir))
    }
    fn open_deletes(&self) -> anyhow::Result<Vec<String>> {
        self.store.open_deletes()
    }
    fn undone_deletes(&self, dir: &Path) -> anyhow::Result<UndoneJobs> {
        self.store.undone_deletes(dir)
    }
    fn reopen_deletes(&self, dir: &Path) -> anyhow::Result<()> {
        self.effects.around(|| self.store.reopen_deletes(dir))
    }
    fn refused_since(&self, since: i64) -> anyhow::Result<u64> {
        self.effects.around(|| self.store.refused_since(since))
    }
}

impl Migrator for Effectful<'_> {
    fn migrate(&self) -> anyhow::Result<()> {
        self.effects.around(|| Ok(()))
    }
}

impl Readiness for Effectful<'_> {
    /// Runs the installed daemon: it opens the store, and the new one takes a
    /// write before it turns out never to answer.
    fn wait_ready(&self, _socket: &Path, _timeout: Duration) -> anyhow::Result<()> {
        self.effects.around(|| {
            let install = self.install;
            let config_path = install.config_path();
            if install.installed("liamd") == NEW {
                let id = insert(&config_path, "written by the new daemon")?;
                let mut newer = install.newer.lock().unwrap();
                install.finish_delete_job(&job_after(newer.len()));
                newer.push(id);
                anyhow::bail!("the new daemon hangs");
            }
            let sees_newer = install
                .newer()
                .iter()
                .any(|id| holds(&config_path, id).unwrap());
            match install.old_daemon {
                OldDaemon::NeverReady => anyhow::bail!("the old daemon hangs"),
                OldDaemon::RefusesNewerLog if sees_newer => {
                    anyhow::bail!("the old daemon cannot read the log")
                }
                OldDaemon::Ready | OldDaemon::RefusesNewerLog => Ok(()),
            }
        })
    }
}

impl StoreLocker for Effectful<'_> {
    fn lock(&self, _database: &Path) -> anyhow::Result<Box<dyn Send>> {
        self.effects.around(|| Ok(Box::new(()) as Box<dyn Send>))
    }
}

impl DiskSpace for Effectful<'_> {
    fn available(&self, _path: &Path) -> anyhow::Result<u64> {
        Ok(u64::MAX)
    }
}

#[test]
fn a_new_daemon_that_never_gets_ready_is_rolled_back_with_its_writes_kept() {
    // Arrange
    let install = Install::new(OldDaemon::Ready);

    // Act
    let error = install.run(NEW, NEVER).unwrap_err();

    // Assert
    let text = format!("{error:?}");
    assert!(
        text.starts_with(
            "UPGRADE FAILED: the new daemon did not become ready. Rolled back to 0.1.0.\n"
        ),
        "{text}"
    );
    assert!(text.contains("the new daemon hangs"), "{text}");
    assert_eq!(install.installed("liam"), OLD);
    assert_eq!(install.installed("liamd"), OLD);
    let newer = install.newer();
    assert_eq!(newer.len(), 1);
    assert!(install.live_holds(&install.before));
    assert!(install.live_holds(&newer[0]));
    let saved = install.saved_folder().unwrap();
    assert!(text.contains(&saved.display().to_string()), "{text}");
    assert!(install.copy_holds(&saved, &newer[0]));
}

#[test]
fn an_old_daemon_that_refuses_the_newer_log_gets_the_old_one_and_the_newer_is_saved() {
    // Arrange
    let install = Install::new(OldDaemon::RefusesNewerLog);

    // Act
    let error = install.run(NEW, NEVER).unwrap_err();

    // Assert
    let text = format!("{error:?}");
    assert!(
        text.starts_with(
            "UPGRADE FAILED: the new daemon did not become ready. Rolled back to 0.1.0, without \
             the memories written after the upgrade.\n"
        ),
        "{text}"
    );
    assert!(text.contains("NOT in the store"), "{text}");
    let newer = install.newer();
    assert!(install.live_holds(&install.before));
    assert!(!install.live_holds(&newer[0]));
    let saved = install.saved_folder().unwrap();
    assert!(install.copy_holds(&saved, &newer[0]));
}

#[test]
fn an_old_daemon_that_never_gets_ready_is_reported_and_the_copy_is_kept() {
    // Arrange
    let install = Install::new(OldDaemon::NeverReady);

    // Act
    let error = install.run(NEW, NEVER).unwrap_err();

    // Assert
    let text = format!("{error:?}");
    assert!(text.contains("did not become ready either"), "{text}");
    assert_eq!(install.installed("liamd"), OLD);
    let saved = install.saved_folder().unwrap();
    assert!(install.copy_holds(&saved, &install.newer()[0]));
}

/// Every folder that a failed upgrade saved the store to.
fn saved_copies(install: &Install) -> Vec<PathBuf> {
    let mut found = Vec::new();
    let mut folders = vec![install.home.path().join(LIAM_DIR)];
    while let Some(folder) = folders.pop() {
        for entry in std::fs::read_dir(&folder).unwrap() {
            let path = entry.unwrap().path();
            if path.join("liam.db").is_file() && path.join("event-log").is_dir() {
                found.push(path.clone());
                folders.push(path);
            }
        }
    }
    found
}

/// Kills at once, each over an install of its own, since most of the time goes on
/// waiting for the disk.
const PARALLEL_KILLS: usize = 8;

/// Kills a run at every outside effect in turn, then lets later runs finish.
fn kill_at_every_effect(old_daemon: OldDaemon) {
    let mut first = 0;
    loop {
        let killed: Vec<bool> = std::thread::scope(|scope| {
            let runs: Vec<_> = (first..first + PARALLEL_KILLS)
                .map(|kill_at| scope.spawn(move || survives_a_kill_at(kill_at, old_daemon)))
                .collect();
            runs.into_iter().map(|run| run.join().unwrap()).collect()
        });
        if killed.contains(&false) {
            assert!(killed[0] || first > 0, "no run was killed");
            return;
        }
        first += PARALLEL_KILLS;
    }
}

/// Returns whether the run had an effect left to be killed at.
fn survives_a_kill_at(kill_at: usize, old_daemon: OldDaemon) -> bool {
    // Arrange
    let install = Install::new(old_daemon);
    let ended = catch_unwind(AssertUnwindSafe(|| install.run(NEW, kill_at)));
    let recorded = failure::read(install.home.path()).unwrap();
    let unrecorded = install.jobs().load().unwrap().into_iter().find(|job| {
        job.state == JobState::Requested
            && !recorded
                .as_ref()
                .is_some_and(|failure| failure.reopened_deletes.contains(&job.id))
    });

    // Act: the first run reports what happened, the second finds nothing to do.
    let _ = install.run(OLD, NEVER);
    let settled = install.run(OLD, NEVER);

    // Assert
    assert!(settled.is_ok(), "killed at {kill_at}: {settled:?}");
    assert_eq!(
        unrecorded, None,
        "killed at {kill_at}: a job was reopened before it was recorded"
    );
    assert_eq!(install.installed("liam"), OLD, "killed at {kill_at}");
    assert_eq!(install.installed("liamd"), OLD, "killed at {kill_at}");
    assert!(
        install.live_holds(&install.before),
        "killed at {kill_at}: an old memory is gone"
    );
    for (run, id) in install.newer().into_iter().enumerate() {
        let saved = || {
            saved_copies(&install)
                .iter()
                .any(|folder| install.copy_holds(folder, &id))
        };
        assert!(
            install.live_holds(&id) || (old_daemon != OldDaemon::Ready && saved()),
            "killed at {kill_at}: a memory of the new daemon is lost"
        );
        let old_log_is_back = !install.live_holds(&id);
        assert_eq!(
            install.job(&job_after(run)).state == JobState::Requested,
            old_log_is_back,
            "killed at {kill_at}: a delete must run again only when the old log undid it"
        );
    }
    ended.is_err()
}

#[test]
fn a_kill_at_any_step_of_a_rollback_loses_no_memory() {
    kill_at_every_effect(OldDaemon::Ready);
}

#[test]
fn a_kill_at_any_step_of_going_back_to_the_old_log_loses_no_memory() {
    kill_at_every_effect(OldDaemon::RefusesNewerLog);
}

#[test]
fn a_delete_that_the_old_log_undoes_is_reopened_and_reported_without_its_subject() {
    // Arrange
    let install = Install::new(OldDaemon::RefusesNewerLog);

    // Act
    let error = install.run(NEW, NEVER).unwrap_err();

    // Assert
    let report = format!("{error:?}");
    let undone = install.job(&job_after(0));
    assert_eq!(undone.state, JobState::Requested);
    assert!(!undone.destroy_started);
    assert!(undone.key_ids.is_empty());
    assert_eq!(install.job(JOB_BEFORE).state, JobState::Done);
    assert!(report.contains(&undone.id), "{report}");
    assert!(
        report.contains(&format!("liamd delete --resume {}", undone.id)),
        "{report}"
    );
    assert!(!report.contains(JOB_BEFORE), "{report}");
    assert!(!report.contains(DELETED_SUBJECT), "{report}");
    assert_eq!(unresolved_failure(install.home.path()), Some(report));
}

#[test]
fn a_cancel_that_the_old_log_undoes_is_reported_with_its_command() {
    // Arrange: one job was cancelled after the snapshot that holds it as failed, the
    // other may have been.
    let mut failure = Failure::new(OLD, NEW, "hangs".to_owned());
    failure.cancel_again = vec!["job-marked".to_owned()];
    failure.maybe_locked = vec!["job-unknown".to_owned()];

    // Act
    let report = failure.report();

    // Assert
    assert!(
        report.contains("liamd delete --cancel job-marked"),
        "{report}"
    );
    assert!(report.contains("job-unknown"), "{report}");
    assert!(!report.contains("--resume"), "{report}");
}

/// An install whose run was killed right after the old event log went back.
fn killed_after_the_old_log_went_back() -> Install {
    (0..)
        .map(|kill_at| {
            let install = Install::new(OldDaemon::RefusesNewerLog);
            let ended = catch_unwind(AssertUnwindSafe(|| install.run(NEW, kill_at)));
            assert!(ended.is_err(), "no kill landed after the old log went back");
            install
        })
        .find(|install| {
            let newer = install.newer();
            !newer.is_empty() && !install.live_holds(&newer[0])
        })
        .unwrap()
}

#[test]
fn a_rerun_that_cannot_save_after_the_old_log_went_back_still_reports_the_missing_memories() {
    // Arrange
    let install = killed_after_the_old_log_went_back();
    install.fail_save.store(true, Ordering::SeqCst);

    // Act: with the old log back, a second run may get further than the first.
    let first = install.run(OLD, NEVER);
    let _ = install.run(OLD, NEVER);

    // Assert
    let report = unresolved_failure(install.home.path()).unwrap();
    assert!(first.is_err());
    assert!(
        report.contains("without the memories written after the upgrade"),
        "{report}"
    );
    assert!(report.contains("Keep the saved copy."), "{report}");
    let saved = install.saved_folder().unwrap();
    assert!(install.copy_holds(&saved, &install.newer()[0]));
}

#[test]
fn a_rollback_killed_between_the_two_binaries_is_finished_by_the_next_run() {
    // Arrange: `liamd` is back and `liam` is not, as `restore_prev` orders them.
    let install = Install::new(OldDaemon::Ready);
    // The kill lands on the start that follows the binaries.
    let killed = (0..).find(|&kill_at| {
        let probe = Install::new(OldDaemon::Ready);
        let _ = catch_unwind(AssertUnwindSafe(|| probe.run(NEW, kill_at)));
        matches!(
            journal::read(probe.home.path()).unwrap(),
            Some(Entry::RollingBack(journal::RollbackStep::TryingNewerLog(_)))
        )
    });
    let _ = catch_unwind(AssertUnwindSafe(|| install.run(NEW, killed.unwrap())));
    assert_eq!(install.installed("liam"), NEW);
    let prev = install.bin.path().join("liamd.prev");
    std::fs::rename(prev, install.bin.path().join("liamd")).unwrap();

    // Act
    let error = install.run(OLD, NEVER).unwrap_err();

    // Assert
    assert!(
        format!("{error}").contains("Rolled back to 0.1.0."),
        "{error}"
    );
    assert_eq!(install.installed("liam"), OLD);
    assert!(install.live_holds(&install.newer()[0]));
}

#[test]
fn a_run_killed_before_any_failed_check_keeps_the_new_version_once_it_is_ready() {
    // Arrange: the new daemon answers, and its run died before it saw that.
    let install = Install::new(OldDaemon::Ready);
    let snapshot = snapshot_dir(install.home.path());
    LiveStore::new(install.config_path())
        .snapshot(&snapshot)
        .unwrap();
    for name in ["liam", "liamd"] {
        let live = install.bin.path().join(name);
        std::fs::rename(&live, install.bin.path().join(format!("{name}.prev"))).unwrap();
        // Any text but NEW is a daemon that gets ready.
        std::fs::write(&live, "0.2.0-ready").unwrap();
    }
    let newer = insert(&install.config_path(), "written after the upgrade").unwrap();
    journal::write(install.home.path(), &Entry::Serving(NEW.to_owned())).unwrap();
    let effects = Effects(Cell::new(NEVER));
    let world = Effectful {
        install: &install,
        effects: &effects,
        store: LiveStore::new(install.config_path()),
        latest: OLD,
    };
    let exe = install.bin.path().join("liam");

    // Act
    upgrade(&world.env(&exe, NEW), UpgradeOptions { yes: true }).unwrap();

    // Assert
    assert_eq!(install.installed("liamd"), "0.2.0-ready");
    assert!(install.live_holds(&newer));
    assert!(snapshot.exists());
}

#[test]
fn a_replaced_event_log_stops_the_old_daemon_and_the_saved_one_works() {
    // Arrange: the new release began another log, with an id of its own.
    let install = Install::new(OldDaemon::Ready);
    let store = LiveStore::new(install.config_path());
    let snapshot = install.home.path().join("snapshot");
    store.snapshot(&snapshot).unwrap();
    let other = Install::new(OldDaemon::Ready);
    let log = |of: &Install| crate::config::default_log_dir(&of.home.path().join("data/liam.db"));
    std::fs::remove_dir_all(log(&install)).unwrap();
    std::fs::rename(log(&other), log(&install)).unwrap();
    std::fs::copy(
        other.home.path().join("key"),
        install.home.path().join("key2"),
    )
    .unwrap();

    // Act
    store.restore_database(&snapshot).unwrap();
    let on_the_other_log = holds(&install.config_path(), &install.before);
    store.restore(&snapshot).unwrap();

    // Assert
    assert!(on_the_other_log.is_err());
    assert!(install.live_holds(&install.before));
}

#[test]
fn a_rollback_puts_the_embedder_record_of_the_old_database_back() {
    // Arrange
    let install = Install::new(OldDaemon::Ready);
    let database = install.home.path().join("data/liam.db");
    let record = crate::embedder_fingerprint::fingerprint_path_for(&database);
    std::fs::write(&record, "old record").unwrap();
    let store = LiveStore::new(install.config_path());
    let snapshot = install.home.path().join("snapshot");
    store.snapshot(&snapshot).unwrap();
    std::fs::write(&record, "record of a newer format").unwrap();

    // Act
    store.restore_database(&snapshot).unwrap();

    // Assert
    assert_eq!(std::fs::read_to_string(&record).unwrap(), "old record");
}

#[test]
fn a_damaged_snapshot_is_refused_before_anything_changes() {
    // Arrange
    let install = Install::new(OldDaemon::Ready);
    let store = LiveStore::new(install.config_path());
    let snapshot = install.home.path().join("snapshot");
    store.snapshot(&snapshot).unwrap();
    let copy = std::fs::read_dir(&snapshot)
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .find(|path| path.extension().is_some_and(|extension| extension == "db"))
        .unwrap();
    std::fs::write(copy, "damaged").unwrap();

    // Act
    let error = store.check_rollback(&snapshot).unwrap_err();

    // Assert
    assert!(format!("{error:#}").contains("cannot be used"), "{error:#}");
    assert!(install.live_holds(&install.before));
}
