// SPDX-License-Identifier: Apache-2.0
//! A delete job and the file that keeps it. The job records how far it got, so
//! a crash at any point resumes where it stopped.

pub mod target;

use std::path::{Path, PathBuf};

use liam_log::wal::{write_atomically, OsFileOps};
use serde::{Deserialize, Serialize};

use target::DeleteTarget;

/// Appended to the database path to name the job file.
const JOB_FILE_SUFFIX: &str = ".delete-jobs.json";
/// Layout version of the file. Any other is refused.
const FORMAT_VERSION: u32 = 1;
pub const MILLIS_PER_DAY: i64 = 86_400_000;
/// The share of the deadline window after which a job is reported as late.
const APPROACHING_PERCENT: i64 = 80;
const PERCENT: i64 = 100;
/// Why a cancelled job is `Failed` again. It also marks the job, so a second pass
/// over the file never takes it for one to run.
const CANCEL_UNDONE: &str =
    "it was cancelled, but a rollback restored the event log from before that; cancel it again";

/// Where the job file of the database at `database_path` lives.
pub fn job_file_path_for(database_path: &Path) -> PathBuf {
    let mut path = database_path.as_os_str().to_owned();
    path.push(JOB_FILE_SUFFIX);
    PathBuf::from(path)
}

/// The step a job is at. A job runs these in order; `Failed` and `Cancelled`
/// leave the line.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum JobState {
    /// Saved, nothing found or touched yet.
    Requested,
    /// The log was scanned and the ids saved. The key groups are marked, the
    /// deletion recorded, and the keys destroyed one by one.
    Destroying,
    KeyDestroyed,
    Purging,
    Scrubbing,
    Done,
    Cancelled,
    Failed,
}

impl JobState {
    /// A job in a final state has nothing left to run.
    pub fn is_final(self) -> bool {
        matches!(self, Self::Done | Self::Cancelled)
    }
}

/// Why a job stopped, and the step it retries from.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Failure {
    pub at: JobState,
    pub reason: String,
}

/// How late a job is against its deadline.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DeadlineAlert {
    None,
    /// 80 percent of the window has passed.
    Approaching,
    /// The deadline has been reached.
    Overdue,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DeleteJob {
    pub id: String,
    /// Read by the log scan only. The subject is dropped once the scan has
    /// saved its ids, or when the job ends without one.
    pub target: DeleteTarget,
    pub state: JobState,
    /// Epoch milliseconds.
    pub requested_at: i64,
    /// The inclusive end of the window: reached at `requested_at` plus the
    /// configured days.
    pub deadline_at: i64,
    pub event_ids: Vec<String>,
    pub node_ids: Vec<String>,
    /// The key groups of the target and the row keys of every write citing it.
    pub key_ids: Vec<String>,
    /// Set before the first key is destroyed. From then on the job cannot be
    /// cancelled.
    pub destroy_started: bool,
    pub failure: Option<Failure>,
    /// What the job could not remove, for the operator to act on. A job file
    /// written before notices existed reads as having none.
    #[serde(default)]
    pub notices: Vec<String>,
}

impl DeleteJob {
    pub fn new(id: String, target: DeleteTarget, requested_at: i64, deadline_days: u32) -> Self {
        Self {
            id,
            target,
            state: JobState::Requested,
            requested_at,
            deadline_at: requested_at + i64::from(deadline_days) * MILLIS_PER_DAY,
            event_ids: Vec::new(),
            node_ids: Vec::new(),
            key_ids: Vec::new(),
            destroy_started: false,
            failure: None,
            notices: Vec::new(),
        }
    }

    /// The job as `liamd` must run it once the log it was asked about went back to
    /// where it was before the job began.
    fn restarted(self) -> Self {
        Self {
            state: JobState::Requested,
            event_ids: Vec::new(),
            node_ids: Vec::new(),
            key_ids: Vec::new(),
            destroy_started: false,
            failure: None,
            ..self
        }
    }

    /// The job with a failed step put back to be tried again.
    fn retried(self) -> Self {
        match (self.state, self.failure) {
            (JobState::Failed, failure) => Self {
                state: failure.map_or(JobState::Requested, |failure| failure.at),
                failure: None,
                ..self
            },
            (_, failure) => Self { failure, ..self },
        }
    }

    /// The job set to destroy again what it already found. Unlike a new scan, that
    /// spares data written after the delete, and what is gone already is skipped.
    fn replayed(self) -> Self {
        if self.key_ids.is_empty() {
            return self.retried();
        }
        Self {
            state: JobState::Destroying,
            failure: None,
            ..self
        }
    }

    /// The job stopped where a cancel can still release the keys it marked.
    fn cancel_undone(self) -> Self {
        Self {
            state: JobState::Failed,
            failure: Some(Failure {
                at: JobState::Destroying,
                reason: CANCEL_UNDONE.to_owned(),
            }),
            ..self
        }
    }

    /// Whether the job is at the step that marks keys, or failed there.
    fn may_have_marked_keys(&self) -> bool {
        let at = match (self.state, &self.failure) {
            (JobState::Failed, Some(failure)) => failure.at,
            (state, _) => state,
        };
        at == JobState::Destroying
    }

    fn was_cancelled(&self) -> bool {
        let undone = |failure: &Failure| failure.reason == CANCEL_UNDONE;
        self.state == JobState::Cancelled || self.failure.as_ref().is_some_and(undone)
    }

    /// A daemon start blanks the subject of a finished job, which alone is no
    /// change to what the job did.
    fn without_subject(&self) -> Self {
        let mut job = self.clone();
        job.target.forget_subject();
        job
    }

    fn fate(&self, then: &JobsThen) -> Fate {
        let earlier = match then {
            JobsThen::Copied(jobs) => jobs.iter().find(|earlier| earlier.id == self.id),
            JobsThen::NotCopied { taken_at } if self.requested_at < *taken_at => {
                return self.fate_without_a_copy();
            }
            JobsThen::NotCopied { .. } => None,
        };
        match earlier {
            Some(earlier) if self.was_cancelled() && earlier.may_have_marked_keys() => {
                Fate::CancelAgain(earlier.clone().cancel_undone())
            }
            _ if self.was_cancelled() => Fate::Unchanged,
            Some(earlier) if earlier.without_subject() == self.without_subject() => Fate::Unchanged,
            Some(earlier) => Fate::Reopened(earlier.clone().retried()),
            // With the subject blanked a new scan would find nothing, but the keys
            // the job recorded are still known.
            None if self.target.is_forgotten() => Fate::Reopened(self.clone().replayed()),
            None => Fate::Reopened(self.clone().restarted()),
        }
    }

    /// The fate of a job from before a snapshot that does not say how far it was.
    fn fate_without_a_copy(&self) -> Fate {
        if !self.was_cancelled() {
            Fate::Reopened(self.clone().replayed())
        } else if self.key_ids.is_empty() {
            Fate::Unchanged
        } else {
            Fate::MaybeLocked
        }
    }

    /// A job counts against its deadline until it is done or cancelled, a
    /// failed one included.
    pub fn alert(&self, now: i64) -> DeadlineAlert {
        if self.state.is_final() {
            return DeadlineAlert::None;
        }
        if now >= self.deadline_at {
            return DeadlineAlert::Overdue;
        }
        let window = self.deadline_at - self.requested_at;
        if now - self.requested_at >= window * APPROACHING_PERCENT / PERCENT {
            return DeadlineAlert::Approaching;
        }
        DeadlineAlert::None
    }
}

/// What is known of the jobs at the time a store and log went back to.
pub enum JobsThen {
    /// The job file as it was.
    Copied(Vec<DeleteJob>),
    /// No copy was kept, so only the time of the request tells the jobs apart.
    NotCopied {
        /// Epoch milliseconds.
        taken_at: i64,
    },
}

/// The ids of the jobs that going back to an old log undoes, or may undo.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct UndoneJobs {
    /// Put back to run again.
    pub reopened: Vec<String>,
    /// Cancelled jobs whose keys the old log marks, put back as `Failed`.
    pub cancel_again: Vec<String>,
    /// Cancelled jobs whose keys the old log may mark, left as they are.
    pub maybe_locked: Vec<String>,
}

/// What going back to an old log does to one job.
enum Fate {
    Unchanged,
    Reopened(DeleteJob),
    CancelAgain(DeleteJob),
    MaybeLocked,
}

#[derive(Serialize, Deserialize)]
struct JobFile {
    version: u32,
    jobs: Vec<DeleteJob>,
}

/// The jobs of one database, kept in a file that is replaced whole after every
/// change.
pub struct JobStore {
    path: PathBuf,
}

impl JobStore {
    pub fn new(path: PathBuf) -> Self {
        Self { path }
    }

    /// Every job in the file, oldest first. A file that does not exist holds
    /// none.
    pub fn load(&self) -> anyhow::Result<Vec<DeleteJob>> {
        if !self.path.exists() {
            return Ok(Vec::new());
        }
        let text = std::fs::read_to_string(&self.path).map_err(|source| {
            anyhow::anyhow!(
                "the delete job file {} could not be read: {source}",
                self.path.display()
            )
        })?;
        let file: JobFile = serde_json::from_str(&text).map_err(|source| {
            anyhow::anyhow!(
                "the delete job file {} could not be parsed: {source}",
                self.path.display()
            )
        })?;
        anyhow::ensure!(
            file.version == FORMAT_VERSION,
            "the delete job file {} has version {}, but this build reads version {FORMAT_VERSION}",
            self.path.display(),
            file.version
        );
        Ok(file.jobs)
    }

    pub fn get(&self, id: &str) -> anyhow::Result<Option<DeleteJob>> {
        Ok(self.load()?.into_iter().find(|job| job.id == id))
    }

    /// Saves `job`, replacing the job with its id or adding it last.
    pub fn save(&self, job: &DeleteJob) -> anyhow::Result<()> {
        let mut jobs = self.load()?;
        match jobs.iter_mut().find(|saved| saved.id == job.id) {
            Some(saved) => *saved = job.clone(),
            None => jobs.push(job.clone()),
        }
        self.replace(jobs)
    }

    /// Writes the file with `jobs` as all it holds.
    pub fn replace(&self, jobs: Vec<DeleteJob>) -> anyhow::Result<()> {
        let bytes = serde_json::to_vec_pretty(&JobFile {
            version: FORMAT_VERSION,
            jobs,
        })?;
        write_atomically(&self.path, &bytes, &mut OsFileOps).map_err(|source| {
            anyhow::anyhow!(
                "could not save the delete job file {}: {source}",
                self.path.display()
            )
        })
    }

    /// Drops the subject from every job that is over, for the ones an earlier
    /// build finished, and returns the ids of all finished jobs.
    pub fn forget_finished_subjects(&self) -> anyhow::Result<Vec<String>> {
        let mut finished = Vec::new();
        for mut job in self.load()? {
            if !job.state.is_final() {
                continue;
            }
            if job.target.subject().is_some() {
                job.target.forget_subject();
                self.save(&job)?;
            }
            finished.push(job.id);
        }
        Ok(finished)
    }

    /// The jobs that [`Self::go_back_to`] would move or report. Changes nothing.
    pub fn undone_since(&self, then: &JobsThen) -> anyhow::Result<UndoneJobs> {
        Ok(self.gone_back(then)?.1)
    }

    /// Puts every job back to where it was at `then`, for a store and log that went
    /// back to that time. Running this again gives the same result.
    pub fn go_back_to(&self, then: &JobsThen) -> anyhow::Result<()> {
        let (jobs, _) = self.gone_back(then)?;
        if jobs == self.load()? {
            return Ok(());
        }
        self.replace(jobs)
    }

    fn gone_back(&self, then: &JobsThen) -> anyhow::Result<(Vec<DeleteJob>, UndoneJobs)> {
        let mut jobs = self.load()?;
        let mut undone = UndoneJobs::default();
        for job in &mut jobs {
            let (list, moved) = match job.fate(then) {
                Fate::Unchanged => continue,
                Fate::Reopened(moved) => (&mut undone.reopened, Some(moved)),
                Fate::CancelAgain(moved) => (&mut undone.cancel_again, Some(moved)),
                Fate::MaybeLocked => (&mut undone.maybe_locked, None),
            };
            list.push(job.id.clone());
            if let Some(moved) = moved {
                *job = moved;
            }
        }
        Ok((jobs, undone))
    }

    /// Adds the `notices` job `id` does not have yet, so a step that runs
    /// again adds each once.
    pub fn add_notices(&self, id: &str, notices: &[String]) -> anyhow::Result<()> {
        let mut job = self
            .get(id)?
            .ok_or_else(|| anyhow::anyhow!("there is no delete job {id} to add a notice to"))?;
        let before = job.notices.len();
        for notice in notices {
            if !job.notices.contains(notice) {
                job.notices.push(notice.clone());
            }
        }
        if job.notices.len() == before {
            return Ok(());
        }
        self.save(&job)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const DAYS: u32 = 30;
    const START: i64 = 1_000;
    const WINDOW: i64 = DAYS as i64 * MILLIS_PER_DAY;
    /// 80 percent of the window.
    const APPROACHING_AT: i64 = START + 24 * MILLIS_PER_DAY;

    fn job() -> DeleteJob {
        DeleteJob::new(
            "job-1".into(),
            DeleteTarget::Event {
                event_id: "e".into(),
            },
            START,
            DAYS,
        )
    }

    #[test]
    fn a_finished_job_that_only_lost_its_subject_is_not_reopened() {
        // Arrange
        let mut before = job();
        before.target = DeleteTarget::Subject {
            subject: "alice".into(),
            scope: None,
            include_children: false,
        };
        before.state = JobState::Done;
        let mut after = before.clone();
        after.target.forget_subject();
        let dir = tempfile::tempdir().unwrap();
        let store = JobStore::new(dir.path().join("jobs.json"));
        store.save(&after).unwrap();

        // Act
        let undone = store.undone_since(&JobsThen::Copied(vec![before])).unwrap();

        // Assert
        assert_eq!(undone, UndoneJobs::default());
    }

    #[test]
    fn a_notice_is_added_once_and_a_job_saved_without_notices_reads_as_having_none() {
        // Arrange
        let dir = tempfile::tempdir().unwrap();
        let store = JobStore::new(dir.path().join("jobs.json"));
        store.save(&job()).unwrap();
        let notice = "openai keeps a copy".to_owned();

        // Act
        store
            .add_notices("job-1", std::slice::from_ref(&notice))
            .unwrap();
        store
            .add_notices("job-1", std::slice::from_ref(&notice))
            .unwrap();
        let missing = store
            .add_notices("job-9", std::slice::from_ref(&notice))
            .unwrap_err();
        let mut old: serde_json::Value = serde_json::to_value(job()).unwrap();
        old.as_object_mut().unwrap().remove("notices");
        let read: DeleteJob = serde_json::from_value(old).unwrap();

        // Assert
        assert_eq!(store.get("job-1").unwrap().unwrap().notices, [notice]);
        assert!(missing.to_string().contains("job-9"), "{missing}");
        assert!(read.notices.is_empty());
    }

    #[test]
    fn the_deadline_is_the_window_after_the_request() {
        // Arrange and Act
        let job = job();

        // Assert
        assert_eq!(job.deadline_at, START + WINDOW);
    }

    #[test]
    fn the_alert_changes_at_the_stated_instants() {
        // Arrange
        let job = job();
        let at = |now: i64| job.alert(now);

        // Act and Assert
        assert_eq!(at(START), DeadlineAlert::None);
        assert_eq!(at(APPROACHING_AT - 1), DeadlineAlert::None);
        assert_eq!(at(APPROACHING_AT), DeadlineAlert::Approaching);
        assert_eq!(at(job.deadline_at - 1), DeadlineAlert::Approaching);
        assert_eq!(at(job.deadline_at), DeadlineAlert::Overdue);
        assert_eq!(at(job.deadline_at + 1), DeadlineAlert::Overdue);
    }

    #[test]
    fn a_failed_job_keeps_its_alert_and_a_finished_one_has_none() {
        // Arrange
        let mut failed = job();
        failed.state = JobState::Failed;
        let mut done = job();
        done.state = JobState::Done;
        let mut cancelled = job();
        cancelled.state = JobState::Cancelled;
        let late = job().deadline_at;

        // Act and Assert
        assert_eq!(failed.alert(late), DeadlineAlert::Overdue);
        assert_eq!(done.alert(late), DeadlineAlert::None);
        assert_eq!(cancelled.alert(late), DeadlineAlert::None);
    }

    #[test]
    fn a_saved_job_loads_back_and_a_second_save_replaces_it() {
        // Arrange
        let dir = tempfile::tempdir().unwrap();
        let store = JobStore::new(job_file_path_for(&dir.path().join("liam.db")));
        let mut first = job();

        // Act
        store.save(&first).unwrap();
        first.state = JobState::Destroying;
        first.key_ids = vec!["k".into()];
        store.save(&first).unwrap();
        let mut second = job();
        second.id = "job-2".into();
        store.save(&second).unwrap();

        // Assert
        let jobs = store.load().unwrap();
        assert_eq!(jobs, [first.clone(), second]);
        assert_eq!(store.get("job-1").unwrap(), Some(first));
        assert_eq!(store.get("missing").unwrap(), None);
    }

    #[test]
    fn going_back_moves_only_the_jobs_that_ran_since_and_is_safe_to_repeat() {
        // Arrange
        let dir = tempfile::tempdir().unwrap();
        let store = JobStore::new(dir.path().join("jobs.json"));
        let named = |id: &str, state| {
            let mut job = job();
            job.id = id.into();
            job.state = state;
            job.key_ids = vec!["k".into()];
            job.destroy_started = true;
            job
        };
        let old = named("old", JobState::Done);
        let mut was_failed = named("was-failed", JobState::Failed);
        was_failed.failure = Some(Failure {
            at: JobState::Purging,
            reason: "locked".into(),
        });
        let was_purging = named("was-purging", JobState::Purging);
        let before = [old.clone(), was_failed, was_purging.clone()];
        let cancelled = named("cancelled", JobState::Cancelled);
        store
            .replace(vec![
                old.clone(),
                named("was-failed", JobState::Done),
                named("was-purging", JobState::Done),
                named("new", JobState::Done),
                cancelled.clone(),
            ])
            .unwrap();

        // Act
        let then = JobsThen::Copied(before.to_vec());
        let undone = store.undone_since(&then).unwrap();
        store.go_back_to(&then).unwrap();
        let after = store.load().unwrap();
        store.go_back_to(&then).unwrap();

        // Assert
        assert_eq!(undone.reopened, ["was-failed", "was-purging", "new"]);
        let mut new = job();
        new.id = "new".into();
        let expected = [
            old,
            named("was-failed", JobState::Purging),
            was_purging,
            new,
            cancelled,
        ];
        assert_eq!(after, expected);
        assert_eq!(store.load().unwrap(), expected);
    }

    #[test]
    fn a_cancel_after_the_marks_is_undone_as_a_failed_job_however_often_this_runs() {
        // Arrange
        let marked = |id: &str, state, failure| {
            let mut job = job();
            job.id = id.into();
            job.state = state;
            job.key_ids = vec!["k".into()];
            job.failure = failure;
            job
        };
        let failure = Failure {
            at: JobState::Destroying,
            reason: "disk full".into(),
        };
        let before = vec![
            marked("failed", JobState::Failed, Some(failure)),
            marked("killed", JobState::Destroying, None),
            job(),
        ];
        let cancelled = before.iter().cloned().map(|job| DeleteJob {
            state: JobState::Cancelled,
            ..job
        });
        let dir = tempfile::tempdir().unwrap();
        let store = JobStore::new(dir.path().join("jobs.json"));
        store.replace(cancelled.collect()).unwrap();
        let then = JobsThen::Copied(before);

        // Act
        let first = store.undone_since(&then).unwrap();
        store.go_back_to(&then).unwrap();
        let second = store.undone_since(&then).unwrap();
        store.go_back_to(&then).unwrap();

        // Assert
        assert_eq!(first.cancel_again, ["failed", "killed"]);
        assert!(first.reopened.is_empty(), "{first:?}");
        assert_eq!(second, first);
        let after = store.load().unwrap();
        for job in &after[..2] {
            assert_eq!(job.state, JobState::Failed);
            assert_eq!(job.failure.as_ref().unwrap().at, JobState::Destroying);
            assert_eq!(job.key_ids, ["k"]);
        }
        assert_eq!(after[2].state, JobState::Cancelled);
    }

    #[test]
    fn without_a_copy_every_older_job_that_may_be_undone_is_named() {
        // Arrange
        let older = |id: &str, state, key_ids: &[&str]| {
            let mut job = job();
            job.id = id.into();
            job.state = state;
            job.key_ids = key_ids.iter().map(|&key| key.into()).collect();
            job
        };
        let mut newer = older("newer", JobState::Done, &["k"]);
        newer.requested_at = START + 2;
        let dir = tempfile::tempdir().unwrap();
        let store = JobStore::new(dir.path().join("jobs.json"));
        store
            .replace(vec![
                older("done", JobState::Done, &["k"]),
                older("purging", JobState::Purging, &["k"]),
                older("requested", JobState::Requested, &[]),
                older("cancelled-marked", JobState::Cancelled, &["k"]),
                older("cancelled-unmarked", JobState::Cancelled, &[]),
                newer,
            ])
            .unwrap();
        let then = JobsThen::NotCopied {
            taken_at: START + 1,
        };

        // Act
        let undone = store.undone_since(&then).unwrap();
        store.go_back_to(&then).unwrap();

        // Assert
        assert_eq!(undone.reopened, ["done", "purging", "requested", "newer"]);
        assert_eq!(undone.maybe_locked, ["cancelled-marked"]);
        let after = store.load().unwrap();
        let states: Vec<JobState> = after.iter().map(|job| job.state).collect();
        assert_eq!(
            states,
            [
                JobState::Destroying,
                JobState::Destroying,
                JobState::Requested,
                JobState::Cancelled,
                JobState::Cancelled,
                JobState::Requested,
            ]
        );
        assert_eq!(
            after[0].key_ids,
            ["k"],
            "only what it destroyed may go again"
        );
    }

    #[test]
    fn a_missing_file_holds_no_jobs() {
        // Arrange
        let dir = tempfile::tempdir().unwrap();
        let store = JobStore::new(job_file_path_for(&dir.path().join("liam.db")));

        // Act
        let jobs = store.load().unwrap();

        // Assert
        assert!(jobs.is_empty());
    }

    #[test]
    fn an_unreadable_or_foreign_file_is_an_error_that_names_it() {
        // Arrange
        let dir = tempfile::tempdir().unwrap();
        let path = job_file_path_for(&dir.path().join("liam.db"));
        let store = JobStore::new(path.clone());

        // Act
        std::fs::write(&path, "not json").unwrap();
        let broken = store.load().unwrap_err().to_string();
        std::fs::write(&path, r#"{"version":99,"jobs":[]}"#).unwrap();
        let foreign = store.load().unwrap_err().to_string();

        // Assert
        assert!(broken.contains("could not be parsed"), "{broken}");
        assert!(foreign.contains("version 99"), "{foreign}");
    }

    #[test]
    fn a_directory_in_place_of_the_file_is_an_error() {
        // Arrange
        let dir = tempfile::tempdir().unwrap();
        let path = job_file_path_for(&dir.path().join("liam.db"));
        std::fs::create_dir(&path).unwrap();

        // Act
        let error = JobStore::new(path).load().unwrap_err().to_string();

        // Assert
        assert!(error.contains("could not be read"), "{error}");
    }
}
