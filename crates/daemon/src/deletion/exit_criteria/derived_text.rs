// SPDX-License-Identifier: Apache-2.0
//! A delete reaches the text other entities' pages quote about the subject, and
//! the subject's name in the files a delete itself writes.

use liam_daemon::consolidation::manifest::{RunManifest, RunOutcome as ConsolidationOutcome};
use liam_store::{Millis, NewEdge, NewNode, NodeId, RetentionPolicy};

use super::fixture::{alice, Fixture, BOB_CANARY, CANARY};
use super::{
    delete, files_under, log_view, rebuilt, release, CrashPoint, DeleteError, DeleteJob, JobState,
    JobStore,
};

/// The entity whose page quotes both alice and bob.
const QUOTING_ENTITY: &str = "Acme";
const QUOTING_SUBJECT: &str = "acme";
const SUBJECT_NAME: &str = "alice";
const KEPT_LOG_LINE: &str = "INFO liamd: listening on the socket";

struct QuotingPage {
    closed: NodeId,
    live: NodeId,
}

/// An entity that mentions alice's and bob's notes, with a closed and a live
/// page that quote both.
async fn plant_quoting_page(fixture: &Fixture) -> QuotingPage {
    let store = &fixture.subjects.store;
    let entity = store
        .insert(NewNode::entity("company", QUOTING_ENTITY))
        .await
        .unwrap();
    for mention in [&fixture.alice_note, &fixture.bob_note] {
        store
            .link(NewEdge::new(&entity, mention, "mentions"))
            .await
            .unwrap();
    }
    let mut basis = Vec::new();
    for mention in [&fixture.alice_note, &fixture.bob_note] {
        basis.extend(
            store
                .node_event_ids(mention, liam_store::EventRole::Origin)
                .await
                .unwrap(),
        );
    }
    let mut versions = Vec::new();
    for version in ["first", "second"] {
        let mut page = NewNode::entity("company", QUOTING_ENTITY).with_basis(basis.clone());
        page.content = format!("{version} page: {CANARY} and {BOB_CANARY}");
        versions.push(store.upsert_by(page).await.unwrap());
        store.repair_superseded_mentions().await.unwrap();
    }
    let live = versions.pop().unwrap();
    let closed = versions.pop().unwrap();
    QuotingPage { closed, live }
}

/// `sealed_subjects` resolves a target of its own, which leaves an outbox row
/// no job file knows about.
async fn forget_the_helpers_outbox_row(fixture: &Fixture) {
    let database = libsql::Builder::new_local(fixture.database())
        .build()
        .await
        .unwrap();
    let removed = database
        .connect()
        .unwrap()
        .execute(
            "DELETE FROM lineage_removals WHERE job_id = ?1",
            [crate::deletion::test_support::JOB],
        )
        .await
        .unwrap();
    assert_eq!(removed, 1);
}

/// Every file of the fixture that holds `needle` in any letter case.
fn files_holding(fixture: &Fixture, needle: &str) -> Vec<String> {
    files_under(fixture.dir.path())
        .into_iter()
        .filter(|file| {
            std::fs::read(file).is_ok_and(|bytes| {
                super::detect::contains(&bytes.to_ascii_lowercase(), needle.as_bytes())
            })
        })
        .map(|file| file.display().to_string())
        .collect()
}

async fn content_of(fixture: &Fixture, id: &NodeId, as_of: Millis) -> Option<String> {
    let found = fixture.subjects.store.get(id, as_of).await.unwrap()?;
    Some(found.retrieved.as_text().to_owned())
}

#[tokio::test]
async fn the_text_of_a_subject_quoted_by_another_entitys_page_is_gone_everywhere() {
    // Arrange
    let fixture = Fixture::new().await;
    let page = plant_quoting_page(&fixture).await;
    let now = fixture.subjects.store.now();
    let before = content_of(&fixture, &page.live, now).await.unwrap();
    assert!(before.contains(CANARY));
    assert!(log_view(&fixture).await.shows(&before));

    // Act
    let job = delete(&fixture, alice()).await;

    // Assert
    let view = log_view(&fixture).await;
    assert_eq!(job.state, JobState::Done);
    assert!(!view.shows(CANARY), "a page still opens in the log");
    assert!(view.shows(BOB_CANARY), "bob's own note opens");
    assert_eq!(files_holding(&fixture, CANARY), Vec::<String>::new());
    assert_eq!(content_of(&fixture, &page.live, now).await.unwrap(), "");
    assert_ne!(page.closed, page.live);
}

#[tokio::test]
async fn the_quoting_entity_keeps_its_other_mentions_and_is_due_for_a_new_page() {
    // Arrange
    let fixture = Fixture::new().await;
    let page = plant_quoting_page(&fixture).await;
    let store = &fixture.subjects.store;
    let now = store.now();
    let seen = store
        .entity_mentions_fingerprint(QUOTING_SUBJECT, None, now)
        .await
        .unwrap();
    store
        .mark_entity_synthesized(QUOTING_SUBJECT, None, seen, now)
        .await
        .unwrap();

    // Act
    delete(&fixture, alice()).await;

    // Assert
    let mentions = store.mentions(&page.live, store.now(), 10).await.unwrap();
    let ids: Vec<&NodeId> = mentions.iter().map(|mention| &mention.id).collect();
    assert_eq!(ids, [&fixture.bob_note]);
    let due = store.stale_entities(10, store.now()).await.unwrap();
    assert!(due.iter().any(|(id, _, _)| *id == page.live), "{due:?}");
}

#[tokio::test]
async fn a_rebuild_after_the_delete_brings_no_quoted_text_back() {
    // Arrange
    let fixture = Fixture::new().await;
    plant_quoting_page(&fixture).await;
    delete(&fixture, alice()).await;
    let released = release(fixture).await;

    // Act
    let (database, hashes) = rebuilt(&released).await;

    // Assert
    assert_eq!(hashes, released.surviving);
    assert!(!super::holds_in(&database, CANARY));
}

#[tokio::test]
async fn deleting_the_quoting_entity_destroys_the_text_of_its_page_too() {
    // Arrange
    let fixture = Fixture::new().await;
    plant_quoting_page(&fixture).await;
    let target = super::DeleteTarget::Subject {
        subject: QUOTING_ENTITY.into(),
        scope: None,
        include_children: false,
    };

    // Act
    delete(&fixture, target).await;

    // Assert
    let view = log_view(&fixture).await;
    assert!(!view.shows("second page"));
    assert!(view.shows(CANARY), "alice's own note stays");
}

#[tokio::test]
async fn the_name_of_a_deleted_subject_is_in_no_state_file() {
    // Arrange
    let fixture = Fixture::new().await;
    plant_quoting_page(&fixture).await;
    forget_the_helpers_outbox_row(&fixture).await;
    let logs = [
        fixture.daemon_log_file(),
        fixture.dir.path().join("liamd.log.1"),
    ];
    for log in &logs {
        std::fs::write(
            log,
            format!("INFO liamd: entity resynthesized subject=\"Alice\"\n{KEPT_LOG_LINE}\n"),
        )
        .unwrap();
    }
    assert!(files_holding(&fixture, SUBJECT_NAME).len() > logs.len());

    // Act
    let job = delete(&fixture, alice()).await;

    // Assert
    assert_eq!(job.state, JobState::Done);
    assert_eq!(files_holding(&fixture, SUBJECT_NAME), Vec::<String>::new());
    for log in &logs {
        let left = std::fs::read_to_string(log).unwrap();
        assert!(left.contains(KEPT_LOG_LINE), "{left}");
    }
}

#[tokio::test]
async fn the_next_maintenance_tick_builds_the_page_again_from_bobs_note_and_logs_no_name() {
    // Arrange
    let fixture = Fixture::new().await;
    plant_quoting_page(&fixture).await;
    delete(&fixture, alice()).await;
    let server = crate::tests::test_server(fixture.subjects.store);
    let shared = server.shared_store();
    let store = shared.get().await.unwrap();
    let policy = RetentionPolicy::keep("nonexistent-kind", Millis(1));
    crate::test_logs::capture();

    // Act
    crate::maintenance::test_support::maintenance_tick(&server, &policy, 5, 30, false).await;

    // Assert
    let page = store
        .live_by_subject(QUOTING_SUBJECT, None, store.now())
        .await
        .unwrap()
        .expect("the entity is live");
    let text = page.retrieved.as_text();
    assert!(text.contains(BOB_CANARY), "{text}");
    assert!(!text.contains(CANARY), "{text}");
    let logged = crate::test_logs::captured().to_lowercase();
    assert!(logged.contains("entity resynthesized"), "{logged}");
    assert!(!logged.contains(QUOTING_SUBJECT), "{logged}");
}

#[tokio::test]
async fn a_page_whose_text_key_the_store_never_recorded_is_purged_all_the_same() {
    // Arrange
    let fixture = Fixture::new().await;
    let page = plant_quoting_page(&fixture).await;
    let database = libsql::Builder::new_local(fixture.database())
        .build()
        .await
        .unwrap();
    let forgotten = database
        .connect()
        .unwrap()
        .execute("DELETE FROM derived_keys WHERE row_kind = 'page_text'", ())
        .await
        .unwrap();
    assert!(forgotten > 0);

    // Act
    delete(&fixture, alice()).await;

    // Assert
    let now = fixture.subjects.store.now();
    assert_eq!(content_of(&fixture, &page.live, now).await.unwrap(), "");
    assert_eq!(files_holding(&fixture, CANARY), Vec::<String>::new());
}

#[tokio::test]
async fn an_unfinished_consolidation_run_is_ended_before_its_snapshot_goes() {
    // Arrange
    let fixture = Fixture::new().await;
    let manifest = || {
        RunManifest::load(&fixture.manifest_file())
            .unwrap()
            .unwrap()
    };
    let mut run = manifest();
    run.snapshot_meta_path = Some(fixture.snapshot_dir().join("run/meta.json"));
    run.save(&fixture.manifest_file()).unwrap();

    // Act
    delete(&fixture, alice()).await;

    // Assert
    let ended = manifest();
    assert_eq!(ended.outcome, Some(ConsolidationOutcome::Committed));
    assert_eq!(ended.snapshot_meta_path, None);
    assert!(files_under(&fixture.snapshot_dir()).is_empty());
}

#[tokio::test]
async fn a_half_done_consolidation_rollback_stops_the_delete_before_anything_changes() {
    // Arrange
    let fixture = Fixture::new().await;
    let mut run = RunManifest::load(&fixture.manifest_file())
        .unwrap()
        .unwrap();
    run.completed_steps.push("rollback:pending".to_owned());
    run.save(&fixture.manifest_file()).unwrap();
    let snapshots = files_under(&fixture.snapshot_dir());
    let service = fixture.service();
    let id = service.request(alice()).unwrap();

    // Act
    let refused = service.run(&id).await;

    // Assert
    assert!(matches!(refused, Err(DeleteError::RollbackPending)));
    assert_eq!(files_under(&fixture.snapshot_dir()), snapshots);
    assert_eq!(super::job_named(&fixture, &id).state, JobState::Requested);
    assert!(log_view(&fixture).await.shows(CANARY));
}

#[tokio::test]
async fn a_start_drops_the_names_that_earlier_builds_left_in_finished_jobs() {
    // Arrange
    let fixture = Fixture::new().await;
    let store = &fixture.subjects.store;
    let jobs = JobStore::new(crate::deletion::job_file_path_for(&fixture.database()));
    let mut old = DeleteJob::new(crate::deletion::test_support::JOB.into(), alice(), 0, 1);
    old.state = JobState::Done;
    jobs.save(&old).unwrap();
    let job_file_names_alice = || {
        let file = crate::deletion::job_file_path_for(&fixture.database());
        std::fs::read_to_string(file)
            .unwrap()
            .contains(SUBJECT_NAME)
    };
    assert!(job_file_names_alice());

    // Act
    let named = crate::deletion::service::forget_finished(&jobs, store)
        .await
        .unwrap();
    let again = crate::deletion::service::forget_finished(&jobs, store)
        .await
        .unwrap();

    // Assert
    assert!(named, "the outbox row named the subject");
    assert!(!again);
    assert!(!job_file_names_alice());
}

#[tokio::test]
async fn a_job_an_earlier_build_scanned_forgets_the_name_when_it_ends() {
    // Arrange
    let fixture = Fixture::new().await;
    let service = fixture.service().stopping_at(CrashPoint::AfterScan);
    let id = service.request(alice()).unwrap();
    service.run(&id).await.unwrap_err();
    let jobs = JobStore::new(crate::deletion::job_file_path_for(&fixture.database()));
    let mut job = super::job_named(&fixture, &id);
    assert_eq!(job.target.subject(), None, "the scan drops the name");
    job.target = alice();
    jobs.save(&job).unwrap();

    // Act
    fixture.service().run(&id).await.unwrap();

    // Assert
    let done = super::job_named(&fixture, &id);
    assert_eq!(done.state, JobState::Done);
    assert_eq!(done.target.subject(), None);
}
