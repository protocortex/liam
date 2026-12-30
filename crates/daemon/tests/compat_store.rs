// SPDX-License-Identifier: Apache-2.0
//! The store of the v0.2.0 build, committed under `fixtures/compat-v0.2.0/`,
//! must keep opening and rebuilding with the current code. The fixture holds
//! the database, the encrypted log, its key registry and a published test key.
//!
//! Set `LIAM_REGENERATE_FIXTURES=1` to write a fresh copy into
//! `target/compat-regen/`. That run always fails, so a regeneration is never
//! mistaken for a pass, and it is refused when `CI` is set.

mod support;

use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::Context;
use liam_daemon::config::{EncryptionConfig, MasterKeySource};
use liam_daemon::event_log;
use liam_log::crypto::KeyRegistry;
use liam_log::dedup::BloomConfig;
use liam_log::wal::WalConfig;
use liam_store::{
    Clock, DefaultGraph, DeletionRecord, EventRole, FixedClock, GraphConfig, LineageStore,
    LineageTarget, Millis, NewNode, NodeId, Query, RebuildMode, SharedLog, SYSTEM_CLOCK,
};
use support::regen::{regen_decision, Decision, REGENERATE_VAR};

const DIMS: usize = support::DIMS;

fn committed_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/compat-v0.2.0")
}

fn regen_out_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/compat-regen")
}

/// A published test value: it protects no data, and it keeps the fixture the
/// same across regenerations.
fn test_key() -> Vec<u8> {
    (0..32).collect()
}

/// The instant the generator writes at; later steps move the clock forward.
const T0: i64 = 1_767_225_600_000;
const HOUR: i64 = 3_600_000;
/// Between writing the first employer and superseding it.
const BEFORE_SUPERSEDE: Millis = Millis(T0 + HOUR / 2);
/// After every write the generator makes.
const AFTER_ALL: Millis = Millis(T0 + 10 * HOUR);

const EMPLOYER_OLD: &str = "Alice works at Acme";
const EMPLOYER_NEW: &str = "Alice works at Initech";
const HOME: &str = "Alice lives in Lisbon";
const PRODUCTS: &str = "Acme makes anvils";
const EPISODE: &str = "Standup on Monday: Alice joined Initech";
const DELETED: &str = "Carol likes tea";

/// Live facts after the generator ran, by subject.
const LIVE_FACTS: [(&str, &str); 3] = [
    ("alice/employer", EMPLOYER_NEW),
    ("alice/home", HOME),
    ("acme/products", PRODUCTS),
];

/// Every node row the generator leaves, superseded versions included, by kind.
const NODES_BY_KIND: [(&str, i64); 4] =
    [("company", 1), ("episode", 1), ("fact", 4), ("person", 2)];
/// Every edge row, closed ones included, by type.
const EDGES_BY_TYPE: [(&str, i64); 2] = [("supersedes", 2), ("works_at", 1)];

const LIVE_NODE: &str = "tx_to = 4102444800000";

fn encryption(dir: &Path) -> EncryptionConfig {
    EncryptionConfig {
        master_key: Some(MasterKeySource::File),
        key_file: Some(dir.join("master.key").display().to_string()),
    }
}

/// The log of `dir`, opened the way the daemon opens it, with its registry.
fn open_log(dir: &Path) -> anyhow::Result<(SharedLog, Arc<KeyRegistry>)> {
    let log_dir = dir.join("liam.log");
    let writer = event_log::open_writer(
        &log_dir,
        WalConfig {
            segment_max_bytes: 1 << 20,
            rotate_interval_secs: 3600,
        },
    )?;
    let keys = event_log::open_key_registry(&log_dir, &encryption(dir))?
        .context("the log is not sealed")?;
    let log = event_log::shared_log(
        writer,
        &log_dir,
        BloomConfig::default(),
        None,
        Some(Arc::clone(&keys)),
    )?;
    Ok((log, keys))
}

fn database(dir: &Path) -> String {
    dir.join("liam.db").display().to_string()
}

fn restrict_key(dir: &Path) {
    let key = dir.join("master.key");
    if key.exists() {
        // Git keeps no modes, and the key reader refuses group or other bits.
        std::fs::set_permissions(&key, std::fs::Permissions::from_mode(0o600)).unwrap();
    }
}

async fn open_graph(dir: &Path, clock: &'static dyn Clock) -> anyhow::Result<DefaultGraph> {
    let (log, _keys) = open_log(dir)?;
    Ok(
        DefaultGraph::open_with_clock(&database(dir), GraphConfig::new(DIMS), clock)
            .await?
            .with_log(log)
            .await?,
    )
}

/// Writes a complete fixture into `dir`, which it empties first.
async fn generate(dir: &Path) -> anyhow::Result<()> {
    if dir.exists() {
        std::fs::remove_dir_all(dir)?;
    }
    std::fs::create_dir_all(dir)?;
    std::fs::write(dir.join("master.key"), test_key())?;
    restrict_key(dir);

    let clock = FixedClock::leak(Millis(T0));
    let (log, keys) = open_log(dir)?;
    let graph = DefaultGraph::open_with_clock(&database(dir), GraphConfig::new(DIMS), clock)
        .await?
        .with_log(log)
        .await?;

    let alice = graph.insert(NewNode::entity("person", "Alice")).await?;
    let acme = graph.insert(NewNode::entity("company", "Acme")).await?;
    let carol = graph.insert(NewNode::entity("person", "Carol")).await?;
    let employer = graph
        .insert(NewNode::now("fact", "employer", EMPLOYER_OLD).with_subject("alice/employer"))
        .await?;
    graph
        .insert(NewNode::now("fact", "home", HOME).with_subject("alice/home"))
        .await?;
    graph
        .insert(NewNode::now("fact", "products", PRODUCTS).with_subject("acme/products"))
        .await?;
    let tea = graph
        .insert(NewNode::now("fact", "likes", DELETED).with_subject("carol/likes"))
        .await?;
    graph.relate(&alice, &acme, "works_at").await?;

    clock.set(Millis(T0 + HOUR));
    graph
        .supersede(
            &employer,
            NewNode::now("fact", "employer", EMPLOYER_NEW).with_subject("alice/employer"),
        )
        .await?;
    graph
        .ingest_episode(
            vec![NewNode::now("episode", "standup", EPISODE)],
            Vec::new(),
        )
        .await?;

    clock.set(Millis(T0 + 2 * HOUR));
    delete_subjects(&graph, &keys, &[carol, tea], &["carol", "carol/likes"]).await?;

    clock.set(Millis(T0 + 3 * HOUR));
    let mut page = NewNode::entity("person", "Alice");
    page.content = format!("{EMPLOYER_NEW}. {HOME}.");
    graph.upsert_by(page).await?;

    graph.truncate_wal().await?;
    Ok(())
}

/// The steps of `liamd delete`, run through the library calls it uses.
async fn delete_subjects(
    graph: &DefaultGraph,
    keys: &KeyRegistry,
    nodes: &[NodeId],
    subjects: &[&str],
) -> anyhow::Result<()> {
    const JOB: &str = "compat-delete";
    let mut key_ids = Vec::new();
    for subject in subjects {
        key_ids.extend(graph.key_groups_of_subject(subject, None, false).await?);
    }
    let mut event_ids = Vec::new();
    for node in nodes {
        for event in graph.node_event_ids(node, EventRole::Origin).await? {
            event_ids.push(event.event_id);
        }
    }
    let target = graph
        .resolve_target(&LineageTarget {
            job_id: JOB.to_owned(),
            event_ids: event_ids.clone(),
            key_ids: key_ids.clone(),
            ..LineageTarget::default()
        })
        .await?;
    for key in &key_ids {
        keys.begin_destroy(key)?;
    }
    graph
        .record_deletion(&DeletionRecord::Recorded {
            job_id: JOB.to_owned(),
            event_ids,
            key_ids: key_ids.clone(),
        })
        .await?;
    for key in key_ids {
        keys.finish_destroy(&key)?;
        graph
            .record_deletion(&DeletionRecord::KeyDestroyed { key_id: key })
            .await?;
    }
    graph.purge(&target).await?;
    graph.scrub().await?;
    Ok(())
}

async fn rows(db: &libsql::Connection, query: &str) -> Vec<(String, i64)> {
    let mut found = db.query(query, ()).await.unwrap();
    let mut out = Vec::new();
    while let Some(row) = found.next().await.unwrap() {
        out.push((
            row.get::<String>(0).unwrap(),
            row.get::<i64>(1).unwrap_or(0),
        ));
    }
    out
}

/// The texts of the facts a search for `text` finds as of `as_of`.
async fn fact_texts(
    graph: &DefaultGraph,
    text: &str,
    as_of: Millis,
) -> Result<Vec<String>, Vec<String>> {
    let query = Query::text(text).with_kind("fact").with_as_of(as_of);
    let hits = graph
        .query(&query)
        .await
        .map_err(|error| vec![format!("search for {text:?} failed: {error}")])?;
    Ok(hits
        .iter()
        .map(|hit| hit.retrieved.as_text().to_owned())
        .collect())
}

/// Opens the store and log in `dir`, a copy that may be written to, and lists
/// every way it differs from what `generate` writes.
async fn check_store(dir: &Path) -> Result<(), Vec<String>> {
    restrict_key(dir);
    let graph = open_graph(dir, &SYSTEM_CLOCK)
        .await
        .map_err(|error| vec![format!("could not open the store: {error:#}")])?;
    let mut found = Vec::new();

    let employers_then = fact_texts(&graph, "employer", BEFORE_SUPERSEDE).await?;
    if employers_then != [EMPLOYER_OLD] {
        found.push(format!(
            "as_of mismatch: expected [{EMPLOYER_OLD:?}], read {employers_then:?}"
        ));
    }
    for (_, expected) in LIVE_FACTS {
        if !fact_texts(&graph, expected, AFTER_ALL)
            .await?
            .contains(&expected.to_owned())
        {
            found.push(format!("missing live fact: {expected}"));
        }
    }
    drop(graph);

    let db = libsql::Builder::new_local(dir.join("liam.db"))
        .build()
        .await
        .map_err(|error| vec![format!("could not read the database: {error}")])?
        .connect()
        .map_err(|error| vec![format!("could not read the database: {error}")])?;

    let live: Vec<String> = rows(
        &db,
        &format!(
            "SELECT content, 0 FROM nodes WHERE kind = 'fact' AND {LIVE_NODE} ORDER BY content"
        ),
    )
    .await
    .into_iter()
    .map(|(content, _)| content)
    .collect();
    for content in live {
        if !LIVE_FACTS.iter().any(|(_, expected)| *expected == content) {
            found.push(format!("unexpected live fact: {content}"));
        }
    }
    let kinds = rows(
        &db,
        "SELECT kind, COUNT(*) FROM nodes GROUP BY kind ORDER BY kind",
    )
    .await;
    if kinds != NODES_BY_KIND.map(|(kind, count)| (kind.to_owned(), count)) {
        found.push(format!("node counts by kind differ: {kinds:?}"));
    }
    let edge_kinds = rows(
        &db,
        "SELECT type, COUNT(*) FROM edges GROUP BY type ORDER BY type",
    )
    .await;
    if edge_kinds != EDGES_BY_TYPE.map(|(kind, count)| (kind.to_owned(), count)) {
        found.push(format!("edge counts by type differ: {edge_kinds:?}"));
    }
    let linked = rows(
        &db,
        "SELECT s.subject || '>' || d.subject, 0 FROM edges e
         JOIN nodes s ON s.id = e.src JOIN nodes d ON d.id = e.dst WHERE e.type = 'works_at'",
    )
    .await;
    if linked
        .iter()
        .map(|(link, _)| link.as_str())
        .collect::<Vec<_>>()
        != ["alice>acme"]
    {
        found.push(format!("edge mismatch: works_at links {linked:?}"));
    }
    let episodes = rows(&db, "SELECT content, 0 FROM nodes WHERE kind = 'episode'").await;
    if episodes
        .iter()
        .map(|(text, _)| text.as_str())
        .collect::<Vec<_>>()
        != [EPISODE]
    {
        found.push(format!("episode mismatch: {episodes:?}"));
    }
    let carol = rows(
        &db,
        "SELECT id, 0 FROM nodes WHERE LOWER(label || content || COALESCE(subject, '')) LIKE '%carol%'",
    )
    .await;
    if !carol.is_empty() {
        found.push(format!("{} nodes still mention carol", carol.len()));
    }

    if found.is_empty() {
        Ok(())
    } else {
        Err(found)
    }
}

/// Replaces the store in `dir` with one replayed from its log.
async fn rebuild_store(dir: &Path) -> anyhow::Result<()> {
    restrict_key(dir);
    for suffix in ["", "-wal", "-shm"] {
        let _ = std::fs::remove_file(dir.join(format!("liam.db{suffix}")));
    }
    let (log, _keys) = open_log(dir)?;
    let graph = DefaultGraph::open(&database(dir), GraphConfig::new(DIMS)).await?;
    graph
        .rebuild_from_log(log, RebuildMode::RequireEmpty)
        .await?;
    Ok(())
}

fn copy_dir(from: &Path, to: &Path) {
    std::fs::create_dir_all(to).unwrap();
    for entry in std::fs::read_dir(from).unwrap() {
        let entry = entry.unwrap();
        let target = to.join(entry.file_name());
        if entry.file_type().unwrap().is_dir() {
            copy_dir(&entry.path(), &target);
        } else {
            std::fs::copy(entry.path(), target).unwrap();
        }
    }
}

fn committed_copy() -> tempfile::TempDir {
    let temp = tempfile::tempdir().unwrap();
    copy_dir(&committed_dir(), temp.path());
    temp
}

async fn sql(dir: &Path, statement: &str) {
    let db = libsql::Builder::new_local(dir.join("liam.db"))
        .build()
        .await
        .unwrap();
    db.connect().unwrap().execute(statement, ()).await.unwrap();
}

async fn entry(decision: Decision, committed: &Path, regen_out: &Path) -> Result<(), String> {
    match decision {
        Decision::Check => {
            let temp = tempfile::tempdir().unwrap();
            copy_dir(committed, temp.path());
            check_store(temp.path())
                .await
                .map_err(|found| found.join("\n"))
        }
        Decision::Regenerate => {
            generate(regen_out)
                .await
                .map_err(|error| format!("{error:#}"))?;
            Err(format!(
                "wrote a fresh fixture to {out}; review it, then run: \
                 cp -R {out}/. {committed}/",
                out = regen_out.display(),
                committed = committed.display()
            ))
        }
        Decision::Refuse => Err(format!("{REGENERATE_VAR} is refused when CI is set")),
    }
}

fn mismatches(result: Result<(), Vec<String>>) -> String {
    result
        .expect_err("the check must report a difference")
        .join("\n")
}

#[tokio::test]
async fn the_committed_store_opens_with_the_current_code() {
    // Arrange
    let regen = std::env::var(REGENERATE_VAR).ok();
    let ci = std::env::var("CI").ok();
    let decision = regen_decision(regen.as_deref(), ci.as_deref());

    // Act
    let result = entry(decision, &committed_dir(), &regen_out_dir()).await;

    // Assert
    assert_eq!(result, Ok(()));
}

#[tokio::test]
async fn a_store_rebuilt_from_the_committed_log_holds_the_same_values() {
    // Arrange
    let temp = committed_copy();

    // Act
    rebuild_store(temp.path()).await.unwrap();

    // Assert
    assert_eq!(check_store(temp.path()).await, Ok(()));
}

#[tokio::test]
async fn opening_the_committed_store_adds_the_ranking_log_tables() {
    // Arrange
    let temp = committed_copy();

    // Act
    let checked = check_store(temp.path()).await;

    // Assert
    assert_eq!(checked, Ok(()));
    let db = libsql::Builder::new_local(temp.path().join("liam.db"))
        .build()
        .await
        .unwrap()
        .connect()
        .unwrap();
    let tables = rows(
        &db,
        "SELECT name, 0 FROM sqlite_master
         WHERE type = 'table' AND name IN ('ranking_examples', 'ranking_signals')
         ORDER BY name",
    )
    .await;
    let names: Vec<&str> = tables.iter().map(|(name, _)| name.as_str()).collect();
    assert_eq!(names, ["ranking_examples", "ranking_signals"]);
}

#[tokio::test]
async fn a_deleted_fact_row_is_reported_missing() {
    // Arrange
    let temp = committed_copy();
    sql(
        temp.path(),
        "DELETE FROM nodes WHERE content = 'Alice works at Initech'",
    )
    .await;

    // Act
    let found = mismatches(check_store(temp.path()).await);

    // Assert
    assert!(
        found.contains("missing live fact: Alice works at Initech"),
        "{found}"
    );
}

#[tokio::test]
async fn a_changed_superseded_text_is_reported_as_an_as_of_mismatch() {
    // Arrange
    let temp = committed_copy();
    sql(
        temp.path(),
        "UPDATE nodes SET content = 'Alice works at Globex' WHERE content = 'Alice works at Acme'",
    )
    .await;

    // Act
    let found = mismatches(check_store(temp.path()).await);

    // Assert
    assert!(found.contains("as_of mismatch"), "{found}");
}

#[tokio::test]
async fn a_changed_edge_target_is_reported_as_an_edge_mismatch() {
    // Arrange
    let temp = committed_copy();
    sql(
        temp.path(),
        "UPDATE edges SET dst = src WHERE type = 'works_at'",
    )
    .await;

    // Act
    let found = mismatches(check_store(temp.path()).await);

    // Assert
    assert!(found.contains("edge mismatch"), "{found}");
}

#[tokio::test]
async fn a_missing_key_file_stops_the_log_without_making_a_new_key() {
    // Arrange
    let temp = committed_copy();
    std::fs::remove_file(temp.path().join("master.key")).unwrap();

    // Act
    let found = mismatches(check_store(temp.path()).await);

    // Assert
    assert!(found.contains("could not read the key file"), "{found}");
    assert!(!temp.path().join("master.key").exists());
}

#[tokio::test]
async fn a_freshly_generated_fixture_passes_the_check() {
    // Arrange
    let out = tempfile::tempdir().unwrap();
    generate(out.path()).await.unwrap();

    // Act
    let result = entry(Decision::Check, out.path(), &regen_out_dir()).await;

    // Assert
    assert_eq!(result, Ok(()));
}

#[tokio::test]
async fn a_regeneration_writes_outside_the_committed_dir_and_fails() {
    // Arrange
    let out = tempfile::tempdir().unwrap();

    // Act
    let result = entry(Decision::Regenerate, &committed_dir(), out.path()).await;

    // Assert
    let message = result.expect_err("a regeneration never passes");
    assert!(message.contains("cp -R"), "{message}");
    assert!(out.path().join("liam.db").is_file());
    let regen = regen_out_dir();
    assert!(
        regen.ends_with("target/compat-regen"),
        "{}",
        regen.display()
    );
    assert!(!regen.starts_with(committed_dir()));
    assert_ne!(regen, committed_dir());
}

#[tokio::test]
async fn a_refused_regeneration_writes_nothing_and_fails() {
    // Arrange
    let out = tempfile::tempdir().unwrap();

    // Act
    let result = entry(Decision::Refuse, &committed_dir(), out.path()).await;

    // Assert
    assert!(result.is_err());
    assert_eq!(std::fs::read_dir(out.path()).unwrap().count(), 0);
}
