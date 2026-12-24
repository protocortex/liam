// SPDX-License-Identifier: Apache-2.0
//! Rebuilding the projection from the event log alone, and checking the result
//! row by row against what the log says should be live.

use std::collections::{BTreeSet, HashMap, HashSet};

use liam_log::event::{EdgeRow, LogPayload, NodeRow, RowEffect, TombstoneTable};
use liam_log::hash::{edge_row_hash, node_row_hash};
use uuid::Uuid;

use super::kept_vectors;
use super::log_cursor;
use super::log_open::hash_of;
use super::logged_write::{commit_or_abandon, HeldLog, SharedLog};
use super::projection::{moved_mention, moves_mentions};
use super::replay::{deletion_ledger, for_each_replayed, row_effects, CatchUpReport};
use super::{opt_string, row_f64, Graph};
use crate::backend::{Backend, BackendTx};
use crate::error::{Error, MismatchSource, Result};
use crate::ids::FOREVER;
use crate::schema::{Clear, DERIVED_TABLES};
use crate::types::relation;
use crate::value::{Row, Value};

/// What a rebuild does with rows the projection already holds. A mode that
/// clears the projection refuses first, under the log lock, whatever it would
/// destroy that the log cannot give back.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RebuildMode {
    /// Refuses a projection that holds any row.
    RequireEmpty,
    /// Clears the projection only when its live rows are exactly what the log
    /// says should be live, and otherwise refuses with it untouched. A store
    /// that is merely behind the log differs, so it is refused too.
    ResetChecked,
    /// Clears the projection and trusts the log over it: rows the log does not
    /// record are dropped. It still refuses to wipe rows for an empty log, or to
    /// take on a different log than the one the store was built from.
    Replace,
}

/// What a rebuild does with the vectors the projection already holds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RebuildVectors {
    /// Drops them, and the re-embed pass makes them again.
    Reembed,
    /// Puts back the vector, signature and summary embedding of every node or
    /// summary whose id returns with the same content, so no embedder is
    /// needed. It refuses, before changing anything, vectors of another width
    /// than `embedding_dims`.
    Keep,
}

/// What one successful rebuild did. A mismatch is an error, never a report.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct RebuildReport {
    /// The replay of the whole log, including the re-embed pass.
    pub replayed: CatchUpReport,
    /// Live nodes after the rebuild.
    pub live_nodes: usize,
    /// Live edges after the rebuild.
    pub live_edges: usize,
    /// Node vectors a `Keep` rebuild put back, zero when a replay that stopped
    /// short of the log head left them stashed for the next catch-up.
    pub kept_vectors: usize,
}

/// The sorted hashes of the live rows, with how many are nodes and edges, and
/// the id of every fact version, which the log also names.
struct LiveRows {
    hashes: Vec<[u8; 32]>,
    facts: BTreeSet<String>,
    nodes: usize,
    edges: usize,
}

/// What the log alone says the projection holds: the same two views.
struct LoggedState {
    hashes: Vec<[u8; 32]>,
    facts: BTreeSet<String>,
}

/// The hashes, and the rows they stand for, an event carried.
const HASH_OF_EVENT_SQL: &str =
    "SELECT content_hash, row_ids FROM log_hash_index WHERE first_event_id = ?1";

const NODE_KEYS_OF_EVENT_SQL: &str = "SELECT node_id, key_id FROM node_keys WHERE source = ?1";

const LIVE_EDGES_OF_NODE_SQL: &str = concat!(
    "SELECT id, src, dst, type, attributes, tx_from, tx_to FROM edges ",
    "WHERE tx_to = ?1 AND (src = ?2 OR dst = ?2)"
);

const LIVE_PAGES_OF_KEY_SQL: &str =
    "SELECT n.id, n.kind, n.label, n.content, n.producer, n.attributes, n.scope, n.subject,
            n.confidence, n.valid_from, n.valid_until, n.tx_from, n.tx_to, n.derivation
     FROM nodes n JOIN derived_keys d ON d.row_id = n.id AND d.row_kind = 'page_text'
     WHERE n.tx_to = ?1 AND d.key_id = ?2";

/// The columns `stored_node` and `stored_edge` read, in their order.
pub(super) const NODE_COLUMNS: &str = "id, kind, label, content, producer, attributes, scope, \
     subject, confidence, valid_from, valid_until, tx_from, tx_to, derivation";
pub(super) const EDGE_COLUMNS: &str = "id, src, dst, type, attributes, tx_from, tx_to";

impl<B: Backend> Graph<B> {
    /// The sorted multiset of canonical row hashes of every live node and edge.
    pub async fn projection_hash_multiset(&self) -> Result<Vec<[u8; 32]>> {
        Ok(self.live_rows().await?.hashes)
    }

    /// How many live rows the store holds that the log does not account for,
    /// such as rows written before the log existed. `Replace` drops them.
    pub async fn rows_unknown_to_log(&self) -> Result<usize> {
        let log = self.log.as_ref().ok_or(Error::NoEventLog)?;
        let held = HeldLog::acquire(log).await?;
        self.unknown_rows(&held).await
    }

    /// Rebuilds the projection from the start of `log`, verifies it against the
    /// log, and returns the store attached to `log`. A store the mode refuses
    /// is untouched, and one whose replay fails is dropped with the error, so a
    /// store that was not checked never escapes.
    ///
    /// The caller must hold the exclusive store lock and run no `gc` or other
    /// writer for the whole call, as the CLI does: the log lock only orders
    /// logged writes. An interrupted rebuild leaves the store on its log with
    /// the cursor on the last record applied, so `catch_up` resumes it, and
    /// `Replace` starts over. `ResetChecked` refuses such a partial store and
    /// leaves it as it is.
    pub async fn rebuild_from_log(
        self,
        log: SharedLog,
        mode: RebuildMode,
    ) -> Result<(Self, RebuildReport)> {
        self.rebuild_from_log_with(log, mode, RebuildVectors::Reembed)
            .await
    }

    /// `rebuild_from_log` that says what becomes of the stored vectors. An
    /// interrupted `Keep` rebuild leaves them stashed, and the `catch_up` that
    /// reaches the log head puts them back.
    pub async fn rebuild_from_log_with(
        mut self,
        log: SharedLog,
        mode: RebuildMode,
        vectors: RebuildVectors,
    ) -> Result<(Self, RebuildReport)> {
        let report = self.rebuild(&log, mode, vectors).await?;
        self.log = Some(log);
        Ok((self, report))
    }

    async fn rebuild(
        &self,
        log: &SharedLog,
        mode: RebuildMode,
        vectors: RebuildVectors,
    ) -> Result<RebuildReport> {
        let mut held = HeldLog::acquire(log).await?;
        if vectors == RebuildVectors::Keep {
            self.check_kept_width().await?;
        }
        let previous_log = log_cursor::read(&self.backend)
            .await?
            .map(|cursor| cursor.log_id)
            .filter(|id| *id != held.log_id);
        self.check_before_reset(&held, mode, previous_log).await?;
        tracing::info!(?mode, "rebuild: checks passed, resetting the projection");
        self.reset(&mut held, previous_log.is_some(), vectors)
            .await?;
        let replayed = self.replay(&mut held).await?;
        tracing::info!(?replayed, "rebuild: log replayed");
        // The projection starts empty, so the open-time pass that classifies
        // every existing node must not run over the rebuilt rows.
        crate::migrate::record_derivation_backfill(
            &self.backend,
            self.clock.now(),
            replayed.pages_marked,
        )
        .await?;

        let rebuilt = self.live_rows().await?;
        let expected = log_expected_state(&held).await?;
        verify(MismatchSource::Log, &expected, &rebuilt)?;
        tracing::info!(
            rows = rebuilt.hashes.len() + rebuilt.facts.len(),
            "rebuild: rebuilt rows verified"
        );
        let kept_vectors = self.restore_kept_vectors(held.head()?).await?;
        drop(held);

        Ok(RebuildReport {
            replayed: self.reembedded(replayed).await,
            live_nodes: rebuilt.nodes,
            live_edges: rebuilt.edges,
            kept_vectors,
        })
    }

    /// Refuses, before anything is deleted, a rebuild that would destroy rows
    /// the log cannot give back. `previous_log` is the log the store belonged
    /// to when that is another one.
    async fn check_before_reset(
        &self,
        held: &HeldLog,
        mode: RebuildMode,
        previous_log: Option<Uuid>,
    ) -> Result<()> {
        match mode {
            RebuildMode::RequireEmpty if holds_rows(&self.backend).await? => {
                Err(Error::ProjectionNotEmpty)
            }
            RebuildMode::RequireEmpty => Ok(()),
            RebuildMode::ResetChecked => {
                let expected = log_expected_state(held).await?;
                let stored = self.stored_rows_outside_ledger(held).await?;
                verify(MismatchSource::PriorProjection, &expected, &stored)
            }
            RebuildMode::Replace if !holds_rows(&self.backend).await? => Ok(()),
            RebuildMode::Replace => {
                if let Some(store) = previous_log {
                    return Err(Error::ForeignLogWouldWipe {
                        store,
                        log: held.log_id,
                        rows_unknown_to_log: self.unknown_rows(held).await?,
                    });
                }
                if held.head()?.is_none() {
                    return Err(Error::EmptyLogWouldWipe {
                        rows_unknown_to_log: self.unknown_rows(held).await?,
                    });
                }
                Ok(())
            }
        }
    }

    async fn unknown_rows(&self, held: &HeldLog) -> Result<usize> {
        let known = log_expected_state(held).await?;
        let stored = self.stored_rows_outside_ledger(held).await?;
        let unknown_facts = stored.facts.difference(&known.facts).count();
        Ok(multiset_difference(&stored.hashes, &known.hashes).0 + unknown_facts)
    }

    /// The live rows less the rows a delete job committed to destroying: the
    /// nodes of the recorded events under the recorded key groups, and the
    /// edges that end at them. The log can no longer describe them, so an
    /// unfinished delete is not mistaken for rows the log does not know. They
    /// are found by the plain hash index, which a delete purges last.
    async fn stored_rows_outside_ledger(&self, held: &HeldLog) -> Result<LiveRows> {
        let mut rows = self.live_rows().await?;
        let ledger = deletion_ledger(held.reader()?, held.head()?).await?;
        self.expect_blank_pages(&mut rows, &ledger).await?;
        for (event_id, key_ids) in ledger {
            let nodes = self.recorded_nodes(&event_id, &key_ids).await?;
            let mut hashes = Vec::new();
            for indexed in self
                .backend
                .query(HASH_OF_EVENT_SQL, &[Value::from(event_id.as_str())])
                .await?
            {
                let row_ids: Vec<String> = serde_json::from_str(&indexed.get_string(1)?)
                    .map_err(|error| Error::CorruptLogState(error.to_string()))?;
                if row_ids.iter().any(|id| nodes.contains(id)) {
                    hashes.push(hash_of(&indexed)?);
                }
            }
            for node_id in &nodes {
                let params = [FOREVER.into(), Value::from(node_id.as_str())];
                for edge in self.backend.query(LIVE_EDGES_OF_NODE_SQL, &params).await? {
                    hashes.push(edge_row_hash(&stored_edge(&edge)?));
                }
            }
            for hash in hashes {
                if let Ok(at) = rows.hashes.binary_search(&hash) {
                    rows.hashes.remove(at);
                }
            }
        }
        Ok(rows)
    }

    /// Counts each live page whose text key a delete recorded as the log now
    /// reads it: the entity's row with no text.
    async fn expect_blank_pages(
        &self,
        rows: &mut LiveRows,
        ledger: &HashMap<String, HashSet<String>>,
    ) -> Result<()> {
        let key_ids: HashSet<&String> = ledger.values().flatten().collect();
        for key_id in key_ids {
            let params = [FOREVER.into(), Value::from(key_id.as_str())];
            for row in self.backend.query(LIVE_PAGES_OF_KEY_SQL, &params).await? {
                let mut page = stored_node(&row)?;
                if let Ok(at) = rows.hashes.binary_search(&node_row_hash(&page)) {
                    rows.hashes.remove(at);
                    page.content.clear();
                    rows.hashes.push(node_row_hash(&page));
                    rows.hashes.sort_unstable();
                }
            }
        }
        Ok(())
    }

    /// The nodes an event wrote under the key groups a delete recorded.
    async fn recorded_nodes(
        &self,
        event_id: &str,
        key_ids: &HashSet<String>,
    ) -> Result<HashSet<String>> {
        let mut nodes = HashSet::new();
        for row in self
            .backend
            .query(NODE_KEYS_OF_EVENT_SQL, &[Value::from(event_id)])
            .await?
        {
            if key_ids.contains(&row.get_string(1)?) {
                nodes.insert(row.get_string(0)?);
            }
        }
        Ok(nodes)
    }

    async fn live_rows(&self) -> Result<LiveRows> {
        let live = [FOREVER.into()];
        let live_nodes = format!("SELECT {NODE_COLUMNS} FROM nodes WHERE tx_to = ?1");
        let live_edges = format!("SELECT {EDGE_COLUMNS} FROM edges WHERE tx_to = ?1");
        let mut hashes = Vec::new();
        for row in self.backend.query(&live_nodes, &live).await? {
            hashes.push(node_row_hash(&stored_node(&row)?));
        }
        let nodes = hashes.len();
        for row in self.backend.query(&live_edges, &live).await? {
            hashes.push(edge_row_hash(&stored_edge(&row)?));
        }
        let edges = hashes.len() - nodes;
        hashes.sort_unstable();
        let mut facts = BTreeSet::new();
        for row in self.backend.query("SELECT id FROM facts", &[]).await? {
            facts.insert(row.get_string(0)?);
        }
        Ok(LiveRows {
            hashes,
            facts,
            nodes,
            edges,
        })
    }

    /// One transaction, so a failure leaves the old projection whole. The dedup
    /// filter is emptied only once the index it mirrors is gone. `adopting`
    /// says the store takes on another log, which also drops what the old one
    /// left behind.
    pub(super) async fn reset(
        &self,
        held: &mut HeldLog,
        adopting: bool,
        vectors: RebuildVectors,
    ) -> Result<()> {
        // The vector table has no cascade, so it goes first. Dropped, it is
        // re-created at the configured width, which a changed embedder may have
        // moved. Kept, it is stashed and emptied in this same transaction, so
        // a crash never leaves vectors deleted without their stash.
        // Re-embedding must also drop a stash an interrupted keeping rebuild
        // left, or its old-model vectors would come back after the replay.
        let vector_statements = match vectors {
            RebuildVectors::Keep => self
                .keep_statements()
                .unwrap_or_else(|| self.backend.vector_reset_statements(self.dims)),
            RebuildVectors::Reembed => self
                .backend
                .vector_reset_statements(self.dims)
                .into_iter()
                .chain(kept_vectors::drop_stash_statements())
                .collect(),
        };
        let statements = vector_statements.into_iter().chain(
            DERIVED_TABLES
                .iter()
                .filter(|(_, clear)| adopting || *clear == Clear::Always)
                .map(|(table, _)| format!("DELETE FROM {table}")),
        );
        let mut tx = self.backend.begin().await?;
        let cleared = async {
            for sql in statements {
                tx.execute(&sql, &[]).await?;
            }
            log_cursor::restart_in_tx(&mut tx, held.log_id).await
        }
        .await;
        commit_or_abandon(tx, cleared).await?;
        held.forget_hashes();
        tracing::info!("rebuild: projection reset, cursor back at the start of the log");
        Ok(())
    }
}

/// Any row at all, superseded ones included.
pub(super) async fn holds_rows<B: Backend>(backend: &B) -> Result<bool> {
    let rows = backend
        .query(
            "SELECT EXISTS(SELECT 1 FROM nodes) OR EXISTS(SELECT 1 FROM edges)
                 OR EXISTS(SELECT 1 FROM facts)",
            &[],
        )
        .await?;
    Ok(rows.first().map(|row| row.get_i64(0)).transpose()? == Some(1))
}

/// The node a stored row holds. The table does not record whether `valid_from`
/// was supplied, so it is hashed as supplied, which is how a log row is hashed
/// when the two are compared.
pub(super) fn stored_node(row: &Row) -> Result<NodeRow> {
    Ok(NodeRow {
        id: row.get_string(0)?,
        kind: row.get_string(1)?,
        label: row.get_string(2)?,
        content: row.get_string(3)?,
        producer: row.get_string(4)?,
        attributes: row.get_string(5)?,
        scope: opt_string(row, 6)?,
        subject: opt_string(row, 7)?,
        confidence: row_f64(row, 8),
        valid_from: row.get_i64(9)?,
        valid_from_supplied: true,
        valid_until: row.get_i64(10)?,
        tx_from: row.get_i64(11)?,
        tx_to: row.get_i64(12)?,
        derivation: Some(row.get_string(13)?),
        basis: Vec::new(),
    })
}

pub(super) fn stored_edge(row: &Row) -> Result<EdgeRow> {
    Ok(EdgeRow {
        id: row.get_string(0)?,
        src: row.get_string(1)?,
        dst: row.get_string(2)?,
        edge_type: row.get_string(3)?,
        attributes: row.get_string(4)?,
        tx_from: row.get_i64(5)?,
        tx_to: row.get_i64(6)?,
    })
}

/// Fails when `found` is not the multiset `expected`, naming how far apart they
/// are even when the counts agree.
fn verify(against: MismatchSource, expected: &LoggedState, found: &LiveRows) -> Result<()> {
    let (missing_rows, unexpected_rows) = multiset_difference(&expected.hashes, &found.hashes);
    let missing = missing_rows + expected.facts.difference(&found.facts).count();
    let unexpected = unexpected_rows + found.facts.difference(&expected.facts).count();
    if missing + unexpected == 0 {
        return Ok(());
    }
    Err(Error::RebuildMismatch {
        against,
        expected: expected.hashes.len() + expected.facts.len(),
        found: found.hashes.len() + found.facts.len(),
        missing,
        unexpected,
    })
}

/// How many entries of the sorted multiset `left` are absent from `right`, and
/// how many of `right` are absent from `left`. A hash held twice counts twice.
fn multiset_difference(left: &[[u8; 32]], right: &[[u8; 32]]) -> (usize, usize) {
    let (mut only_left, mut only_right) = (0, 0);
    let (mut left, mut right) = (left.iter().peekable(), right.iter().peekable());
    while let (Some(l), Some(r)) = (left.peek(), right.peek()) {
        match l.cmp(r) {
            std::cmp::Ordering::Less => {
                only_left += 1;
                left.next();
            }
            std::cmp::Ordering::Greater => {
                only_right += 1;
                right.next();
            }
            std::cmp::Ordering::Equal => {
                left.next();
                right.next();
            }
        }
    }
    (only_left + left.count(), only_right + right.count())
}

/// The sorted multiset of live rows the log alone describes: every event that
/// was not voided, applied in order. It is read from the log's own rows instead
/// of the projection, so it can catch a replay that dropped or invented one.
async fn log_expected_state(held: &HeldLog) -> Result<LoggedState> {
    let mut rows = LoggedRows::default();
    for_each_replayed(held.reader()?, held.head()?, |payload, moved| {
        rows.apply(payload, moved)
    })
    .await?;
    Ok(rows.into_state())
}

/// The ends and type that make another edge a twin.
fn relation_of(row: &EdgeRow) -> (&str, &str, &str) {
    (&row.src, &row.dst, &row.edge_type)
}

/// The rows the log has produced so far, kept as little as the verdict needs:
/// the hash of each live node and each live edge, by id.
#[derive(Default)]
struct LoggedRows {
    /// `None` once the node is closed.
    nodes: HashMap<String, Option<[u8; 32]>>,
    /// `None` once the edge is closed.
    edges: HashMap<String, Option<EdgeRow>>,
    /// The ids of the edges touching each node, so a node's tombstone and a
    /// moved edge's twin check read them without a scan. An edge removed
    /// through its other end or on its own stays listed, and no longer names a
    /// row in `edges`.
    edges_of: HashMap<String, Vec<String>>,
    facts: BTreeSet<String>,
}

impl LoggedRows {
    fn apply(&mut self, payload: LogPayload, moved: &HashSet<String>) {
        match payload {
            LogPayload::Tombstone(targets) => {
                for target in targets {
                    self.remove(target.table, &target.id);
                }
            }
            LogPayload::FactWrite { inserted, .. } => {
                self.facts.extend(inserted.into_iter().map(|row| row.id));
            }
            written => {
                let mut moves = Vec::new();
                for effect in row_effects(written) {
                    match effect {
                        RowEffect::Node(row) => self.add_node(row),
                        RowEffect::Edge(row) if moved.contains(&row.id) => self.add_moved_edge(row),
                        RowEffect::Edge(row) => {
                            if moves_mentions(&row) {
                                moves.push((row.dst.clone(), row.src.clone(), row.tx_from));
                            }
                            self.add_edge(row);
                        }
                    }
                }
                for (from, to, at) in moves {
                    self.move_mentions(&from, &to, at);
                }
            }
        }
    }

    fn add_node(&mut self, mut row: NodeRow) {
        row.valid_from_supplied = true;
        let live = (row.tx_to == FOREVER.0).then(|| node_row_hash(&row));
        self.nodes.insert(row.id, live);
    }

    /// Repeats the guard a replay puts on a moved edge.
    fn add_moved_edge(&mut self, row: EdgeRow) {
        let live_end = |end: &str| matches!(self.nodes.get(end), Some(Some(_)));
        if live_end(&row.src) && live_end(&row.dst) && !self.is_related(&row) {
            self.add_edge(row);
        }
    }

    /// The live edges touching `node`.
    fn live_edges_of<'a>(&'a self, node: &str) -> impl Iterator<Item = &'a EdgeRow> {
        self.edges_of
            .get(node)
            .into_iter()
            .flatten()
            .filter_map(|id| self.edges.get(id)?.as_ref())
    }

    fn is_related(&self, row: &EdgeRow) -> bool {
        self.live_edges_of(&row.src)
            .any(|edge| relation_of(edge) == relation_of(row))
    }

    /// Repeats the move a replay makes of a superseded node's mentions.
    fn move_mentions(&mut self, from: &str, to: &str, at: i64) {
        let mentions: Vec<EdgeRow> = self
            .live_edges_of(from)
            .filter(|edge| edge.src == from && edge.edge_type == relation::MENTIONS)
            .cloned()
            .collect();
        for edge in mentions {
            self.edges.insert(edge.id.clone(), None);
            let moved = moved_mention(&edge, to, at);
            if !self.is_related(&moved) {
                self.add_edge(moved);
            }
        }
    }

    fn add_edge(&mut self, row: EdgeRow) {
        if row.edge_type == relation::SUPERSEDES {
            if let Some(closed) = self.nodes.get_mut(&row.dst) {
                *closed = None;
            }
        }
        for end in [&row.src, &row.dst] {
            self.edges_of
                .entry(end.clone())
                .or_default()
                .push(row.id.clone());
        }
        let id = row.id.clone();
        let live = (row.tx_to == FOREVER.0).then_some(row);
        self.edges.insert(id, live);
    }

    fn remove(&mut self, table: TombstoneTable, id: &str) {
        match table {
            TombstoneTable::Nodes => {
                self.nodes.remove(id);
                for edge in self.edges_of.remove(id).unwrap_or_default() {
                    self.edges.remove(&edge);
                }
            }
            TombstoneTable::Edges => {
                self.edges.remove(id);
            }
            TombstoneTable::NodeCommunity => {}
        }
    }

    fn into_state(self) -> LoggedState {
        let mut hashes: Vec<_> = self
            .nodes
            .into_values()
            .flatten()
            .chain(
                self.edges
                    .into_values()
                    .flatten()
                    .map(|row| edge_row_hash(&row)),
            )
            .collect();
        hashes.sort_unstable();
        LoggedState {
            hashes,
            facts: self.facts,
        }
    }
}
