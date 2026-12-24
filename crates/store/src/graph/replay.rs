// SPDX-License-Identifier: Apache-2.0
//! Replay of the event log into the projection: the records past the log
//! cursor are applied once each, in log order.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use futures_util::StreamExt;
use liam_log::envelope::RowKind;
use liam_log::event::{EdgeRow, LogPayload, RowEffect, TombstoneTable, TombstoneTarget};
use liam_log::reader::{LogReader, LogRecord, LogStream};
use liam_log::LogOffset;
use uuid::Uuid;

use super::fact_projection::FactStep;
use super::log_cursor;
use super::logged_plan::Table;
use super::logged_write::{commit_or_abandon, follow_up, project_logged, HeldLog};
use super::projection::{origin_steps, state_steps, steps_for, Step};
use super::reembed::ReembedReport;
use super::rolled_back::{RolledBack, SeenFactWrite, SeenRunWrite};
use super::row_keys::record_row_keys;
use super::Graph;
use crate::backend::{Backend, BackendTx};
use crate::error::{Error, Result};
use crate::value::Value;

const QUARANTINE_SQL: &str = "INSERT INTO log_quarantine (event_id, segment, seg_index, reason, at)
     VALUES (?1, ?2, ?3, ?4, ?5) ON CONFLICT(event_id) DO NOTHING";

/// What one `catch_up` did. The four record counts describe log records only:
/// those that carry no rows to project (`Voided`, `Quarantined`, `DuplicateOf`)
/// only move the cursor and are in no count, including the `Quarantined`
/// records a quarantine appends, and a cancelled event is counted once, as
/// voided or as quarantined.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct CatchUpReport {
    /// Events whose rows were projected, tombstones included.
    pub applied: usize,
    /// Events whose rows the store already held.
    pub already_applied: usize,
    /// Events a later `Voided` record cancelled, or a rolled-back run did. An
    /// event a quarantine cancelled before this build wrote `Quarantined`
    /// records is counted here too, as its void carries no reason.
    pub skipped_voided: usize,
    /// Events the projection refused, recorded in `log_quarantine`, whether it
    /// refused them in this replay or a `Quarantined` record in the log says an
    /// earlier one did.
    pub quarantined: usize,
    /// Replayed nodes from events written before derivations were logged that
    /// the replay marked inferred because they are entity pages.
    pub pages_marked: u64,
    /// The re-embed pass that follows the replay, which covers every live
    /// node without a vector, not only the replayed ones.
    pub reembedded: ReembedReport,
}

/// What a replay gathers while it goes, beyond the report.
#[derive(Default)]
struct Progress {
    /// The last `Voided` a quarantine appended, which the cursor passes at the end.
    last_void: Option<LogOffset>,
    /// Nodes from events that carry no derivation.
    legacy_nodes: Vec<String>,
}

/// What became of one record.
enum Outcome {
    Applied,
    AlreadyApplied,
    Voided,
    Quarantined,
    /// A record that carries no rows.
    Passed,
}

impl CatchUpReport {
    fn count(&mut self, outcome: Outcome) {
        match outcome {
            Outcome::Applied => self.applied += 1,
            Outcome::AlreadyApplied => self.already_applied += 1,
            Outcome::Voided => self.skipped_voided += 1,
            Outcome::Quarantined => self.quarantined += 1,
            Outcome::Passed => {}
        }
    }
}

impl<B: Backend> Graph<B> {
    /// Applies the log records the store has not accounted for, up to the
    /// writer's last acknowledged record. A refused event is quarantined and
    /// replay goes on past it; a backend error stops replay with the cursor on
    /// the last record that was accounted for, so a retry resumes from there.
    /// Holds the log lock while it replays, as a write does, and refuses a
    /// poisoned log, whose tail is unknown until the store is reopened. It then
    /// re-embeds the live nodes with no vector, replayed ones included.
    pub async fn catch_up(&self) -> Result<CatchUpReport> {
        let Some(log) = &self.log else {
            return Ok(CatchUpReport::default());
        };
        let report = {
            let mut held = HeldLog::acquire(log).await?;
            let report = self.replay(&mut held).await?;
            self.restore_kept_vectors(held.head()?).await?;
            report
        };
        Ok(self.reembedded(report).await)
    }

    /// Adds the re-embed pass to a replay's report. The replay has already
    /// committed, so a failed listing must not hide its report.
    pub(super) async fn reembedded(&self, mut report: CatchUpReport) -> CatchUpReport {
        // A replay closes and removes nodes without going through the writes
        // that keep the signature index current.
        if let Err(error) = self.reload_quant_index().await {
            tracing::error!(%error, "signature index not reloaded after the replay");
        }
        match self.reembed_missing().await {
            Ok(reembedded) => report.reembedded = reembedded,
            Err(error) => {
                tracing::error!(%error, "re-embed pass skipped, the nodes could not be listed")
            }
        }
        report
    }

    /// The replay itself, for a caller that already holds the log lock.
    pub(super) async fn replay(&self, held: &mut HeldLog) -> Result<CatchUpReport> {
        let cursor = log_cursor::read(&self.backend)
            .await?
            .and_then(|cursor| cursor.last);
        let Some(head) = held.head()?.filter(|head| cursor.is_none_or(|c| c < *head)) else {
            return Ok(CatchUpReport::default());
        };
        let reader = held.reader()?;
        // A `Voided` record follows its target, so the targets are all known
        // before the first record is applied.
        let mut ahead = scan_ahead(reader.scan_through(cursor, head)).await?;
        // A write past the cursor can build on a run's write behind it, so what
        // was rolled back is read from the whole log. The marker can be behind
        // the cursor too, so its absence past it does not make the scan needless.
        if cursor.is_some() {
            ahead.rolled_back = scan_ahead(reader.scan_through(None, head))
                .await?
                .rolled_back;
            self.forget_held_rows(&mut ahead.rolled_back).await?;
        }
        tracing::debug!(
            voided = ahead.voided.len(),
            "replay: void and tombstone records collected"
        );

        let mut report = CatchUpReport::default();
        // Both scans stop at `head`, so the voids a quarantine appends below it
        // are not read back as new work.
        let mut records = reader.scan_through(cursor, head);
        let mut progress = Progress::default();
        while let Some(record) = records.next().await {
            let record = record?;
            let event_id = &record.event.event_id;
            let outcome = if let Some(quarantine) = ahead.quarantined.get(event_id) {
                tracing::info!(
                    event = %event_id,
                    "replay: quarantined event skipped, restoring its log_quarantine row"
                );
                self.record_quarantine(held.log_id, &record, &quarantine.reason, quarantine.at)
                    .await?;
                Outcome::Quarantined
            } else if ahead.voided.contains(event_id) || ahead.rolled_back.skips(&record.event) {
                log_cursor::advance(&self.backend, held.log_id, record.offset).await?;
                tracing::info!(
                    event = %event_id,
                    "replay: voided or rolled-back event skipped; a quarantine an older build wrote carries no reason, so its log_quarantine row is not recreated"
                );
                Outcome::Voided
            } else {
                let Ahead {
                    removed,
                    rolled_back,
                    shredded_nodes,
                    ..
                } = &mut ahead;
                self.replay_event(
                    held,
                    &record,
                    Skipped {
                        removed,
                        shredded_nodes,
                    },
                    rolled_back,
                    &mut progress,
                )
                .await?
            };
            tracing::debug!(event = %event_id, offset = %record.offset, "replay: record accounted for");
            report.count(outcome);
        }
        // Every record the scan covered is accounted for, so the cursor can pass
        // the voids appended behind them, which carry no rows.
        if let Some(void) = progress.last_void {
            log_cursor::advance(&self.backend, held.log_id, void).await?;
        }
        // Whether a node written before derivations were logged was an entity
        // page depends on the mentions edges, which can follow it, so it is
        // worked out once the events are in.
        if !progress.legacy_nodes.is_empty() {
            report.pages_marked =
                crate::migrate::mark_inferred_pages(&self.backend, Some(&progress.legacy_nodes))
                    .await?;
            tracing::info!(
                legacy = progress.legacy_nodes.len(),
                marked = report.pages_marked,
                "replay: nodes from before derivations were logged classified"
            );
        }
        Ok(report)
    }

    /// Keeps as missing only the run rows the store does not hold. A process
    /// that died between the marker and the restore left the run's rows in
    /// place, and the client writes that follow apply to them as logged.
    async fn forget_held_rows(&self, rolled_back: &mut RolledBack) -> Result<()> {
        let mut nodes = Vec::new();
        for id in rolled_back.missing_nodes() {
            if self.holds(&WrittenRow::Node(id)).await? {
                nodes.push(id.to_owned());
            }
        }
        let mut facts = Vec::new();
        for id in rolled_back.missing_facts() {
            if self.holds(&WrittenRow::Fact(id)).await? {
                facts.push(id.to_owned());
            }
        }
        if !nodes.is_empty() || !facts.is_empty() {
            tracing::info!(
                nodes = nodes.len(),
                facts = facts.len(),
                "replay: the store still holds rows of a rolled-back run"
            );
        }
        rolled_back.forget_held(&nodes, &facts);
        Ok(())
    }

    async fn holds(&self, row: &WrittenRow<'_>) -> Result<bool> {
        let (sql, id) = row.exists_query_and_id();
        Ok(!self
            .backend
            .query(sql, &[Value::from(id)])
            .await?
            .is_empty())
    }

    async fn replay_event(
        &self,
        held: &mut HeldLog,
        record: &LogRecord,
        skipped: Skipped<'_>,
        rolled_back: &mut RolledBack,
        progress: &mut Progress,
    ) -> Result<Outcome> {
        let Skipped {
            removed,
            shredded_nodes,
        } = skipped;
        let LogRecord { event, .. } = record;
        let payload = without_dangling_edges(rolled_back.reconcile(event), shredded_nodes);
        let mut steps = rolled_back.relax_moved(steps_for(&payload));
        steps.extend(origin_steps(event, &steps));
        steps.extend(state_steps(event));
        if steps.is_empty() {
            self.pass_record(held.log_id, record).await?;
            return Ok(Outcome::Passed);
        }
        let carried = rolled_back.carried(event);
        let mut tx = self.backend.begin().await?;
        let vector_delete = self.backend.vector_delete_sql();
        let projected = replay_projection(
            &mut *tx,
            &steps,
            &carried,
            record,
            held.log_id,
            removed,
            vector_delete,
        )
        .await;
        match commit_or_abandon(tx, projected).await {
            Ok(outcome) => {
                held.remember(&carried);
                if matches!(outcome, Outcome::Applied) {
                    progress.legacy_nodes.extend(legacy_nodes(&steps));
                }
                Ok(outcome)
            }
            Err(error) if is_refusal(&error) => {
                tracing::warn!(event = %event.event_id, %error, "replay: event refused, quarantining");
                let void = self
                    .quarantine_record(held, record, &error.to_string())
                    .await?;
                progress.last_void = Some(void);
                Ok(Outcome::Quarantined)
            }
            Err(error) => Err(error),
        }
    }

    /// Moves the cursor onto a record that projects nothing. A sealed record
    /// still leaves the key groups of its rows behind.
    async fn pass_record(&self, log_id: Uuid, record: &LogRecord) -> Result<()> {
        if record.row_keys.is_empty() {
            return log_cursor::advance(&self.backend, log_id, record.offset).await;
        }
        let mut tx = self.backend.begin().await?;
        let passed = async {
            record_row_keys(&mut *tx, &record.event.event_id, &record.row_keys).await?;
            log_cursor::advance_in_tx(&mut *tx, log_id, record.offset).await
        }
        .await;
        commit_or_abandon(tx, passed).await
    }

    /// Appends a `Quarantined` for the refused event, so a rebuild from the log
    /// skips it as this store does and restores the reason, then records the
    /// refusal and moves the cursor onto the event in one transaction. Returns
    /// the record's offset.
    async fn quarantine_record(
        &self,
        held: &mut HeldLog,
        record: &LogRecord,
        reason: &str,
    ) -> Result<LogOffset> {
        let event = &record.event;
        let at = self.clock.now().0;
        let void = follow_up(
            event,
            LogPayload::Quarantined {
                target_event_id: event.event_id.clone(),
                reason: reason.to_owned(),
                at,
            },
        );
        let void_offset = match held.append(void).await {
            Ok(void_offset) => void_offset,
            Err(error) => {
                held.set_poisoned(true);
                tracing::error!(%error, "could not void a refused event, the log is poisoned until reopen");
                return Err(error);
            }
        };
        held.reconcile(&[]);
        self.record_quarantine(held.log_id, record, reason, at)
            .await?;
        Ok(void_offset)
    }

    /// Writes the `log_quarantine` row for `record`'s event and moves the cursor
    /// onto it in one transaction. A row already there is kept.
    async fn record_quarantine(
        &self,
        log_id: Uuid,
        record: &LogRecord,
        reason: &str,
        at: i64,
    ) -> Result<()> {
        let LogRecord { offset, event, .. } = record;
        let mut tx = self.backend.begin().await?;
        let (segment, index) = log_cursor::offset_to_values(*offset)?;
        let recorded = async {
            let params = [
                event.event_id.as_str().into(),
                segment,
                index,
                reason.into(),
                at.into(),
            ];
            tx.execute(QUARANTINE_SQL, &params).await?;
            log_cursor::advance_in_tx(&mut *tx, log_id, *offset).await
        }
        .await;
        commit_or_abandon(tx, recorded).await
    }
}

/// Projects an event whose rows the store does not hold yet, or passes one it
/// already holds, and moves the cursor onto it, all inside `tx`.
async fn replay_projection(
    tx: &mut dyn BackendTx,
    steps: &[Step],
    carried: &[([u8; 32], String)],
    record: &LogRecord,
    log_id: Uuid,
    removed: &Removed,
    vector_delete: Option<&str>,
) -> Result<Outcome> {
    let LogRecord { offset, event, .. } = record;
    record_row_keys(tx, &event.event_id, &record.row_keys).await?;
    let rows = written_rows(steps);
    if rows.is_empty() {
        // Only removals: there is no row to look for, and running them again
        // is harmless.
        let event_id = &event.event_id;
        project_logged(tx, steps, carried, event_id, log_id, *offset, vector_delete).await?;
        return Ok(Outcome::Applied);
    }
    // A row a later tombstone removes may be gone from a store that is ahead of
    // its cursor, so it says nothing about whether the rest of the event
    // landed. Only when every row is removed later do they decide.
    let (kept, doomed): (Vec<_>, Vec<_>) = rows.into_iter().partition(|row| !removed.takes(row));
    let deciding = if kept.is_empty() { doomed } else { kept };
    let held = rows_held(tx, &deciding).await?;
    if held == deciding.len() {
        // The store may hold the rows of an event it never indexed, as a
        // backfill that stopped after its append leaves them.
        let event_id = &event.event_id;
        project_logged(tx, &[], carried, event_id, log_id, *offset, vector_delete).await?;
        return Ok(Outcome::AlreadyApplied);
    }
    if held > 0 {
        return Err(Error::PartlyApplied(event.event_id.clone()));
    }
    let event_id = &event.event_id;
    project_logged(tx, steps, carried, event_id, log_id, *offset, vector_delete).await?;
    Ok(Outcome::Applied)
}

/// What a replay range holds besides the events to apply.
#[derive(Default)]
pub(super) struct Ahead {
    /// The ids of the events a `Voided` or `Quarantined` record cancels.
    pub(super) voided: HashSet<String>,
    /// Why the store refused the events a `Quarantined` record cancels.
    pub(super) quarantined: HashMap<String, Quarantine>,
    /// The rows named by the tombstones that ran, so a voided one is left out.
    pub(super) removed: Removed,
    /// The runs a `RunRolledBack` record cancels.
    pub(super) rolled_back: RolledBack,
    /// Nodes whose key group is destroyed, so an edge to one cannot be applied.
    pub(super) shredded_nodes: HashSet<String>,
    /// The key groups, by event, a delete job committed to destroying and did
    /// not cancel. The other rows of such an event are untouched.
    pub(super) deleted_rows: HashMap<String, HashSet<String>>,
}

/// What a replay leaves out of the records it applies.
struct Skipped<'a> {
    removed: &'a Removed,
    shredded_nodes: &'a HashSet<String>,
}

/// The key groups, by event, that a delete job committed to destroying, read
/// from the log up to `head`.
pub(super) async fn deletion_ledger(
    reader: Arc<dyn LogReader>,
    head: Option<LogOffset>,
) -> Result<HashMap<String, HashSet<String>>> {
    let Some(head) = head else {
        return Ok(HashMap::new());
    };
    Ok(scan_ahead(reader.scan_through(None, head))
        .await?
        .deleted_rows)
}

/// Drops the edges that end at a shredded node, which the store does not hold,
/// so a rebuild after a delete violates no foreign key.
fn without_dangling_edges(payload: LogPayload, shredded: &HashSet<String>) -> LogPayload {
    let dangling = |edge: &EdgeRow| shredded.contains(&edge.src) || shredded.contains(&edge.dst);
    match payload {
        LogPayload::EdgeWrite(edge) if dangling(&edge) => LogPayload::EpisodeBatch(Vec::new()),
        LogPayload::EpisodeBatch(mut effects) => {
            effects.retain(|effect| match effect {
                RowEffect::Edge(edge) => !dangling(edge),
                RowEffect::Node(_) => true,
            });
            LogPayload::EpisodeBatch(effects)
        }
        other => other,
    }
}

/// A refusal a `Quarantined` record carries.
pub(super) struct Quarantine {
    reason: String,
    at: i64,
}

/// Rows named by a tombstone. Ids are never reused, so once the tombstone has
/// run a row it names is gone for good.
#[derive(Default)]
pub(super) struct Removed {
    pub(super) nodes: HashSet<String>,
    edges: HashSet<String>,
}

impl Removed {
    fn add(&mut self, target: &TombstoneTarget) {
        match target.table {
            TombstoneTable::Nodes => self.nodes.insert(target.id.clone()),
            TombstoneTable::Edges => self.edges.insert(target.id.clone()),
            // No event writes a community row, so none is looked for.
            TombstoneTable::NodeCommunity => false,
        };
    }

    /// Whether the tombstones remove the row: a node it names, an edge it
    /// names, or an edge that ends at a node it names.
    fn takes(&self, row: &WrittenRow<'_>) -> bool {
        match row {
            WrittenRow::Node(id) => self.nodes.contains(*id),
            WrittenRow::Edge(edge) => {
                self.edges.contains(&edge.id)
                    || self.nodes.contains(&edge.src)
                    || self.nodes.contains(&edge.dst)
            }
            WrittenRow::Fact(_) | WrittenRow::Summary(_) => false,
        }
    }
}

pub(super) async fn scan_ahead(mut records: LogStream) -> Result<Ahead> {
    let mut voided = HashSet::new();
    let mut quarantined = HashMap::new();
    let mut tombstones = Vec::new();
    let mut markers = Vec::new();
    let mut fact_writes = Vec::new();
    let mut run_writes = Vec::new();
    let mut shredded_nodes = HashSet::new();
    let mut recorded = Vec::new();
    let mut cancelled = HashSet::new();
    while let Some(record) = records.next().await {
        let record = record?;
        shredded_nodes.extend(
            record
                .row_keys
                .iter()
                .filter(|row| row.kind == RowKind::Node && record.shredded.contains(&row.key_id))
                .map(|row| row.row_id.clone()),
        );
        let event = record.event;
        fact_writes.extend(SeenFactWrite::of(&event));
        run_writes.extend(SeenRunWrite::of(&event));
        match event.payload {
            LogPayload::Voided { target_event_id } => {
                voided.insert(target_event_id);
            }
            LogPayload::Quarantined {
                target_event_id,
                reason,
                at,
            } => {
                voided.insert(target_event_id.clone());
                quarantined.insert(target_event_id, Quarantine { reason, at });
            }
            LogPayload::Tombstone(targets) => tombstones.push((event.event_id, targets)),
            LogPayload::RunRolledBack { run_id } => markers.push((event.event_id, run_id)),
            LogPayload::DeletionRecorded {
                job_id,
                event_ids,
                key_ids,
                ..
            } => recorded.push((job_id, event_ids, key_ids)),
            LogPayload::DeletionCancelled { job_id } => {
                cancelled.insert(job_id);
            }
            _ => {}
        }
    }
    let mut deleted_rows: HashMap<String, HashSet<String>> = HashMap::new();
    for (_, event_ids, key_ids) in recorded
        .into_iter()
        .filter(|(job_id, ..)| !cancelled.contains(job_id))
    {
        for event_id in event_ids {
            deleted_rows
                .entry(event_id)
                .or_default()
                .extend(key_ids.iter().cloned());
        }
    }
    let mut removed = Removed::default();
    tombstones
        .iter()
        .filter(|(event_id, _)| !voided.contains(event_id))
        .flat_map(|(_, targets)| targets)
        .for_each(|target| removed.add(target));
    let runs = markers
        .into_iter()
        .filter(|(event_id, _)| !voided.contains(event_id))
        .map(|(_, run_id)| run_id)
        .collect();
    let rolled_back = RolledBack::new(runs, &fact_writes, run_writes, &voided);
    Ok(Ahead {
        voided,
        quarantined,
        removed,
        rolled_back,
        shredded_nodes,
        deleted_rows,
    })
}

/// Hands `visit` the payload of every record up to `head` that no `Voided`
/// record cancels, in log order. Takes the reader and head, not the held log,
/// so a future that calls it stays `Send`.
pub(super) async fn for_each_unvoided(
    reader: Arc<dyn LogReader>,
    head: Option<LogOffset>,
    mut visit: impl FnMut(LogPayload),
) -> Result<()> {
    for_each_logged(reader, head, false, |payload, _| visit(payload)).await
}

/// Like `for_each_unvoided`, but hands over what a replay applies: writes of
/// rolled-back runs are left out and later writes are reconciled with that.
/// `visit` also gets the ids of the edges reconciliation has moved.
pub(super) async fn for_each_replayed(
    reader: Arc<dyn LogReader>,
    head: Option<LogOffset>,
    visit: impl FnMut(LogPayload, &HashSet<String>),
) -> Result<()> {
    for_each_logged(reader, head, true, visit).await
}

async fn for_each_logged(
    reader: Arc<dyn LogReader>,
    head: Option<LogOffset>,
    replayed: bool,
    mut visit: impl FnMut(LogPayload, &HashSet<String>),
) -> Result<()> {
    let Some(head) = head else {
        return Ok(());
    };
    let mut ahead = scan_ahead(reader.scan_through(None, head)).await?;
    let mut records = reader.scan_through(None, head);
    while let Some(record) = records.next().await {
        let event = record?.event;
        if ahead.voided.contains(&event.event_id) {
            continue;
        }
        if replayed && ahead.rolled_back.skips(&event) {
            continue;
        }
        let payload = if replayed {
            ahead.rolled_back.reconcile(&event)
        } else {
            event.payload
        };
        visit(
            without_dangling_edges(payload, &ahead.shredded_nodes),
            ahead.rolled_back.moved_edges(),
        );
    }
    Ok(())
}

/// The rows a payload writes, in order.
pub(super) fn row_effects(payload: LogPayload) -> Vec<RowEffect> {
    match payload {
        LogPayload::NodeWrite(row) => vec![RowEffect::Node(row)],
        LogPayload::EdgeWrite(row) => vec![RowEffect::Edge(row)],
        LogPayload::EpisodeBatch(effects) => effects,
        LogPayload::Tombstone(_)
        | LogPayload::DuplicateOf { .. }
        | LogPayload::Voided { .. }
        | LogPayload::Quarantined { .. }
        | LogPayload::FactWrite { .. }
        | LogPayload::RunRolledBack { .. }
        | LogPayload::DerivedArtifact(_)
        | LogPayload::DerivedArtifactClosed { .. }
        | LogPayload::AccessBatch { .. }
        | LogPayload::Feedback { .. }
        | LogPayload::TierMove { .. }
        | LogPayload::Sealed(_)
        | LogPayload::KeyDestroyed { .. }
        | LogPayload::DeletionRecorded { .. }
        | LogPayload::LineageRemoval { .. }
        | LogPayload::DeletionCancelled { .. } => Vec::new(),
    }
}

/// The nodes the steps write whose event predates logged derivations.
fn legacy_nodes(steps: &[Step]) -> impl Iterator<Item = String> + '_ {
    steps.iter().filter_map(|step| match step {
        Step::Node(row) if row.derivation.is_none() => Some(row.id.clone()),
        _ => None,
    })
}

/// A row the steps insert.
enum WrittenRow<'a> {
    Node(&'a str),
    Edge(&'a EdgeRow),
    Fact(&'a str),
    Summary(&'a str),
}

impl WrittenRow<'_> {
    fn exists_query_and_id(&self) -> (&'static str, &str) {
        match self {
            WrittenRow::Node(id) => (Table::Nodes.exists_query(), id),
            WrittenRow::Edge(edge) => (Table::Edges.exists_query(), &edge.id),
            WrittenRow::Fact(id) => ("SELECT 1 FROM facts WHERE id = ?1", id),
            WrittenRow::Summary(id) => ("SELECT 1 FROM summaries WHERE id = ?1", id),
        }
    }
}

/// Every row the steps insert, read from the same steps the projection runs so
/// the rows checked are the rows written.
fn written_rows(steps: &[Step]) -> Vec<WrittenRow<'_>> {
    steps
        .iter()
        .filter_map(|step| match step {
            Step::Node(row) => Some(WrittenRow::Node(&row.id)),
            Step::Edge(row) | Step::GuardedEdge(row) => Some(WrittenRow::Edge(row)),
            Step::Fact(FactStep::Insert(row)) => Some(WrittenRow::Fact(&row.id)),
            Step::Summary(artifact) => Some(WrittenRow::Summary(&artifact.artifact_id)),
            Step::Close { .. }
            | Step::NodeEvent { .. }
            | Step::Remove(_)
            | Step::Lineage { .. }
            | Step::Quant { .. }
            | Step::Requant { .. }
            | Step::Usage { .. }
            | Step::Feedback(_)
            | Step::Tier { .. }
            | Step::Fact(_)
            // It may be left out, so it says nothing about whether the event landed.
            | Step::MovedEdge(_)
            | Step::MoveMentions { .. }
            | Step::SummaryClose { .. }
            | Step::Purge(_)
            | Step::SummaryEmbedding { .. } => None,
        })
        .collect()
}

/// How many of `rows` the store holds, live or superseded.
async fn rows_held(tx: &mut dyn BackendTx, rows: &[WrittenRow<'_>]) -> Result<usize> {
    let mut held = 0;
    for row in rows {
        let (sql, id) = row.exists_query_and_id();
        if !tx.query(sql, &[Value::from(id)]).await?.is_empty() {
            held += 1;
        }
    }
    Ok(held)
}

/// A refusal is the projection's own verdict on the event, so replaying it
/// again refuses again; anything else may be a passing backend fault.
fn is_refusal(error: &Error) -> bool {
    matches!(
        error,
        Error::RelateRefused(_)
            | Error::NodeNotFound(_)
            | Error::Constraint(_)
            | Error::PartlyApplied(_)
            | Error::CorruptFactState(_)
            | Error::UnknownDerivation(_)
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_the_projections_own_verdicts_are_refusals() {
        // Arrange
        let refusals = [
            Error::RelateRefused("target node n is not live".into()),
            Error::NodeNotFound("n".into()),
            Error::Constraint("FOREIGN KEY constraint failed".into()),
            Error::PartlyApplied("event-1".into()),
        ];
        let transient = [
            Error::Backend("database is locked".into()),
            Error::ConcurrentWrite,
            Error::CorruptLogState("log_cursor holds the offset -1".into()),
            Error::LogPoisoned,
        ];

        // Act
        let verdicts = |errors: &[Error]| errors.iter().map(is_refusal).collect::<Vec<_>>();

        // Assert
        assert_eq!(verdicts(&refusals), [true; 4]);
        assert_eq!(verdicts(&transient), [false; 4]);
    }
}
