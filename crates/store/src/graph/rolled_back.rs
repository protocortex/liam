// SPDX-License-Identifier: Apache-2.0
//! The runs a `RunRolledBack` record cancels. A replay skips every write whose
//! source is such a run, and rewrites the later writes that built on its rows so
//! they still apply.

use std::collections::{HashMap, HashSet};

use liam_log::event::{EdgeRow, FactRowEffect, LogEvent, LogPayload, RowEffect};
use liam_log::hash::{content_hashes, edge_row_hash};

use super::projection::Step;
use crate::types::relation;

/// The source prefix of the writes a consolidation run makes; the run id
/// follows it.
pub const RUN_SOURCE_PREFIX: &str = "consolidation:";

/// A fact write seen while scanning, kept as small as the reconciliation needs.
pub(super) struct SeenFactWrite {
    pub event_id: String,
    pub source: String,
    pub closed: Vec<String>,
    /// `(version id, lineage id, key)` of each version, the key being the
    /// subject, predicate and scope the version belongs to.
    pub inserted: Vec<(String, String, String)>,
}

/// What a version's key is made of; a control character cannot occur in any part.
fn key_of(row: &FactRowEffect) -> String {
    format!("{}\u{1f}{}\u{1f}{}", row.subject, row.predicate, row.scope)
}

impl SeenFactWrite {
    pub(super) fn of(event: &LogEvent) -> Option<Self> {
        let LogPayload::FactWrite {
            closed_version_ids,
            inserted,
            ..
        } = &event.payload
        else {
            return None;
        };
        Some(Self {
            event_id: event.event_id.clone(),
            source: event.source.clone(),
            closed: closed_version_ids.clone(),
            inserted: inserted
                .iter()
                .map(|row| (row.id.clone(), row.lineage_id.clone(), key_of(row)))
                .collect(),
        })
    }
}

/// The nodes and edges a run's write inserted, each node with the nodes it
/// superseded.
pub(super) struct SeenRunWrite {
    pub event_id: String,
    pub source: String,
    pub nodes: Vec<(String, Vec<String>)>,
    pub edges: Vec<EdgeRow>,
}

impl SeenRunWrite {
    /// `None` unless a run wrote the event, as only its rows can go missing.
    pub(super) fn of(event: &LogEvent) -> Option<Self> {
        if !event.source.starts_with(RUN_SOURCE_PREFIX) {
            return None;
        }
        let (nodes, edges) = match &event.payload {
            LogPayload::NodeWrite(row) => (vec![(row.id.clone(), Vec::new())], Vec::new()),
            LogPayload::EdgeWrite(row) => (Vec::new(), vec![row.clone()]),
            LogPayload::EpisodeBatch(effects) => (
                effects
                    .iter()
                    .filter_map(|effect| match effect {
                        RowEffect::Node(row) => {
                            Some((row.id.clone(), superseded_by(effects, &row.id)))
                        }
                        RowEffect::Edge(_) => None,
                    })
                    .collect(),
                effects
                    .iter()
                    .filter_map(|effect| match effect {
                        RowEffect::Edge(edge) => Some(edge.clone()),
                        RowEffect::Node(_) => None,
                    })
                    .collect(),
            ),
            _ => return None,
        };
        Some(Self {
            event_id: event.event_id.clone(),
            source: event.source.clone(),
            nodes,
            edges,
        })
    }
}

/// The nodes the `supersedes` edges of `node` close, in the order of the edges.
fn superseded_by(effects: &[RowEffect], node: &str) -> Vec<String> {
    effects
        .iter()
        .filter_map(|effect| match effect {
            RowEffect::Edge(edge) if edge.edge_type == relation::SUPERSEDES && edge.src == node => {
                Some(edge.dst.clone())
            }
            _ => None,
        })
        .collect()
}

#[derive(Default)]
pub(super) struct RolledBack {
    runs: HashSet<String>,
    /// Fact versions that skipped writes would have inserted, with the
    /// versions each of those writes closed.
    missing: HashMap<String, Vec<String>>,
    /// Lineages that skipped writes would have created, each with the later
    /// versions that are missing only because the lineage is.
    lineages: HashMap<String, Vec<String>>,
    /// Nodes that skipped writes would have inserted, with the nodes each of
    /// them would have superseded.
    missing_nodes: HashMap<String, Vec<String>>,
    /// The edges skipped writes would have inserted, by the id of the write.
    run_edges: HashMap<String, Vec<EdgeRow>>,
    /// Edges written under other ends or another event than they were logged
    /// with, which a replay leaves out where the guard refuses them.
    moved_edges: HashSet<String>,
}

impl RolledBack {
    /// The writes are those of the whole log, so that a replay resumed part way
    /// still knows what was skipped before it. `voided` holds the cancelled
    /// events; a cancelled write or marker counts for nothing.
    pub(super) fn new(
        runs: HashSet<String>,
        fact_writes: &[SeenFactWrite],
        run_writes: Vec<SeenRunWrite>,
        voided: &HashSet<String>,
    ) -> Self {
        let mut rolled_back = Self {
            runs,
            ..Self::default()
        };
        for write in run_writes {
            if !voided.contains(&write.event_id) && rolled_back.owns(&write.source) {
                rolled_back.missing_nodes.extend(write.nodes);
                rolled_back.run_edges.insert(write.event_id, write.edges);
            }
        }
        let key_of_version: HashMap<&str, &str> = fact_writes
            .iter()
            .flat_map(|write| write.inserted.iter())
            .map(|(id, _, key)| (id.as_str(), key.as_str()))
            .collect();
        for write in fact_writes {
            if voided.contains(&write.event_id) || !rolled_back.owns(&write.source) {
                continue;
            }
            for (id, lineage, key) in &write.inserted {
                // A batch can write several keys; a version stands in only for
                // what its own key's versions lost. A close of a version no
                // write is known to have inserted stays with every insert.
                let closed = write
                    .closed
                    .iter()
                    .filter(|closed| {
                        key_of_version
                            .get(closed.as_str())
                            .is_none_or(|known| *known == key)
                    })
                    .cloned()
                    .collect();
                rolled_back.missing.insert(id.clone(), closed);
                // A version is the first of its lineage when it names itself.
                if id == lineage {
                    rolled_back.lineages.insert(lineage.clone(), Vec::new());
                }
            }
        }
        // A later version of a lineage a run created is dropped as well.
        for (id, lineage, _) in fact_writes.iter().flat_map(|write| &write.inserted) {
            if let Some(dropped) = rolled_back.lineages.get_mut(lineage) {
                if !rolled_back.missing.contains_key(id) {
                    rolled_back.missing.insert(id.clone(), Vec::new());
                    dropped.push(id.clone());
                }
            }
        }
        rolled_back
    }

    /// The nodes that count as missing.
    pub(super) fn missing_nodes(&self) -> impl Iterator<Item = &str> {
        self.missing_nodes.keys().map(String::as_str)
    }

    /// The fact versions that count as missing.
    pub(super) fn missing_facts(&self) -> impl Iterator<Item = &str> {
        self.missing.keys().map(String::as_str)
    }

    /// Stops counting rows as missing that the store holds, as it does when it
    /// applied the run before the marker and no snapshot was restored since.
    pub(super) fn forget_held(&mut self, nodes: &[String], facts: &[String]) {
        for id in nodes {
            self.missing_nodes.remove(id);
        }
        for id in facts {
            self.missing.remove(id);
            for dropped in self.lineages.remove(id).unwrap_or_default() {
                self.missing.remove(&dropped);
            }
        }
    }

    fn owns(&self, source: &str) -> bool {
        source
            .strip_prefix(RUN_SOURCE_PREFIX)
            .is_some_and(|run_id| self.runs.contains(run_id))
    }

    /// Whether the event is a write of a rolled-back run. The source must match
    /// the whole run id, so rolling back run 1 leaves run 12 alone.
    pub(super) fn skips(&self, event: &LogEvent) -> bool {
        self.owns(&event.source)
    }

    /// The link a duplicate stood for when the write it repeats is skipped: the
    /// duplicate's writer asked for it too, so it is written under their event.
    fn relinked(&self, event: &LogEvent) -> Option<EdgeRow> {
        let LogPayload::DuplicateOf { first_event_id } = &event.payload else {
            return None;
        };
        let edge = self.run_edges.get(first_event_id)?.iter().find(|edge| {
            edge.edge_type != relation::SUPERSEDES && edge_row_hash(edge) == event.content_hash
        })?;
        Some(EdgeRow {
            tx_from: event.ingested_at,
            ..edge.clone()
        })
    }

    /// The content hashes to index for the event, each with its row.
    pub(super) fn carried(&self, event: &LogEvent) -> Vec<([u8; 32], String)> {
        match self.relinked(event) {
            Some(edge) => vec![(event.content_hash, edge.id)],
            None => content_hashes(event),
        }
    }

    /// The payload to project for the event. A write that built on a skipped
    /// write's rows applies without them: it does not close a version that never
    /// existed, and closes the versions the skipped write would have closed, so
    /// one belief stays open for the key.
    pub(super) fn reconcile(&mut self, event: &LogEvent) -> LogPayload {
        match self.relinked(event) {
            Some(edge) => {
                self.moved_edges.insert(edge.id.clone());
                self.reconcile_payload(LogPayload::EdgeWrite(edge))
            }
            None => self.reconcile_payload(event.payload.clone()),
        }
    }

    fn reconcile_payload(&mut self, payload: LogPayload) -> LogPayload {
        match payload {
            LogPayload::FactWrite { .. } => self.reconcile_facts(payload),
            LogPayload::EdgeWrite(edge) => {
                let mut edges = self.reconcile_edge(edge);
                match (edges.pop(), edges.is_empty()) {
                    (Some(edge), true) => LogPayload::EdgeWrite(edge),
                    (last, _) => LogPayload::EpisodeBatch(
                        edges.into_iter().chain(last).map(RowEffect::Edge).collect(),
                    ),
                }
            }
            LogPayload::EpisodeBatch(effects) => LogPayload::EpisodeBatch(
                effects
                    .into_iter()
                    .flat_map(|effect| match effect {
                        RowEffect::Edge(edge) => self
                            .reconcile_edge(edge)
                            .into_iter()
                            .map(RowEffect::Edge)
                            .collect(),
                        node @ RowEffect::Node(_) => vec![node],
                    })
                    .collect(),
            ),
            other => other,
        }
    }

    /// The edges that stand for `edge` once its missing ends are replaced by
    /// what their writes had superseded. A `supersedes` edge closes all of
    /// those, any other edge moves to the newest, and an edge with an end that
    /// replaced nothing is dropped.
    fn reconcile_edge(&mut self, edge: EdgeRow) -> Vec<EdgeRow> {
        if !self.missing_nodes.contains_key(&edge.src)
            && !self.missing_nodes.contains_key(&edge.dst)
        {
            return vec![edge];
        }
        let supersedes = edge.edge_type == relation::SUPERSEDES;
        let Some(src) = surviving(&self.missing_nodes, vec![edge.src.clone()])
            .into_iter()
            .next()
        else {
            return Vec::new();
        };
        let mut targets = surviving(&self.missing_nodes, vec![edge.dst.clone()]);
        if !supersedes {
            targets.truncate(1);
        }
        targets
            .into_iter()
            .filter(|dst| *dst != src)
            .enumerate()
            .map(|(index, dst)| {
                // Derived from the logged id, so every replay writes the same rows.
                let id = match index {
                    0 => edge.id.clone(),
                    _ => format!("{}~{index}", edge.id),
                };
                if !supersedes {
                    self.moved_edges.insert(id.clone());
                }
                EdgeRow {
                    id,
                    src: src.clone(),
                    dst,
                    ..edge.clone()
                }
            })
            .collect()
    }

    /// The ids of the edges `reconcile` has moved so far.
    pub(super) fn moved_edges(&self) -> &HashSet<String> {
        &self.moved_edges
    }

    /// A moved edge may find its new ends already related, or no longer live,
    /// which must not refuse the rest of its write.
    pub(super) fn relax_moved(&self, steps: Vec<Step>) -> Vec<Step> {
        steps
            .into_iter()
            .map(|step| match step {
                Step::GuardedEdge(row) if self.moved_edges.contains(&row.id) => {
                    Step::MovedEdge(row)
                }
                other => other,
            })
            .collect()
    }

    /// Also drops the later versions and source links of lineages the skipped
    /// writes created.
    fn reconcile_facts(&mut self, payload: LogPayload) -> LogPayload {
        let LogPayload::FactWrite {
            at,
            closed_version_ids,
            inserted,
            source_links,
            suppressions,
        } = payload
        else {
            return payload;
        };
        if self.missing.is_empty() {
            return LogPayload::FactWrite {
                at,
                closed_version_ids,
                inserted,
                source_links,
                suppressions,
            };
        }
        let closed_version_ids = surviving(&self.missing, closed_version_ids);
        let inserted: Vec<FactRowEffect> = inserted
            .into_iter()
            .filter(|row| !self.lineages.contains_key(&row.lineage_id))
            .collect();
        let source_links = source_links
            .into_iter()
            .filter(|(lineage, _)| !self.lineages.contains_key(lineage))
            .collect();
        LogPayload::FactWrite {
            at,
            closed_version_ids,
            inserted,
            source_links,
            suppressions,
        }
    }
}

/// `ids` with each missing one replaced by what its write had closed, followed
/// through any chain of skipped writes, without duplicates.
fn surviving(missing: &HashMap<String, Vec<String>>, ids: Vec<String>) -> Vec<String> {
    let mut pending = ids;
    let mut found: Vec<String> = Vec::new();
    while let Some(id) = pending.pop() {
        match missing.get(&id) {
            Some(restored) => pending.extend(restored.iter().cloned()),
            None if !found.contains(&id) => found.push(id),
            None => {}
        }
    }
    found.reverse();
    found
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_client_version_in_a_run_lineage_is_known_missing_before_it_is_reconciled() {
        // Arrange: a resumed replay starts after the client version "v2".
        let write = |source: &str, id: &str, closed: &[&str]| SeenFactWrite {
            event_id: id.to_owned(),
            source: source.to_owned(),
            closed: closed.iter().map(|id| (*id).to_owned()).collect(),
            inserted: vec![(id.to_owned(), "v1".to_owned(), "key".to_owned())],
        };
        let writes = [
            write("consolidation:7", "v1", &[]),
            write("client", "v2", &["v1"]),
        ];
        let runs = HashSet::from(["7".to_owned()]);
        let mut rolled_back = RolledBack::new(runs, &writes, Vec::new(), &HashSet::new());

        // Act
        let payload = rolled_back.reconcile_facts(LogPayload::FactWrite {
            at: 0,
            closed_version_ids: vec!["v2".to_owned()],
            inserted: Vec::new(),
            source_links: Vec::new(),
            suppressions: Vec::new(),
        });

        // Assert
        let LogPayload::FactWrite {
            closed_version_ids, ..
        } = payload
        else {
            panic!("a fact write stays one");
        };
        assert!(closed_version_ids.is_empty(), "{closed_version_ids:?}");
    }

    #[test]
    fn a_client_version_in_a_run_lineage_the_store_holds_is_not_missing() {
        // Arrange: the store holds the run's "v1" but not yet the client's "v2".
        let write = |source: &str, id: &str| SeenFactWrite {
            event_id: id.to_owned(),
            source: source.to_owned(),
            closed: Vec::new(),
            inserted: vec![(id.to_owned(), "v1".to_owned(), "key".to_owned())],
        };
        let writes = [write("consolidation:7", "v1"), write("client", "v2")];
        let runs = HashSet::from(["7".to_owned()]);
        let mut rolled_back = RolledBack::new(runs, &writes, Vec::new(), &HashSet::new());

        // Act
        rolled_back.forget_held(&[], &["v1".to_owned()]);

        // Assert
        assert_eq!(rolled_back.missing_facts().count(), 0);
        assert!(rolled_back.lineages.is_empty());
    }
}
