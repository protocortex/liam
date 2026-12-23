// SPDX-License-Identifier: Apache-2.0
//! The runs a `RunRolledBack` record cancels. A replay skips every write whose
//! source is such a run, and rewrites the later writes that built on its rows so
//! they still apply.

use std::collections::{HashMap, HashSet};

use liam_log::event::{EdgeRow, FactRowEffect, LogEvent, LogPayload, RowEffect};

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

/// The nodes a run's write inserted, each with the nodes it superseded.
pub(super) struct SeenNodeWrite {
    pub event_id: String,
    pub source: String,
    pub nodes: Vec<(String, Vec<String>)>,
}

impl SeenNodeWrite {
    /// `None` unless a run wrote the event, as only its nodes can go missing.
    pub(super) fn of(event: &LogEvent) -> Option<Self> {
        if !event.source.starts_with(RUN_SOURCE_PREFIX) {
            return None;
        }
        let nodes = match &event.payload {
            LogPayload::NodeWrite(row) => vec![(row.id.clone(), Vec::new())],
            LogPayload::EpisodeBatch(effects) => effects
                .iter()
                .filter_map(|effect| match effect {
                    RowEffect::Node(row) => Some((row.id.clone(), superseded_by(effects, &row.id))),
                    RowEffect::Edge(_) => None,
                })
                .collect(),
            _ => return None,
        };
        Some(Self {
            event_id: event.event_id.clone(),
            source: event.source.clone(),
            nodes,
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
    /// Lineages that skipped writes would have created.
    lineages: HashSet<String>,
    /// Nodes that skipped writes would have inserted, with the nodes each of
    /// them would have superseded.
    missing_nodes: HashMap<String, Vec<String>>,
    /// Edges rewritten to end at another node than the one they were written to.
    moved_edges: HashSet<String>,
}

impl RolledBack {
    /// `voided` holds the cancelled events; a cancelled write or marker counts
    /// for nothing.
    pub(super) fn new(
        runs: HashSet<String>,
        fact_writes: &[SeenFactWrite],
        node_writes: Vec<SeenNodeWrite>,
        voided: &HashSet<String>,
    ) -> Self {
        let mut rolled_back = Self {
            runs,
            ..Self::default()
        };
        for write in node_writes {
            if !voided.contains(&write.event_id) && rolled_back.owns(&write.source) {
                rolled_back.missing_nodes.extend(write.nodes);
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
                    rolled_back.lineages.insert(lineage.clone());
                }
            }
        }
        rolled_back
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

    /// A write that built on a skipped write's rows applies without them: it
    /// does not close a version that never existed, and closes the versions the
    /// skipped write would have closed, so one belief stays open for the key.
    pub(super) fn reconcile(&mut self, payload: LogPayload) -> LogPayload {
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
        let (dropped, inserted): (Vec<FactRowEffect>, Vec<FactRowEffect>) = inserted
            .into_iter()
            .partition(|row| self.lineages.contains(&row.lineage_id));
        for row in dropped {
            self.missing.insert(row.id, Vec::new());
        }
        let source_links = source_links
            .into_iter()
            .filter(|(lineage, _)| !self.lineages.contains(lineage))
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
