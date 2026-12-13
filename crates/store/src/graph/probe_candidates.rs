// SPDX-License-Identifier: Apache-2.0
//! The ids a consolidation run may draw its probes from.

use super::{live_at, row_not_inferred, Graph};
use crate::backend::Backend;
use crate::error::Result;
use crate::ids::{Millis, NodeId, FOREVER};

impl<B: Backend> Graph<B> {
    /// The ids of the live recorded and extracted nodes with content that are
    /// still open, ordered by content then id. Entity pages are left out. Only
    /// ids leave the database, so a large store does not load its text.
    ///
    /// # Errors
    ///
    /// Fails when the store cannot be read.
    pub async fn probe_candidate_ids(&self, as_of: Millis) -> Result<Vec<NodeId>> {
        let rows = self
            .backend
            .query(
                &format!(
                    "SELECT id FROM nodes
                     WHERE {live} AND nodes.tx_to = ?2{recorded} AND content <> ''
                     ORDER BY content, id",
                    live = live_at("nodes", 1),
                    recorded = row_not_inferred("nodes", false),
                ),
                &[as_of.into(), FOREVER.into()],
            )
            .await?;
        rows.iter()
            .map(|row| row.get_string(0).map(NodeId::from_raw))
            .collect()
    }
}
