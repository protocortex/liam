// SPDX-License-Identifier: Apache-2.0
//! Drives the maintenance tick the way the daemon does, for tests.

use super::steps::{maintenance_steps, Resynthesis};
use crate::mcp::MemoryServer;

/// The tick's steps without the consolidation envelope, for tests of a single
/// step: replay the log, sweep, repair, refresh clusters, then resynthesize
/// stale entities unless `skip_resynthesis` is set. The tick stops after any
/// step that left the daemon stopping, as a poisoned log does: the later steps
/// would only be refused, and resynthesis would spend a model call on a write
/// that cannot land.
pub(crate) async fn maintenance_tick(
    server: &MemoryServer,
    policy: &liam_store::RetentionPolicy,
    max_resynth_per_tick: usize,
    synthesis_timeout_secs: u64,
    skip_resynthesis: bool,
) {
    let resynthesis = (!skip_resynthesis).then_some(Resynthesis {
        max_per_tick: max_resynth_per_tick,
        synthesis_timeout_secs,
    });
    match server.store().await {
        Ok(store) => {
            maintenance_steps(&server.tick_deps(), &store, policy, resynthesis, None).await;
        }
        Err(error) => tracing::warn!(%error, "the maintenance tick found no store"),
    }
}
