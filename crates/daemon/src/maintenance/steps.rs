// SPDX-License-Identifier: Apache-2.0
//! The maintenance tick's steps: the sweeps and repairs the library runs, then
//! the rebuild of stale entity pages.

use std::sync::Arc;

use liam_daemon::config::Config;
use liam_daemon::consolidation::maintenance::standard_steps;
use liam_store::DefaultGraph;
use tokio_util::sync::CancellationToken;

use super::page::PageBuilder;
use crate::page_retry::{Failure, PageRetries};

/// What the tick needs from the daemon besides the store it runs over.
#[derive(Clone)]
pub(crate) struct TickDeps {
    pub(crate) pages: PageBuilder,
    /// Failed page builds, so a broken entity does not take a slot every tick.
    pub(crate) retries: Arc<PageRetries>,
    /// Cancelled when the daemon is stopping.
    pub(crate) shutdown: CancellationToken,
    /// Stamped on page writes that have no run source of their own.
    pub(crate) producer: String,
}

/// How much resynthesis a tick does.
#[derive(Clone, Copy)]
pub(crate) struct Resynthesis {
    pub(crate) max_per_tick: usize,
    pub(crate) synthesis_timeout_secs: u64,
}

impl Resynthesis {
    pub(crate) fn from_config(config: &Config) -> Self {
        Self {
            max_per_tick: config.gc.max_resynth_per_tick,
            synthesis_timeout_secs: config.ask_timeout_secs,
        }
    }
}

/// The tick's steps. With a `write_source`, every log write they make is
/// stamped with it, so a consolidation run that calls them can have those
/// writes cancelled by a rollback; without one they keep their own sources.
/// Cluster assignments are derived rows kept out of the log, which a restore
/// puts back with the rest of the database.
pub(crate) async fn maintenance_steps(
    deps: &TickDeps,
    store: &DefaultGraph,
    policy: &liam_store::RetentionPolicy,
    resynthesis: Option<Resynthesis>,
    write_source: Option<&str>,
) -> bool {
    let stopping = deps.shutdown.clone();
    if !standard_steps(store, policy, write_source, &stopping).await {
        return false;
    }
    if let Some(resynthesis) = resynthesis {
        resynthesize_stale(deps, store, &resynthesis, write_source).await;
    }
    !stopping.is_cancelled()
}

/// Writing a page supersedes the entity row, which takes the entity's mentions
/// with it. A mention left on a row superseded before that was so is moved by
/// repair, which runs here so the fingerprint recorded next counts it.
async fn carry_mentions_to_the_new_page(store: &DefaultGraph, write_source: Option<&str>) {
    let repaired = match write_source {
        Some(source) => store.repair_superseded_mentions_from(source).await,
        None => store.repair_superseded_mentions().await,
    };
    if let Err(e) = repaired {
        tracing::warn!(error = %e, "carrying the mentions to the new entity page failed");
    }
}

/// Records the mention count a fresh page was built from. It reads the store's
/// clock again because the page write superseded the entity at a later instant
/// than the one the tick began; resolving the entity at the earlier instant
/// would find the closed row and the entity would look stale again on every
/// following tick.
async fn record_fingerprint(
    store: &DefaultGraph,
    subject: &str,
    scope: Option<&str>,
) -> liam_store::Result<()> {
    let now = store.now();
    let fingerprint = store
        .entity_mentions_fingerprint(subject, scope, now)
        .await?;
    store
        .mark_entity_synthesized(subject, scope, fingerprint, now)
        .await
}

/// Up to `limit` entities whose page is due: the stale ones, oldest first, then
/// entities whose page an earlier version wrote, which `timeline` does not show
/// until a new page replaces it. `marker` is the attribute that tells the new
/// pages from the old. A failed lookup of the old pages is logged and leaves the
/// stale ones due.
pub(crate) async fn due_for_rebuild(
    store: &DefaultGraph,
    limit: usize,
    now: liam_store::Millis,
    marker: &str,
) -> liam_store::Result<Vec<(liam_store::NodeId, String, Option<String>)>> {
    let mut due = store.stale_entities(limit, now).await?;
    let room = limit.saturating_sub(due.len());
    if room > 0 {
        let legacy = match store
            .pages_without_marker(marker, room + due.len(), now)
            .await
        {
            Ok(legacy) => legacy,
            Err(e) => {
                tracing::warn!(error = %e, "lookup of the pages an earlier version wrote failed");
                Vec::new()
            }
        };
        let already: Vec<liam_store::NodeId> = due.iter().map(|(id, _, _)| id.clone()).collect();
        due.extend(
            legacy
                .into_iter()
                .filter(|(id, _, _)| !already.contains(id))
                .take(room),
        );
    }
    Ok(due)
}

/// Resynthesizes up to `max_resynth_per_tick` stale entities, oldest first.
/// Entities are processed one at a time, never concurrently, so a tick's page
/// builds do not crowd out the embedder calls of concurrent user requests.
pub(crate) async fn resynthesize_stale(
    deps: &TickDeps,
    store: &DefaultGraph,
    resynthesis: &Resynthesis,
    write_source: Option<&str>,
) {
    let now = store.now();
    forget_retries_with_new_mentions(deps, store, now).await;
    let paused = deps.retries.paused(now);
    let stale = match due_for_rebuild(
        store,
        resynthesis.max_per_tick + paused.len(),
        now,
        crate::entity_page::PAGE_MARKER_KEY,
    )
    .await
    {
        Ok(stale) => stale,
        Err(e) => {
            tracing::warn!(error = %e, "stale entity lookup failed");
            return;
        }
    };
    let stale = stale
        .into_iter()
        .filter(|(id, _, _)| !paused.contains(id))
        .take(resynthesis.max_per_tick);

    for (node_id, subject, scope) in stale {
        let deadline = tokio::time::Instant::now()
            + std::time::Duration::from_secs(resynthesis.synthesis_timeout_secs.max(1));
        let producer = write_source.unwrap_or(&deps.producer);
        match deps
            .pages
            .resynthesize_entity_as(store, node_id.clone(), deadline, producer)
            .await
        {
            Ok(()) => {
                deps.retries.clear(&node_id);
                carry_mentions_to_the_new_page(store, write_source).await;
                match record_fingerprint(store, &subject, scope.as_deref()).await {
                    Ok(()) => tracing::info!(entity = node_id.as_str(), "entity resynthesized"),
                    Err(e) => {
                        tracing::warn!(entity = node_id.as_str(), error = %e, "failed to mark entity synthesized")
                    }
                }
            }
            Err(e) => {
                note_failed_build(deps, store, &node_id, &subject, scope.as_deref(), &e, now).await;
            }
        }
    }
}

/// Drops the failures of an entity that has had a mention added or removed
/// since, so new input gets a fresh set of attempts. An entity whose mentions
/// cannot be read keeps its failures.
async fn forget_retries_with_new_mentions(
    deps: &TickDeps,
    store: &DefaultGraph,
    now: liam_store::Millis,
) {
    for (id, subject, scope, seen) in deps.retries.recorded() {
        let current = store
            .entity_mentions_fingerprint(&subject, scope.as_deref(), now)
            .await;
        if current.as_ref().is_ok_and(|current| *current != seen) {
            deps.retries.clear(&id);
        }
    }
}

/// Logs a failed page build by the id of the entity, never its name, which a
/// delete could not take back out of the log, and remembers it: a warning the first time and
/// again when the entity is given up on for now, a debug line between.
async fn note_failed_build(
    deps: &TickDeps,
    store: &DefaultGraph,
    id: &liam_store::NodeId,
    subject: &str,
    scope: Option<&str>,
    error: &str,
    now: liam_store::Millis,
) {
    let failure = match store.entity_mentions_fingerprint(subject, scope, now).await {
        Ok(seen) => deps.retries.record_failure(id, subject, scope, seen, now),
        // Nothing to compare a later mention set with, so it is not recorded.
        Err(_) => Failure::First,
    };
    match failure {
        Failure::First => {
            tracing::warn!(entity = id.as_str(), %error, "entity resynthesis failed");
        }
        Failure::Again => {
            tracing::debug!(entity = id.as_str(), %error, "entity resynthesis failed again");
        }
        Failure::GivenUp => tracing::warn!(
            entity = id.as_str(), %error,
            "entity resynthesis failed again; giving up on it until it changes or the pause ends"
        ),
    }
}
