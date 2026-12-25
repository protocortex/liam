// SPDX-License-Identifier: Apache-2.0
//! Builds one entity's page from its mentions and writes it.

use std::sync::Arc;

use liam_daemon::models::{EmbedderMode, EmbedderSlot};
use liam_model::TextKind;
use liam_store::{Candidate, DefaultGraph, EventRef, EventRole, Millis, NewNode, NodeId};

use crate::entity_page;

/// Safety cap on `Graph::mentions` reads per triggered entity: generous
/// relative to `MAX_EPISODE_ITEMS`, not a tuning knob.
const MENTIONS_FETCH_LIMIT: usize = 200;

/// Embeds `text` as a document when the embedder is loaded, and never starts
/// a load. `None` while it is not loaded.
pub(crate) async fn embed_if_loaded(
    embedder: &EmbedderSlot,
    text: &str,
) -> Result<Option<Vec<f32>>, String> {
    match embedder.try_acquire() {
        Ok(embedder) => embedder
            .embed(text, TextKind::Document)
            .await
            .map(Some)
            .map_err(|e| e.to_string()),
        Err(_) => Ok(None),
    }
}

/// The origin events of `mentions`, each listed once, for the page written from
/// them.
async fn mention_basis(
    store: &DefaultGraph,
    mentions: &[Candidate],
) -> liam_store::Result<Vec<EventRef>> {
    let mut basis = std::collections::BTreeSet::new();
    for mention in mentions {
        basis.extend(store.node_event_ids(&mention.id, EventRole::Origin).await?);
    }
    Ok(basis.into_iter().collect())
}

/// Writes entity pages, reading embeddings through the daemon's embedder slot.
#[derive(Clone)]
pub(crate) struct PageBuilder {
    embedder: Arc<EmbedderSlot>,
}

impl PageBuilder {
    pub(crate) fn new(embedder: Arc<EmbedderSlot>) -> Self {
        Self { embedder }
    }

    /// Rebuilds one entity's page with the write stamped as `producer`. A
    /// consolidation run passes its own source, so its rollback cancels the
    /// write and the supersession that comes with it. Works on the caller's
    /// `store`, never locking the slot again: a second read behind a queued
    /// restore would deadlock.
    ///
    /// An error does not name the entity, because the daemon logs it and a
    /// delete must not leave a subject's name there.
    ///
    /// The steps: read the entity and its recorded mentions, give each a
    /// vector, build the page, embed it, write it. An entity with no mention
    /// gets no page.
    pub(crate) async fn resynthesize_entity_as(
        &self,
        store: &DefaultGraph,
        entity_id: NodeId,
        deadline: tokio::time::Instant,
        producer: &str,
    ) -> Result<(), String> {
        let now = Millis::now();
        let candidate = match store.get(&entity_id, now).await {
            Ok(Some(c)) => c,
            Ok(None) => return Err("the entity vanished before its page could be built".to_owned()),
            Err(e) => return Err(e.to_string()),
        };
        self.write_page(store, candidate, deadline, producer).await
    }

    /// The steps after the entity is read.
    async fn write_page(
        &self,
        store: &DefaultGraph,
        candidate: Candidate,
        deadline: tokio::time::Instant,
        producer: &str,
    ) -> Result<(), String> {
        let entity = candidate.id.clone();
        let mut rows = store
            .mentions(&candidate.id, Millis::now(), MENTIONS_FETCH_LIMIT)
            .await
            .map_err(|e| e.to_string())?;
        // A summary or an earlier page that mentions the entity is derived
        // text, so a page built from it would state a statement twice removed.
        rows.retain(|row| !row.retrieved.is_inferred());
        // A scoped entity is read inside its scope, so its page may quote only
        // memories a reader of that scope can already see.
        if let Some(scope) = &candidate.scope {
            rows.retain(|row| {
                row.scope
                    .as_deref()
                    .is_some_and(|s| liam_store::scope_is_within(s, scope))
            });
        }
        tracing::debug!(
            entity = entity.as_str(),
            mentions = rows.len(),
            "building the entity page"
        );
        let mentions = tokio::time::timeout_at(deadline, self.page_mentions(store, &rows))
            .await
            .map_err(|_| "timed out embedding the mentions".to_string())??;
        let page = entity_page::build_page(&candidate.kind, &candidate.label, &mentions);
        // A page a model wrote is replaced even when no mention is left to build
        // from, by an entity row with no text, so it is not tried again.
        let legacy = candidate.retrieved.is_inferred()
            && entity_page::is_legacy_page(candidate.retrieved.as_text(), &candidate.attributes);
        if page.source_ids.is_empty() && !legacy {
            tracing::debug!(
                entity = entity.as_str(),
                "the entity has no mention, so it gets no page"
            );
            return Ok(());
        }
        let sources: Vec<Candidate> = rows
            .into_iter()
            .filter(|row| page.source_ids.contains(&row.id))
            .collect();
        let basis = mention_basis(store, &sources)
            .await
            .map_err(|e| e.to_string())?;
        // The page is not embedded: it is read through `timeline` and kept out
        // of the vector index, so it cannot take a place in a search.
        let mut node = NewNode::entity(candidate.kind, candidate.label)
            .with_attributes(entity_page::stamped(candidate.attributes))
            .with_basis(basis)
            .with_producer(producer.to_owned());
        if let Some(scope) = candidate.scope.clone() {
            node = node.with_scope(scope);
        }
        node.content = page.text;
        store
            .upsert_by(node)
            .await
            .map(|_| ())
            .map_err(|e| e.to_string())
    }

    /// Each row as a page mention: with the vector the store holds for it, or
    /// one from the embedder when the store holds none (a demoted memory), or
    /// none when there is no embedder.
    async fn page_mentions(
        &self,
        store: &DefaultGraph,
        rows: &[Candidate],
    ) -> Result<Vec<entity_page::Mention>, String> {
        let mut mentions = Vec::with_capacity(rows.len());
        for row in rows {
            let text = row.retrieved.as_text().to_string();
            let stored = store.embedding(&row.id).await.map_err(|e| e.to_string())?;
            let embedding = match stored {
                Some(vector) => Some(vector),
                None => match embed_if_loaded(&self.embedder, &text).await? {
                    Some(vector) => Some(vector),
                    // Without a loaded model the page is cut from the words. A
                    // page build is maintenance, so it never wakes the model.
                    None if matches!(
                        self.embedder.mode(),
                        EmbedderMode::Absent | EmbedderMode::Dormant
                    ) =>
                    {
                        None
                    }
                    None => return Err("the embedder is not loaded yet".to_string()),
                },
            };
            mentions.push(entity_page::Mention {
                id: row.id.clone(),
                valid_from_ms: row.valid_from.0,
                text,
                embedding,
            });
        }
        Ok(mentions)
    }
}
