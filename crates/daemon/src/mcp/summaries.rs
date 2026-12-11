// SPDX-License-Identifier: Apache-2.0
//! Summaries as the read side sees them: the `summaries` tool that lists them
//! and walks one down to what it was built from. Every summary is
//! model-written, so every one is rendered with its inferred label and the
//! events it rests on.

use liam_model::{ModelError, TextKind};
use liam_store::{validate_scope, ChildKind, DefaultGraph, NodeId, Summary, SummaryEntry};
use schemars::JsonSchema;
use serde::Deserialize;

use super::reply::ToolReply;
use super::MemoryServer;
use crate::degraded::Degraded;
use crate::render;
use crate::summary::as_retrieved;
use crate::summary::tree::cosine;

/// Rows returned when the caller gives no `limit`.
pub(super) const DEFAULT_SUMMARIES_LIMIT: usize = 20;

/// Most rows one call returns, whatever `limit` asks for.
pub(super) const MAX_SUMMARIES_LIMIT: usize = 100;

const NO_SUMMARIES: &str = "no matching summaries";

#[derive(Debug, Deserialize, JsonSchema)]
pub struct SummariesArgs {
    /// Ranks the summaries by closeness to this text and leaves out the ones
    /// that are not close. Absent lists them by level, then id.
    pub query: Option<String>,
    /// Only summaries of this level (1 is the lowest).
    pub level: Option<u8>,
    /// Narrows to this scope and its descendants. Absent matches every scope.
    pub scope: Option<String>,
    /// Shows this one summary, open or closed, with the memories or summaries
    /// it was built from and the events behind it. The other arguments are
    /// ignored.
    pub id: Option<String>,
    /// Rows to return. Absent defaults to 20; anything above 100 is capped.
    pub limit: Option<usize>,
}

/// The summaries whose vector is at least `min_similarity` close to `question`,
/// closest first and by id among equals. One without a vector, or with one of
/// another width than the question's, is left out.
fn rank(entries: Vec<SummaryEntry>, question: &[f32], min_similarity: f32) -> Vec<Summary> {
    let mut scored: Vec<(f32, Summary)> = entries
        .into_iter()
        .filter_map(|entry| {
            let vector = entry
                .vector
                .filter(|vector| vector.len() == question.len())?;
            let score = cosine(question, &vector);
            (score >= min_similarity).then_some((score, entry.summary))
        })
        .collect();
    scored.sort_by(|(a, left), (b, right)| b.total_cmp(a).then_with(|| left.id.cmp(&right.id)));
    scored.into_iter().map(|(_, summary)| summary).collect()
}

pub(super) async fn read(server: &MemoryServer, args: SummariesArgs) -> ToolReply {
    match run(server, args).await {
        Ok((text, None)) => ToolReply::ok(text),
        Ok((text, Some(reason))) => ToolReply::ok(text).with_degraded(reason),
        Err(reason) => ToolReply::failed(format!("summaries failed: {reason}")),
    }
}

/// The reply text, with the reason it is degraded when it is.
type Listing = (String, Option<Degraded>);

async fn run(server: &MemoryServer, args: SummariesArgs) -> Result<Listing, String> {
    let scope = validate_scope(&args.scope).map_err(|error| error.to_string())?;
    let cap = server.max_basis_ids_rendered;
    if let Some(id) = &args.id {
        let store = server.store().await.map_err(|error| error.to_string())?;
        return Ok((walk_down(&store, id, cap).await?, None));
    }
    let limit = args
        .limit
        .unwrap_or(DEFAULT_SUMMARIES_LIMIT)
        .min(MAX_SUMMARIES_LIMIT);
    if limit == 0 {
        return Ok((NO_SUMMARIES.to_string(), None));
    }
    let query = args
        .query
        .as_deref()
        .map(str::trim)
        .filter(|q| !q.is_empty());
    let mut degraded = None;
    let mut question = None;
    if let Some(text) = query {
        match server.embedder.acquire().await {
            Ok(embedder) => {
                question = Some(
                    embedder
                        .embed(text, TextKind::Query)
                        .await
                        .map_err(|error| format!("the query could not be embedded: {error}"))?,
                );
            }
            Err(ModelError::Embed(_)) => degraded = Some(Degraded::EmbedFailed),
            Err(_) => {}
        }
    }
    let store = server.store().await.map_err(|error| error.to_string())?;
    let entries = store
        .summaries_within(scope.as_deref(), args.level, None)
        .await
        .map_err(|error| error.to_string())?;
    let mut summaries = match question {
        Some(question) => rank(entries, &question, server.min_summary_similarity),
        None => entries.into_iter().map(|entry| entry.summary).collect(),
    };
    summaries.truncate(limit);
    if summaries.is_empty() {
        return Ok((NO_SUMMARIES.to_string(), degraded));
    }
    let mut rendered = Vec::new();
    for summary in &summaries {
        rendered.push(render_summary(&store, summary, cap).await?);
    }
    Ok((rendered.join("\n\n"), degraded))
}

async fn render_summary(
    store: &DefaultGraph,
    summary: &Summary,
    cap: usize,
) -> Result<String, String> {
    let sources = store
        .summary_sources(&summary.id)
        .await
        .map_err(|error| error.to_string())?;
    let head = render::bracket_head(
        "summary",
        &summary.id,
        &format!("level {}", summary.level),
        Some(summary.tx_from.0),
    );
    let scope = (!summary.scope.is_empty()).then(|| format!("scope: {}", summary.scope));
    let trailing: Vec<String> = scope.into_iter().collect();
    Ok(render::render_item(
        &head,
        &as_retrieved(summary, sources),
        &trailing,
        cap,
    ))
}

/// One summary, then each child as it stood when the summary was written. A
/// child that no longer exists is named, not skipped.
async fn walk_down(store: &DefaultGraph, id: &str, cap: usize) -> Result<String, String> {
    let summary = store
        .summary(id)
        .await
        .map_err(|error| error.to_string())?
        .ok_or_else(|| format!("no summary {id}"))?;
    let mut parts = vec![render_summary(store, &summary, cap).await?];
    let children = store
        .summary_children(id)
        .await
        .map_err(|error| error.to_string())?;
    parts.push(format!("children ({}):", children.len()));
    for child in children {
        parts.push(render_child(store, &summary, &child.id, child.kind, cap).await?);
    }
    Ok(parts.join("\n\n"))
}

async fn render_child(
    store: &DefaultGraph,
    parent: &Summary,
    id: &str,
    kind: ChildKind,
    cap: usize,
) -> Result<String, String> {
    let missing = || format!("[missing child {id}]");
    match kind {
        ChildKind::Summary => match store.summary(id).await.map_err(|e| e.to_string())? {
            Some(child) => render_summary(store, &child, cap).await,
            None => Ok(missing()),
        },
        ChildKind::Node => {
            let node = store
                .get(&NodeId::from_raw(id), parent.tx_from)
                .await
                .map_err(|error| error.to_string())?;
            Ok(match node {
                Some(node) => {
                    let head = render::bracket_head(
                        &node.kind,
                        node.id.handle(),
                        &node.label,
                        Some(node.valid_from.0),
                    );
                    render::render_item(&head, &node.retrieved, &[], cap)
                }
                None => missing(),
            })
        }
    }
}

#[cfg(test)]
mod tests;
