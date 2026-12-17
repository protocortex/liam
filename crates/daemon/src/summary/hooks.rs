// SPDX-License-Identifier: Apache-2.0
//! The summarize step of the consolidation job: for each scope, plans every
//! level of the tree, writes the summaries that are missing or out of date and
//! closes those whose cluster is gone.
//!
//! A level is built from the one below it only when the one below is complete,
//! so a cap, a deadline or a failure cannot leave a higher level summarizing a
//! part of the tree as if it were the whole.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::Arc;
use std::time::Duration;

use anyhow::{anyhow, Context};
use async_trait::async_trait;
use liam_daemon::config::SummaryConfig;
use liam_daemon::consolidation::hooks::{SummaryCtx, SummaryHook, SummaryReport};
use liam_daemon::lexical::WordVectors;
use liam_daemon::models::skips_quietly;
use liam_store::cluster::Edge;
use liam_store::{
    ChildKind, ContentEmbedder, DefaultGraph, EmbedError, EventRef, InputVectors, Millis,
    NewSummary, PutOutcome, Summary, SummaryChild, SummaryInput, TreeState,
};
use tokio::time::Instant;
use tracing::{debug, info, warn};

use super::extractive::{self, Chosen, Member, WordMember, Written};
use super::tree::{
    detect_cold, plan_level, should_descend, ChangePlan, Features, LevelRequest, Point,
    PreviousCluster, Regeneration, SummaryBasis, TreeParams,
};

const MILLIS_PER_HOUR: i64 = 3_600_000;

/// Plans one level on a blocking thread, since clustering runs long. A panic in
/// it comes back as an error, like a clustering that failed.
async fn plan_off_thread(
    scope: String,
    level: u8,
    points: Vec<Point>,
    previous: Vec<PreviousCluster>,
    state: Option<TreeState>,
    params: TreeParams,
    cluster_fn: fn(usize, &[Edge]) -> Vec<usize>,
) -> anyhow::Result<ChangePlan> {
    let planned = tokio::task::spawn_blocking(move || {
        let request = LevelRequest {
            scope: &scope,
            level,
            points: &points,
            previous: &previous,
            state: state.as_ref(),
            now: Millis::now(),
        };
        plan_level(&request, &params, &cluster_fn)
    })
    .await
    .context("the planning task failed")?;
    Ok(planned?)
}

pub struct SummaryHooks {
    pub config: SummaryConfig,
    pub embedder: Arc<dyn ContentEmbedder>,
    pub basis: SummaryBasis,
}

/// An item of one level, with what a summary of it needs.
struct Item {
    point: Point,
    /// The memory's content, or a summary's text, which the writer quotes from.
    text: String,
    sources: Vec<EventRef>,
    valid_min: Millis,
    valid_max: Millis,
}

/// An item before it is placed: its vector, where the basis uses vectors.
struct Draft {
    id: String,
    time: Millis,
    text: String,
    sources: Vec<EventRef>,
    valid_min: Millis,
    valid_max: Millis,
    vector: Option<Vec<f32>>,
}

fn node_draft(input: &SummaryInput) -> Draft {
    Draft {
        id: input.id.as_str().to_string(),
        time: input.valid_from,
        text: input.content.as_str().to_string(),
        sources: input.origin_events.clone(),
        valid_min: input.valid_from,
        valid_max: input.valid_from,
        vector: input.vector.clone(),
    }
}

fn summary_draft(summary: &Summary, vector: Option<Vec<f32>>, sources: Vec<EventRef>) -> Draft {
    let half_span = summary.valid_max.0.saturating_sub(summary.valid_min.0) / 2;
    Draft {
        id: summary.id.clone(),
        time: Millis(summary.valid_min.0.saturating_add(half_span)),
        text: summary.text.as_str().to_string(),
        sources,
        valid_min: summary.valid_min,
        valid_max: summary.valid_max,
        vector,
    }
}

/// Word-basis clustering never reads node vectors, so the read is skipped.
fn input_vectors_for(basis: SummaryBasis) -> InputVectors {
    match basis {
        SummaryBasis::Words => InputVectors::Skip,
        SummaryBasis::Vectors => InputVectors::Load,
    }
}

/// Places drafts by the basis. Under vectors a draft with none is left out;
/// under words every draft is placed, by weights fitted on the level's texts.
fn place(drafts: Vec<Draft>, basis: SummaryBasis) -> Vec<Item> {
    let words = match basis {
        SummaryBasis::Vectors => None,
        SummaryBasis::Words => Some(WordVectors::fit(
            &drafts.iter().map(|draft| &draft.text).collect::<Vec<_>>(),
        )),
    };
    drafts
        .into_iter()
        .filter_map(|draft| {
            let features = match &words {
                Some(words) => Features::Words(words.vector(&draft.text)),
                None => Features::Dense(draft.vector?),
            };
            Some(Item {
                point: Point {
                    id: draft.id,
                    features,
                    time: draft.time,
                },
                text: draft.text,
                sources: draft.sources,
                valid_min: draft.valid_min,
                valid_max: draft.valid_max,
            })
        })
        .collect()
}

/// The share of `old`'s items that `new` holds.
fn covered_share(old: &[String], new: &[String]) -> f64 {
    let held: HashSet<&String> = new.iter().collect();
    let shared = old.iter().filter(|id| held.contains(id)).count();
    shared as f64 / old.len().max(1) as f64
}

const fn child_kind(level: u8) -> ChildKind {
    if level == 1 {
        ChildKind::Node
    } else {
        ChildKind::Summary
    }
}

#[async_trait]
impl SummaryHook for SummaryHooks {
    async fn summarize(&self, ctx: &SummaryCtx<'_>) -> anyhow::Result<SummaryReport> {
        if !self.config.enabled {
            return Ok(SummaryReport::default());
        }
        let mut run = Run::new(self, ctx);
        let scopes = ctx
            .store
            .summary_scopes()
            .await
            .context("could not list the scopes to summarize")?;
        for scope in scopes {
            run.build_scope(&scope).await?;
        }
        info!(
            written = run.report.written,
            kept = run.report.kept,
            closed = run.report.closed,
            unwritten = run.report.unwritten,
            "summary: pass finished"
        );
        Ok(run.report)
    }
}

/// One pass over the store, with what it has left to spend.
struct Run<'a> {
    hooks: &'a SummaryHooks,
    store: &'a DefaultGraph,
    source: &'a str,
    params: TreeParams,
    deadline: Instant,
    /// Summaries this pass may still generate.
    budget: usize,
    report: SummaryReport,
}

impl<'a> Run<'a> {
    fn new(hooks: &'a SummaryHooks, ctx: &'a SummaryCtx<'_>) -> Self {
        let config = &hooks.config;
        Self {
            hooks,
            store: ctx.store,
            source: &ctx.source,
            params: TreeParams {
                knn: config.knn,
                min_similarity: config.min_similarity,
                time_window: Millis(
                    i64::try_from(config.time_window_hours)
                        .unwrap_or(i64::MAX)
                        .saturating_mul(MILLIS_PER_HOUR),
                ),
                min_cluster_size: config.min_cluster_size,
                max_cluster_size: config.max_cluster_size,
                max_depth: config.max_depth,
                recluster_change_ratio: config.recluster_change_ratio,
                recluster_interval: Millis::days(
                    i64::try_from(config.recluster_interval_days).unwrap_or(i64::MAX),
                ),
                min_attach_similarity: config.min_attach_similarity,
                max_unattached: config.max_unattached,
                basis: hooks.basis,
                word_min_similarity: config.word_min_similarity,
                word_min_attach_similarity: config.word_min_attach_similarity,
            },
            deadline: Instant::now() + Duration::from_secs(config.run_deadline_secs),
            budget: config.max_summaries_per_run,
            report: SummaryReport::default(),
        }
    }

    async fn build_scope(&mut self, scope: &str) -> anyhow::Result<()> {
        let vectors = input_vectors_for(self.params.basis);
        let inputs = self
            .store
            .summary_inputs(scope, vectors)
            .await
            .context("could not read the nodes to summarize")?;
        let mut items = place(inputs.iter().map(node_draft).collect(), self.params.basis);
        let skipped_no_vector = inputs.len() - items.len();
        if skipped_no_vector > 0 {
            warn!(
                skipped = skipped_no_vector,
                "summary: nodes without a vector are left out until they are embedded"
            );
        }
        for level in 1..=self.params.max_depth {
            if !self.build_level(scope, level, &items).await? {
                break;
            }
            items = self.summary_items(scope, level).await?;
        }
        Ok(())
    }

    /// Plans and builds one level. Says whether the level above should be.
    async fn build_level(
        &mut self,
        scope: &str,
        level: u8,
        items: &[Item],
    ) -> anyhow::Result<bool> {
        let previous = self.previous_clusters(scope, level).await?;
        if items.is_empty() && previous.is_empty() {
            return Ok(false);
        }
        let state = self.store.tree_state(scope, level).await?;
        let points: Vec<Point> = items.iter().map(|item| item.point.clone()).collect();
        let plan = match plan_off_thread(
            scope.to_string(),
            level,
            points,
            previous.clone(),
            state,
            self.params.clone(),
            detect_cold,
        )
        .await
        {
            Ok(plan) => plan,
            Err(error) => {
                warn!(
                    level,
                    error = format!("{error:#}"),
                    "summary: the level is left as it was"
                );
                self.report.unwritten += 1;
                return Ok(false);
            }
        };
        self.report.kept += plan.keep.len();
        let by_id: HashMap<&str, &Item> = items
            .iter()
            .map(|item| (item.point.id.as_str(), item))
            .collect();
        let mut stored: Vec<&[String]> = plan
            .keep
            .iter()
            .map(|cluster| cluster.members.as_slice())
            .collect();
        let mut complete = true;
        for regeneration in &plan.regenerate {
            if self.regenerate(scope, level, regeneration, &by_id).await? {
                stored.push(&regeneration.cluster.members);
            } else {
                complete = false;
            }
        }
        self.settle_dissolved(&previous, &plan.dissolved, &stored)
            .await?;
        if complete {
            self.store.put_tree_state(&plan.next_state).await?;
        }
        Ok(should_descend(
            level,
            items.len(),
            &plan,
            complete,
            &self.params,
        ))
    }

    /// Writes the summary of one cluster. Says whether it is in the store.
    async fn regenerate(
        &mut self,
        scope: &str,
        level: u8,
        regeneration: &Regeneration,
        by_id: &HashMap<&str, &Item>,
    ) -> anyhow::Result<bool> {
        if self.budget == 0 || Instant::now() >= self.deadline {
            self.report.unwritten += 1;
            return Ok(false);
        }
        let members = regeneration
            .cluster
            .members
            .iter()
            .map(|id| {
                by_id.get(id.as_str()).copied().ok_or_else(|| {
                    anyhow!("a planned cluster names an item {id} that is not there")
                })
            })
            .collect::<anyhow::Result<Vec<&Item>>>()?;
        self.budget -= 1;
        let written = self.write_text(&members).await;
        let Chosen {
            text,
            vector: embedding,
        } = match written {
            Ok(Written::Sentence(chosen)) => chosen,
            Ok(Written::NoSentence) => {
                debug!(level, "summary: a cluster holds no sentence this pass");
                self.report.unwritten += 1;
                return Ok(false);
            }
            Ok(Written::DeadlineReached) => {
                debug!(level, "summary: the run deadline passed inside a cluster");
                self.report.unwritten += 1;
                return Ok(false);
            }
            Err(error) if skips_quietly(&error) => {
                debug!(level, "summary: no model is loaded to embed a sentence");
                self.report.unwritten += 1;
                return Ok(false);
            }
            Err(error) => {
                warn!(level, %error, "summary: a sentence could not be embedded");
                self.report.unwritten += 1;
                return Ok(false);
            }
        };
        let (valid_min, valid_max) = members
            .iter()
            .map(|item| (item.valid_min, item.valid_max))
            .reduce(|(min, max), (lo, hi)| (min.min(lo), max.max(hi)))
            .ok_or_else(|| anyhow!("a planned cluster has no members"))?;
        let sources = union_of_sources(&members);
        let summary = NewSummary {
            level,
            scope: scope.to_string(),
            text,
            events_fed: u32::try_from(sources.len()).unwrap_or(u32::MAX),
            valid_min,
            valid_max,
            model_id: self.params.basis.writer_id().to_string(),
            prompt_version: self.params.basis.writer_version().to_string(),
        };
        let children: Vec<SummaryChild> = regeneration
            .cluster
            .members
            .iter()
            .map(|id| SummaryChild {
                id: id.clone(),
                kind: child_kind(level),
            })
            .collect();
        let closes: Vec<String> = regeneration.replaces.iter().cloned().collect();
        let outcome = self
            .store
            .put_summary(
                summary,
                &children,
                &sources,
                embedding.as_deref(),
                &closes,
                self.source,
            )
            .await
            .context("could not store a summary")?;
        match outcome {
            PutOutcome::Inserted(_) => self.report.written += 1,
            PutOutcome::Unchanged(_) => self.report.kept += 1,
        }
        Ok(true)
    }

    /// The sentence of `members` the summary quotes, chosen by embeddings or
    /// by words as the basis says.
    async fn write_text(&self, members: &[&Item]) -> Result<Written, EmbedError> {
        match self.params.basis {
            SummaryBasis::Vectors => {
                let facts: Vec<Member<'_>> = members
                    .iter()
                    .filter_map(|item| match &item.point.features {
                        Features::Dense(vector) => Some(Member {
                            id: &item.point.id,
                            vector,
                            text: &item.text,
                        }),
                        Features::Words(_) => None,
                    })
                    .collect();
                extractive::write(self.hooks.embedder.as_ref(), &facts, self.deadline).await
            }
            SummaryBasis::Words => {
                let facts: Vec<WordMember<'_>> = members
                    .iter()
                    .map(|item| WordMember {
                        id: &item.point.id,
                        text: &item.text,
                    })
                    .collect();
                Ok(
                    extractive::write_words(&facts).map_or(Written::NoSentence, |text| {
                        Written::Sentence(Chosen { text, vector: None })
                    }),
                )
            }
        }
    }

    /// Closes the dissolved summaries that something else now stands in for,
    /// or that have waited out their grace, and leaves the rest open so a
    /// capped or failed run cannot leave their items uncovered.
    async fn settle_dissolved(
        &mut self,
        previous: &[PreviousCluster],
        dissolved: &[String],
        stored: &[&[String]],
    ) -> anyhow::Result<()> {
        let hooks = self.hooks;
        let config = &hooks.config;
        let waiting: HashSet<&str> = dissolved.iter().map(String::as_str).collect();
        for old in previous
            .iter()
            .filter(|old| waiting.contains(old.summary_id.as_str()))
        {
            let replaced = stored
                .iter()
                .any(|new| covered_share(&old.children, new) >= config.dissolve_overlap);
            let waited = if replaced {
                0
            } else {
                self.store.note_dissolving(&old.summary_id).await?
            };
            if replaced || waited >= config.dissolve_grace_runs {
                self.store
                    .close_summary(&old.summary_id, Millis::now(), self.source)
                    .await
                    .context("could not close a dissolved summary")?;
                self.store.forget_dissolving(&old.summary_id).await?;
                self.report.closed += 1;
            } else {
                debug!(summary = %old.summary_id, waited, "summary: a dissolved summary waits for a replacement");
            }
        }
        for old in previous
            .iter()
            .filter(|old| !waiting.contains(old.summary_id.as_str()))
        {
            self.store.forget_dissolving(&old.summary_id).await?;
        }
        Ok(())
    }

    async fn previous_clusters(
        &self,
        scope: &str,
        level: u8,
    ) -> anyhow::Result<Vec<PreviousCluster>> {
        let mut previous = Vec::new();
        for summary in self.store.live_summaries(level, scope).await? {
            let children = self.store.summary_children(&summary.id).await?;
            previous.push(PreviousCluster {
                summary_id: summary.id,
                child_hash: summary.child_hash,
                children: children.into_iter().map(|child| child.id).collect(),
                prompt_version: summary.prompt_version,
            });
        }
        Ok(previous)
    }

    /// The open summaries of `level`, as the items of the level above. Under
    /// vectors one with no vector, because its embedding failed, is left out.
    async fn summary_items(&self, scope: &str, level: u8) -> anyhow::Result<Vec<Item>> {
        let mut vectors: HashMap<String, Vec<f32>> = self
            .store
            .summary_embeddings(scope, level)
            .await?
            .into_iter()
            .collect();
        let mut drafts = Vec::new();
        for summary in self.store.live_summaries(level, scope).await? {
            let vector = vectors.remove(&summary.id);
            let sources = self.store.summary_sources(&summary.id).await?;
            drafts.push(summary_draft(&summary, vector, sources));
        }
        Ok(place(drafts, self.params.basis))
    }
}

/// The events behind any member, once each. A real event stays real when a
/// synthetic one shares its id.
fn union_of_sources(members: &[&Item]) -> Vec<EventRef> {
    let mut by_id: BTreeMap<&str, bool> = BTreeMap::new();
    for source in members.iter().flat_map(|item| &item.sources) {
        let synthetic = by_id.entry(&source.event_id).or_insert(source.synthetic);
        *synthetic &= source.synthetic;
    }
    by_id
        .into_iter()
        .map(|(event_id, synthetic)| EventRef {
            event_id: event_id.to_string(),
            synthetic,
        })
        .collect()
}

#[cfg(test)]
mod tests;
