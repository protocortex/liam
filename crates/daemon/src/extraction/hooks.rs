// SPDX-License-Identifier: Apache-2.0
//! The extraction part of a consolidation run: the rules pass. It reads the log
//! from its cursor up to what the store has applied and writes its facts under
//! the run's source, so a rollback of the run takes them away again.
//!
//! The cursor moves only after its facts are written, and every write is
//! idempotent, so a run that stops anywhere is finished by the next one.

use std::sync::Arc;

use anyhow::Context;
use async_trait::async_trait;
use futures_util::StreamExt;
use liam_daemon::consolidation::hooks::{ExtractCtx, ExtractionHook, ExtractionReport};
use liam_log::event::LogEvent;
use liam_log::reader::LogReader;
use liam_log::LogOffset;
use liam_store::ExtractorName;
use tracing::{info, warn};

use super::apply::{apply_rules, ApplyContext};
use super::inputs::events_to_inputs;
use crate::config::{resolve_vocabulary, ExtractionConfig};

/// Entity pages the rules look for in each event. The cap bounds the memory
/// and scan time of a store with a very large number of them.
const MAX_KNOWN_ENTITIES: usize = 10_000;

/// What the extraction part is built from.
pub struct ExtractionHooks {
    pub config: ExtractionConfig,
    pub reader: Arc<dyn LogReader>,
}

/// The oldest events the pass has not read, in log order.
struct Window {
    events: Vec<(LogOffset, LogEvent)>,
    end: LogOffset,
}

#[async_trait]
impl ExtractionHook for ExtractionHooks {
    async fn extract(&self, ctx: &ExtractCtx<'_>) -> anyhow::Result<ExtractionReport> {
        let mut report = ExtractionReport::default();
        if !self.config.enabled {
            return Ok(report);
        }
        if let Err(error) = self.rules_pass(ctx).await {
            warn!(error = %format!("{error:#}"), "extraction: the rules pass failed");
            report.partial = true;
        }
        Ok(report)
    }
}

impl ExtractionHooks {
    async fn rules_pass(&self, ctx: &ExtractCtx<'_>) -> anyhow::Result<()> {
        let Some(window) = self.window(ctx).await? else {
            return Ok(());
        };
        let inputs = events_to_inputs(&window.events, self.config.min_event_chars);
        if !inputs.is_empty() {
            let known = ctx.store.live_entity_subjects(MAX_KNOWN_ENTITIES).await?;
            if known.len() >= MAX_KNOWN_ENTITIES {
                warn!(
                    limit = MAX_KNOWN_ENTITIES,
                    "extraction: more entity pages than the rules look for, the rest are not matched"
                );
            }
            let vocabulary = resolve_vocabulary(&self.config);
            let apply = ApplyContext {
                store: ctx.store,
                config: &self.config,
                vocabulary: &vocabulary,
                write_source: &ctx.source,
            };
            let counts = apply_rules(&apply, &inputs, &known).await?;
            info!(
                ?counts,
                inputs = inputs.len(),
                "extraction: rules pass done"
            );
        }
        advance(ctx, window.end).await
    }

    /// The oldest `max_events_per_run` events after the rules cursor, up to
    /// what the store has applied, or `None` when there are none.
    async fn window(&self, ctx: &ExtractCtx<'_>) -> anyhow::Result<Option<Window>> {
        let Some(applied) = ctx.store.last_applied_offset().await? else {
            return Ok(None);
        };
        let from = ctx.store.extraction_cursor(ExtractorName::Rules).await?;
        let mut records = self.reader.scan_through(from, applied);
        let mut events = Vec::new();
        while events.len() < self.config.max_events_per_run {
            let Some(record) = records.next().await else {
                break;
            };
            let record = record.context("could not read the event log")?;
            events.push((record.offset, record.event));
        }
        Ok(events
            .last()
            .map(|&(end, _)| end)
            .map(|end| Window { events, end }))
    }
}

async fn advance(ctx: &ExtractCtx<'_>, offset: LogOffset) -> anyhow::Result<()> {
    ctx.store
        .advance_extraction_cursor(ExtractorName::Rules, offset)
        .await
        .context("could not move the extraction cursor")?;
    Ok(())
}
