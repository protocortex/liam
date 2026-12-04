// SPDX-License-Identifier: Apache-2.0
//! Turns the facts the rules find into store writes, each under its source's
//! trust.

use liam_store::{
    ArbitrationCaps, ArbitrationOutcome, DefaultGraph, Error, Millis, NewFact, PredicateSpec,
    Vocabulary, FOREVER, MAX_FACTS_PER_BATCH,
};
use tracing::warn;

use super::inputs::ExtractionInput;
use super::rules::{extract_rules, RuleFact, RULES_EXTRACTOR, RULES_EXTRACTOR_VERSION};
use crate::config::ExtractionConfig;

/// The rules match text exactly, so they are as sure as a fact can be.
const RULE_CONFIDENCE: f64 = 1.0;

/// What the store needs to know to write the facts.
pub struct ApplyContext<'a> {
    pub store: &'a DefaultGraph,
    pub config: &'a ExtractionConfig,
    pub vocabulary: &'a Vocabulary,
    pub write_source: &'a str,
}

/// What applying the rule facts did.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct ApplyCounts {
    pub written: usize,
    pub dropped: usize,
}

#[derive(Debug)]
pub enum ApplyError {
    /// The store refused the facts on their content, which a retry repeats.
    Rejected(String),
    /// The store failed for a reason that says nothing about the facts.
    Store(Error),
}

impl std::fmt::Display for ApplyError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Rejected(why) => write!(f, "the store refused the facts: {why}"),
            Self::Store(error) => write!(f, "the store failed: {error}"),
        }
    }
}

impl std::error::Error for ApplyError {}

impl From<Error> for ApplyError {
    fn from(error: Error) -> Self {
        match error {
            Error::FactInBatch { source, .. } => Self::from(*source),
            Error::InvalidFactInterval { .. }
            | Error::InvalidFactTrust(_)
            | Error::FactWithoutSource
            | Error::InvalidScope(_) => Self::Rejected(error.to_string()),
            other => Self::Store(other),
        }
    }
}

/// Writes the facts the rules find in `inputs`. One input's facts are one
/// write, so a fact the store refuses costs only that input's facts.
pub async fn apply_rules(
    ctx: &ApplyContext<'_>,
    inputs: &[ExtractionInput],
    known_entities: &[String],
) -> Result<ApplyCounts, ApplyError> {
    let mut counts = ApplyCounts::default();
    for input in inputs {
        let mut found: Vec<(NewFact, PredicateSpec)> = extract_rules(
            &input.event_id,
            &input.text,
            known_entities,
            ctx.config.max_event_chars,
        )
        .into_iter()
        .map(|fact| rule_fact(ctx, input, fact))
        .collect();
        let attempted = found.len();
        match flush_asserted(ctx, &mut found, &mut counts).await {
            Ok(()) => {}
            Err(ApplyError::Rejected(why)) => {
                warn!(event_id = %input.event_id, %why, "the store refused an event's rule facts");
                counts.dropped += attempted;
            }
            Err(error) => return Err(error),
        }
    }
    Ok(counts)
}

fn rule_fact(
    ctx: &ApplyContext<'_>,
    input: &ExtractionInput,
    fact: RuleFact,
) -> (NewFact, PredicateSpec) {
    let spec = ctx.vocabulary.spec(&fact.predicate);
    let new = NewFact {
        subject: fact.subject,
        predicate: fact.predicate,
        object: fact.object,
        scope: input.scope.clone(),
        valid_from: input.observed_at,
        valid_until: FOREVER,
        evidence_at: evidence_time(input),
        confidence: RULE_CONFIDENCE,
        trust_score: source_trust(ctx.config, input),
        extractor: RULES_EXTRACTOR,
        extractor_version: RULES_EXTRACTOR_VERSION.to_string(),
        source_event_ids: vec![fact.source_event_id],
    };
    (new, spec)
}

async fn flush_asserted(
    ctx: &ApplyContext<'_>,
    asserted: &mut Vec<(NewFact, PredicateSpec)>,
    counts: &mut ApplyCounts,
) -> Result<(), ApplyError> {
    let caps = ArbitrationCaps {
        max_competing_per_key: ctx.config.max_competing_per_key,
    };
    for chunk in std::mem::take(asserted)
        .chunks(MAX_FACTS_PER_BATCH)
        .map(<[_]>::to_vec)
    {
        for outcome in ctx
            .store
            .assert_facts(chunk, ctx.write_source, caps)
            .await?
        {
            match outcome {
                ArbitrationOutcome::Suppressed => counts.dropped += 1,
                ArbitrationOutcome::Corroborated { changed: false, .. } => {}
                _ => counts.written += 1,
            }
        }
    }
    Ok(())
}

/// What the configuration trusts the event's writer to say.
fn source_trust(config: &ExtractionConfig, input: &ExtractionInput) -> f64 {
    config
        .trust
        .get(&input.source)
        .copied()
        .unwrap_or(config.default_trust)
}

/// When the event's claim was last known to hold: the earlier of when it was
/// observed and when it was ingested.
fn evidence_time(input: &ExtractionInput) -> Millis {
    input.observed_at.min(input.ingested_at)
}

#[cfg(test)]
mod error_text_tests;
