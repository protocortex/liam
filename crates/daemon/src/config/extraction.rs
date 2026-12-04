// SPDX-License-Identifier: Apache-2.0
//! The `[extraction]` section: turning log events into subject/predicate/object
//! facts. Off unless `enabled`.

use std::collections::{BTreeMap, HashMap};

use liam_store::{ArbitrationCaps, Cardinality, Grounding, MatchMode, PredicateSpec, Vocabulary};
use serde::Deserialize;

/// Trust given to a source the `[extraction.trust]` table does not name.
const DEFAULT_TRUST: f64 = 0.5;
const DEFAULT_MAX_EVENTS_PER_RUN: usize = 200;
const DEFAULT_MIN_EVENT_CHARS: usize = 40;
/// The longest event text the rules read; a longer event is cut to this.
const DEFAULT_MAX_EVENT_CHARS: usize = 8192;

#[derive(Debug, Clone, PartialEq, Deserialize)]
// Serialized only by the test that lists the keys the docs must cover.
#[cfg_attr(test, derive(serde::Serialize))]
#[serde(default, deny_unknown_fields)]
pub struct ExtractionConfig {
    /// When false the whole extraction hook is a no-op.
    pub enabled: bool,
    pub max_events_per_run: usize,
    pub min_event_chars: usize,
    pub max_event_chars: usize,
    pub max_competing_per_key: usize,
    pub default_trust: f64,
    /// Source name to trust score; `backfill` names the backfilled history.
    pub trust: HashMap<String, f64>,
    /// Predicate name to its rules, over the built-in vocabulary.
    pub predicates: HashMap<String, PredicateOverride>,
}

/// Fields left out keep the built-in value, or the undeclared-predicate
/// default for a predicate the built-ins do not know.
#[derive(Debug, Clone, Copy, PartialEq, Deserialize)]
#[cfg_attr(test, derive(serde::Serialize))]
#[serde(deny_unknown_fields)]
pub struct PredicateOverride {
    #[cfg_attr(test, serde(skip_serializing))]
    pub cardinality: Option<Cardinality>,
    #[serde(rename = "match")]
    #[cfg_attr(test, serde(skip_serializing))]
    pub match_mode: Option<MatchMode>,
    #[cfg_attr(test, serde(skip_serializing))]
    pub grounding: Option<Grounding>,
}

impl Default for ExtractionConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            max_events_per_run: DEFAULT_MAX_EVENTS_PER_RUN,
            min_event_chars: DEFAULT_MIN_EVENT_CHARS,
            max_event_chars: DEFAULT_MAX_EVENT_CHARS,
            max_competing_per_key: ArbitrationCaps::DEFAULT_MAX_COMPETING_PER_KEY,
            default_trust: DEFAULT_TRUST,
            trust: HashMap::new(),
            predicates: HashMap::new(),
        }
    }
}

impl ExtractionConfig {
    /// Rejects values extraction cannot run with, naming the key to fix.
    pub fn validate(&self) -> anyhow::Result<()> {
        // A zero here makes extraction a silent no-op.
        for (key, value) in [
            ("max_events_per_run", self.max_events_per_run),
            ("max_event_chars", self.max_event_chars),
            ("max_competing_per_key", self.max_competing_per_key),
        ] {
            anyhow::ensure!(value > 0, "extraction.{key} must be at least 1");
        }
        ensure_unit_interval("extraction.default_trust", self.default_trust)?;
        for (source, score) in &self.trust {
            ensure_unit_interval(&format!("extraction.trust.{source}"), *score)?;
        }
        Ok(())
    }
}

/// The built-in vocabulary with the configured predicates merged over it. The
/// one source of cardinality, match mode, and grounding for every extraction
/// step.
pub fn resolve_vocabulary(config: &ExtractionConfig) -> Vocabulary {
    Vocabulary::new(merged_specs(config))
}

fn merged_specs(config: &ExtractionConfig) -> BTreeMap<String, PredicateSpec> {
    let mut specs: BTreeMap<String, PredicateSpec> = BUILT_IN_PREDICATES
        .iter()
        .map(|(name, spec)| ((*name).to_string(), *spec))
        .collect();
    for (name, over) in &config.predicates {
        let base = specs.get(name).copied().unwrap_or_default();
        specs.insert(
            name.clone(),
            PredicateSpec {
                cardinality: over.cardinality.unwrap_or(base.cardinality),
                match_mode: over.match_mode.unwrap_or(base.match_mode),
                grounding: over.grounding.unwrap_or(base.grounding),
            },
        );
    }
    specs
}

/// A number must be a real score in `[0.0, 1.0]`; NaN fails the range check.
fn ensure_unit_interval(key: &str, value: f64) -> anyhow::Result<()> {
    anyhow::ensure!(
        (0.0..=1.0).contains(&value),
        "{key} must be between 0.0 and 1.0, got {value}"
    );
    Ok(())
}

const SINGLE_EXACT_TEXT: PredicateSpec = PredicateSpec {
    cardinality: Cardinality::One,
    match_mode: MatchMode::Exact,
    grounding: Grounding::Text,
};

/// Predicates the rules extractor knows without any
/// configuration. A name left out is many-valued, which never destroys a fact.
const BUILT_IN_PREDICATES: [(&str, PredicateSpec); 11] = [
    (
        "lives_in",
        PredicateSpec {
            match_mode: MatchMode::Contains,
            ..SINGLE_EXACT_TEXT
        },
    ),
    ("works_at", SINGLE_EXACT_TEXT),
    ("has_title", SINGLE_EXACT_TEXT),
    (
        "born_on",
        PredicateSpec {
            grounding: Grounding::Date,
            ..SINGLE_EXACT_TEXT
        },
    ),
    ("status", SINGLE_EXACT_TEXT),
    ("knows", MANY_EXACT_TEXT),
    ("member_of", MANY_EXACT_TEXT),
    ("mentioned_in", MANY_EXACT_TEXT),
    ("references_date", MANY_EXACT_TEXT),
    ("references_url", MANY_EXACT_TEXT),
    ("references_id", MANY_EXACT_TEXT),
];

const MANY_EXACT_TEXT: PredicateSpec = PredicateSpec {
    cardinality: Cardinality::Many,
    match_mode: MatchMode::Exact,
    grounding: Grounding::Text,
};

#[cfg(test)]
mod documented_keys;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::Config;
    use tempfile::TempDir;

    fn load(toml: &str) -> anyhow::Result<Config> {
        let dir = TempDir::new().expect("create temp dir");
        let path = dir.path().join("liam.toml");
        std::fs::write(&path, toml).expect("write config");
        Config::load(&path)
    }

    fn loaded_extraction(toml: &str) -> ExtractionConfig {
        load(toml).expect("config loads").extraction
    }

    fn error_of(toml: &str) -> String {
        format!("{:#}", load(toml).expect_err("config must be rejected"))
    }

    #[test]
    fn an_unknown_key_under_extraction_fails_loudly() {
        // Arrange
        let toml = "[extraction]\nbogus = 1\n";

        // Act
        let message = error_of(toml);

        // Assert
        assert!(message.contains("bogus"), "{message}");
    }

    #[test]
    fn no_extraction_section_gives_the_documented_defaults() {
        // Arrange / Act
        let config = loaded_extraction("");

        // Assert
        assert_eq!(config, ExtractionConfig::default());
        assert!(!config.enabled);
        assert_eq!(config.max_events_per_run, 200);
        assert_eq!(config.min_event_chars, 40);
        assert_eq!(config.max_event_chars, 8192);
        assert!(config.trust.is_empty());
        assert!(config.predicates.is_empty());
        assert_eq!(config.max_competing_per_key, 5);
        assert_eq!(config.default_trust, 0.5);
    }

    #[test]
    fn numeric_keys_are_validated() {
        // Arrange: (toml line, whether the load must succeed)
        let rows = [
            ("max_events_per_run = 0", false),
            ("max_competing_per_key = 0", false),
            ("max_event_chars = 0", false),
            ("max_events_per_run = 1", true),
            ("max_competing_per_key = 1", true),
            ("max_event_chars = 1", true),
            ("default_trust = -0.5", false),
            ("default_trust = nan", false),
            ("default_trust = 1.0", true),
        ];

        for (line, accepted) in rows {
            // Act
            let result = load(&format!("[extraction]\n{line}\n"));

            // Assert
            assert_eq!(result.is_ok(), accepted, "{line}: {result:?}");
        }
    }

    #[test]
    fn trust_scores_must_be_in_range() {
        // Arrange: (toml line, whether the load must succeed)
        let rows = [
            ("backfill = 0.0", true),
            ("backfill = 1.0", true),
            ("backfill = 1.1", false),
            ("notetaker = -0.1", false),
            ("notetaker = nan", false),
        ];

        for (line, accepted) in rows {
            // Act
            let result = load(&format!("[extraction.trust]\n{line}\n"));

            // Assert
            assert_eq!(result.is_ok(), accepted, "{line}: {result:?}");
        }
    }

    #[test]
    fn a_producer_id_may_not_collide_with_the_consolidation_tag() {
        // Arrange: (client id, whether the load must succeed)
        let rows = [
            ("consolidation", false),
            ("Consolidation", false),
            ("consolidation-bot", false),
            ("my-consolidation", true),
            ("notetaker", true),
        ];

        for (id, accepted) in rows {
            // Act
            let result = load(&format!("[producers.clients]\nsome-client = \"{id}\"\n"));

            // Assert
            assert_eq!(result.is_ok(), accepted, "{id}: {result:?}");
        }
    }

    #[test]
    fn the_unknown_producer_id_is_held_to_the_same_rule() {
        // Arrange / Act
        let message = error_of("[producers]\nunknown_id = \"consolidation-x\"\n");

        // Assert
        assert!(message.contains("consolidation"), "{message}");
    }

    #[test]
    fn a_cardinality_other_than_one_or_many_fails() {
        // Arrange
        let toml = "[extraction.predicates]\nworks_at = { cardinality = \"several\" }\n";

        // Act
        let message = error_of(toml);

        // Assert
        assert!(message.contains("several"), "{message}");
    }

    #[test]
    fn a_misspelled_key_inside_a_predicate_override_fails() {
        // Arrange
        let toml = "[extraction.predicates]\nworks_at = { cardnality = \"one\" }\n";

        // Act
        let message = error_of(toml);

        // Assert
        assert!(message.contains("cardnality"), "{message}");
    }

    #[test]
    fn built_in_predicates_hold_without_overrides() {
        // Arrange
        let vocabulary = resolve_vocabulary(&ExtractionConfig::default());

        // Act
        let lives_in = vocabulary.spec("lives_in");
        let born_on = vocabulary.spec("born_on");
        let knows = vocabulary.spec("knows");

        // Assert
        assert_eq!(lives_in.cardinality, Cardinality::One);
        assert_eq!(lives_in.match_mode, MatchMode::Contains);
        assert_eq!(born_on.cardinality, Cardinality::One);
        assert_eq!(born_on.grounding, Grounding::Date);
        assert_eq!(vocabulary.spec("works_at").match_mode, MatchMode::Exact);
        for single in ["has_title", "status"] {
            assert_eq!(vocabulary.spec(single).cardinality, Cardinality::One);
        }
        assert_eq!(knows.cardinality, Cardinality::Many);
        for rules_predicate in [
            "mentioned_in",
            "references_date",
            "references_url",
            "references_id",
            "member_of",
        ] {
            assert_eq!(
                vocabulary.spec(rules_predicate).cardinality,
                Cardinality::Many,
                "{rules_predicate}"
            );
        }
    }

    #[test]
    fn a_configured_predicate_overrides_the_built_in_and_keeps_its_other_fields() {
        // Arrange
        let config = loaded_extraction(
            "[extraction.predicates]\n\
             works_at = { cardinality = \"many\" }\n\
             lives_in = { match = \"exact\" }\n\
             speaks = { cardinality = \"one\", grounding = \"date\" }\n",
        );

        // Act
        let vocabulary = resolve_vocabulary(&config);

        // Assert
        assert_eq!(vocabulary.spec("works_at").cardinality, Cardinality::Many);
        let lives_in = vocabulary.spec("lives_in");
        assert_eq!(lives_in.match_mode, MatchMode::Exact);
        assert_eq!(lives_in.cardinality, Cardinality::One);
        let speaks = vocabulary.spec("speaks");
        assert_eq!(speaks.cardinality, Cardinality::One);
        assert_eq!(speaks.grounding, Grounding::Date);
        assert_eq!(speaks.match_mode, MatchMode::Exact);
    }

    #[test]
    fn an_unknown_predicate_resolves_to_many_with_exact_matching() {
        // Arrange
        let vocabulary = resolve_vocabulary(&ExtractionConfig::default());

        // Act
        let spec = vocabulary.spec("resides_in");

        // Assert
        assert_eq!(spec.cardinality, Cardinality::Many);
        assert_eq!(spec.match_mode, MatchMode::Exact);
    }
}
