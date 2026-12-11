// SPDX-License-Identifier: Apache-2.0
//! The `[ranking]` section: how far recorded verdicts move a hit's score.

use liam_store::DEFAULT_FEEDBACK_RANK_WEIGHT;
use serde::Deserialize;
#[cfg(test)]
use serde::Serialize;

#[derive(Debug, Clone, PartialEq, Deserialize)]
#[cfg_attr(test, derive(Serialize))]
#[serde(default, deny_unknown_fields)]
pub struct RankingConfig {
    /// Share of a top rank that a lineage's net counted verdicts can add to or
    /// take from a hit's fused score. Zero turns the bonus off.
    pub feedback_weight: f64,
}

impl Default for RankingConfig {
    fn default() -> Self {
        Self {
            feedback_weight: DEFAULT_FEEDBACK_RANK_WEIGHT,
        }
    }
}

impl RankingConfig {
    pub fn validate(&self) -> anyhow::Result<()> {
        anyhow::ensure!(
            (0.0..=1.0).contains(&self.feedback_weight),
            "ranking.feedback_weight must be between 0 and 1, got {}",
            self.feedback_weight
        );
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::Config;

    const PARSED_WEIGHT: f64 = 0.25;

    fn load(toml: &str) -> anyhow::Result<Config> {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("liam.toml");
        std::fs::write(&path, toml).unwrap();
        Config::load(&path)
    }

    #[test]
    fn a_config_without_the_section_gets_the_store_default() {
        // Act
        let config = load("[gc]\n").unwrap();

        // Assert
        assert_eq!(config.ranking.feedback_weight, DEFAULT_FEEDBACK_RANK_WEIGHT);
    }

    #[test]
    fn a_weight_in_range_parses() {
        // Act
        let config = load(&format!("[ranking]\nfeedback_weight = {PARSED_WEIGHT}\n")).unwrap();

        // Assert
        assert_eq!(config.ranking.feedback_weight, PARSED_WEIGHT);
    }

    #[test]
    fn the_bounds_zero_and_one_are_accepted() {
        for weight in ["0.0", "1.0"] {
            // Act
            let loaded = load(&format!("[ranking]\nfeedback_weight = {weight}\n"));

            // Assert
            assert!(loaded.is_ok(), "{weight}");
        }
    }

    #[test]
    fn a_negative_nan_or_too_large_weight_fails_naming_the_key() {
        for weight in ["-0.1", "nan", "1.5"] {
            // Act
            let error = format!(
                "{:#}",
                load(&format!("[ranking]\nfeedback_weight = {weight}\n")).unwrap_err()
            );

            // Assert
            assert!(
                error.contains("ranking.feedback_weight"),
                "{weight}: {error}"
            );
        }
    }
}
