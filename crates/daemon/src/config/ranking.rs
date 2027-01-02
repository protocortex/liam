// SPDX-License-Identifier: Apache-2.0
//! The `[ranking]` section: how far recorded verdicts move a hit's score.

use crate::recall::MAX_RECALL_K;
use liam_store::DEFAULT_FEEDBACK_RANK_WEIGHT;
use serde::Deserialize;
#[cfg(test)]
use serde::Serialize;

/// Days a logged recall example is kept by default.
pub const DEFAULT_LOG_RETENTION_DAYS: u32 = 90;
/// Most logged examples kept by default.
pub const DEFAULT_LOG_MAX_ROWS: u32 = 50_000;
/// Least value of `log_retention_days`.
const MIN_LOG_RETENTION_DAYS: u32 = 1;
/// Least value of `log_max_rows`: the largest number of hits one recall returns.
const MIN_LOG_MAX_ROWS: u32 = MAX_RECALL_K as u32;

#[derive(Debug, Clone, PartialEq, Deserialize)]
#[cfg_attr(test, derive(Serialize))]
#[serde(default, deny_unknown_fields)]
pub struct RankingConfig {
    /// Share of a top rank that a lineage's net counted verdicts can add to or
    /// take from a hit's fused score. Zero turns the bonus off.
    pub feedback_weight: f64,
    /// Whether recalls are logged as examples. Off logs nothing new, and old
    /// rows still age out.
    pub log_examples: bool,
    /// Days a logged example is kept. At least 1.
    pub log_retention_days: u32,
    /// Most logged examples kept. At least 32.
    pub log_max_rows: u32,
}

impl Default for RankingConfig {
    fn default() -> Self {
        Self {
            feedback_weight: DEFAULT_FEEDBACK_RANK_WEIGHT,
            log_examples: true,
            log_retention_days: DEFAULT_LOG_RETENTION_DAYS,
            log_max_rows: DEFAULT_LOG_MAX_ROWS,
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
        anyhow::ensure!(
            self.log_retention_days >= MIN_LOG_RETENTION_DAYS,
            "ranking.log_retention_days must be at least {MIN_LOG_RETENTION_DAYS}, got {}",
            self.log_retention_days
        );
        anyhow::ensure!(
            self.log_max_rows >= MIN_LOG_MAX_ROWS,
            "ranking.log_max_rows must be at least {MIN_LOG_MAX_ROWS}, got {}",
            self.log_max_rows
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

    #[test]
    fn a_config_without_the_section_gets_the_log_defaults() {
        // Act
        let config = load("[gc]\n").unwrap();

        // Assert
        assert!(config.ranking.log_examples);
        assert_eq!(config.ranking.log_retention_days, 90);
        assert_eq!(config.ranking.log_max_rows, 50_000);
    }

    #[test]
    fn each_log_key_parses() {
        // Act
        let config =
            load("[ranking]\nlog_examples = false\nlog_retention_days = 7\nlog_max_rows = 4096\n")
                .unwrap();

        // Assert
        assert!(!config.ranking.log_examples);
        assert_eq!(config.ranking.log_retention_days, 7);
        assert_eq!(config.ranking.log_max_rows, 4096);
    }

    #[test]
    fn the_log_limits_are_enforced_at_their_edges() {
        for (key, value, loads) in [
            ("log_retention_days", 0, false),
            ("log_retention_days", 1, true),
            ("log_max_rows", 31, false),
            ("log_max_rows", 32, true),
        ] {
            // Act
            let loaded = load(&format!("[ranking]\n{key} = {value}\n"));

            // Assert
            match loaded {
                Ok(_) => assert!(loads, "{key} = {value} should fail"),
                Err(error) => {
                    assert!(!loads, "{key} = {value} should load: {error:#}");
                    let message = format!("{error:#}");
                    assert!(
                        message.contains(&format!("ranking.{key}")),
                        "{key} = {value}: {message}"
                    );
                }
            }
        }
    }

    #[test]
    fn the_shipped_default_file_matches_the_compiled_in_default() {
        // Act
        let shipped = load(crate::config::DEFAULT_CONFIG_TOML).unwrap();

        // Assert
        assert_eq!(shipped.ranking, RankingConfig::default());
    }
}
