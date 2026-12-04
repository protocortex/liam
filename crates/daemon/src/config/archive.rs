// SPDX-License-Identifier: Apache-2.0
//! The `[archive]` section: moving closed log partitions to another directory.
//! Nothing is ever deleted. Archiving is always on: a closed partition moves
//! once it is old enough.

use serde::Deserialize;
#[cfg(test)]
use serde::Serialize;

/// A relative `dir` is taken from the database's directory.
const DEFAULT_DIR: &str = "archive";
/// The warning for an `enabled` key left in an old config.
const REMOVED_ENABLED_WARNING: &str =
    "archive.enabled was removed and is ignored, closed partitions are always archived: \
     delete it from your liam.toml";
const DEFAULT_AFTER_DAYS: u32 = 90;
const DEFAULT_ZSTD_LEVEL: i32 = 3;
/// The levels zstd accepts.
const ZSTD_LEVELS: std::ops::RangeInclusive<i32> = 1..=22;

#[derive(Debug, Clone, PartialEq, Deserialize)]
#[cfg_attr(test, derive(Serialize))]
#[serde(default, deny_unknown_fields)]
pub struct ArchiveConfig {
    /// The removed `archive.enabled` key. Kept so an old `liam.toml` still
    /// loads, since `deny_unknown_fields` would reject it. Its value is
    /// ignored, see `removed_enabled_warning`.
    #[doc(hidden)]
    pub enabled: Option<toml::Value>,
    /// Archive a closed partition once its newest event is this many days old.
    pub after_days: u32,
    /// Where the archived partitions go. It is created on the first run.
    pub dir: String,
    /// The zstd level of the archived copy. Sealed bodies barely compress, so a
    /// higher level mostly costs time.
    pub zstd_level: i32,
}

impl Default for ArchiveConfig {
    fn default() -> Self {
        Self {
            enabled: None,
            after_days: DEFAULT_AFTER_DAYS,
            dir: DEFAULT_DIR.into(),
            zstd_level: DEFAULT_ZSTD_LEVEL,
        }
    }
}

impl ArchiveConfig {
    /// Expands `~` in `dir` once, so every reader sees the same path.
    pub(super) fn expand_paths(&mut self, home: &str) -> anyhow::Result<()> {
        self.dir = crate::models::resolve_path_with_home("archive.dir", &self.dir, home)?;
        Ok(())
    }

    /// The warning to log at start when the config still has the removed
    /// `enabled` key.
    pub fn removed_enabled_warning(&self) -> Option<&'static str> {
        self.enabled.as_ref().map(|_| REMOVED_ENABLED_WARNING)
    }

    pub fn validate(&self) -> anyhow::Result<()> {
        anyhow::ensure!(self.after_days > 0, "archive.after_days must be at least 1");
        anyhow::ensure!(
            ZSTD_LEVELS.contains(&self.zstd_level),
            "archive.zstd_level must be between {} and {}",
            ZSTD_LEVELS.start(),
            ZSTD_LEVELS.end()
        );
        anyhow::ensure!(!self.dir.trim().is_empty(), "archive.dir must not be empty");
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::Config;

    fn load(toml: &str) -> anyhow::Result<Config> {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("liam.toml");
        std::fs::write(&path, toml).unwrap();
        Config::load(&path)
    }

    const SAMPLE_CONFIG: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../liam.toml");
    const SOURCES: [&str; 4] = [
        concat!(env!("CARGO_MANIFEST_DIR"), "/src/consolidation_job.rs"),
        concat!(env!("CARGO_MANIFEST_DIR"), "/src/models.rs"),
        concat!(env!("CARGO_MANIFEST_DIR"), "/src/config.rs"),
        concat!(env!("CARGO_MANIFEST_DIR"), "/src/bin/liam.rs"),
    ];

    #[test]
    fn a_config_without_the_section_archives_to_the_default_directory() {
        // Act
        let config = load("[gc]\n").unwrap();

        // Assert
        assert_eq!(config.archive, ArchiveConfig::default());
        assert_eq!(Config::default().archive.dir, "archive");
        assert_eq!(Config::default().archive.after_days, 90);
        assert_eq!(config.archive.removed_enabled_warning(), None);
    }

    #[test]
    fn a_blank_directory_stops_the_load_and_a_set_one_is_kept() {
        // Act
        let blank = load("[archive]\ndir = \" \"\n").unwrap_err();
        let set = load("[archive]\ndir = \"/var/liam-archive\"\n").unwrap();

        // Assert
        assert!(format!("{blank:#}").contains("archive.dir"));
        assert_eq!(set.archive.dir, "/var/liam-archive");
    }

    #[test]
    fn a_removed_enabled_key_loads_and_yields_one_warning() {
        for value in ["true", "false"] {
            // Arrange
            let text = format!("[archive]\nenabled = {value}\n");

            // Act
            let loaded = load(&text).unwrap();

            // Assert
            let warning = loaded.archive.removed_enabled_warning().unwrap();
            assert!(warning.contains("archive.enabled was removed"), "{warning}");
            assert!(warning.contains("delete it"), "{warning}");
            let warnings = loaded.removed_key_warnings();
            assert_eq!(
                warnings
                    .iter()
                    .filter(|w| w.contains("archive.enabled"))
                    .count(),
                1,
                "{warnings:?}"
            );
        }
    }

    #[test]
    fn no_archive_enable_flag_is_read_by_the_code_or_set_in_the_sample_config() {
        // Built from parts so this test's own source never matches.
        let needle = ["archive", ".enabled"].concat();

        // Act
        let in_code: Vec<&str> = SOURCES
            .into_iter()
            .filter(|path| std::fs::read_to_string(path).unwrap().contains(&needle))
            .collect();
        let sample = std::fs::read_to_string(SAMPLE_CONFIG).unwrap();
        let in_sample = sample
            .lines()
            .skip_while(|line| line.trim() != "[archive]")
            .skip(1)
            .take_while(|line| !line.starts_with('['))
            .any(|line| line.trim_start().starts_with("enabled"));

        // Assert
        assert!(in_code.is_empty(), "{in_code:?}");
        assert!(!in_sample);
    }

    #[test]
    fn the_age_and_the_level_are_checked_and_unknown_keys_fail() {
        // Act
        let no_age = load("[archive]\nafter_days = 0\n").unwrap_err();
        let low = load("[archive]\nzstd_level = 0\n").unwrap_err();
        let high = load("[archive]\nzstd_level = 23\n").unwrap_err();
        let unknown = load("[archive]\nretain_days = 3\n").unwrap_err();

        // Assert
        assert!(format!("{no_age:#}").contains("archive.after_days"));
        assert!(format!("{low:#}").contains("archive.zstd_level"));
        assert!(format!("{high:#}").contains("archive.zstd_level"));
        assert!(format!("{unknown:#}").contains("retain_days"));
    }
}
