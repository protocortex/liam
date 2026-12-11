// SPDX-License-Identifier: Apache-2.0
//! The notice for a store whose vectors the configured embedder will not use.
//! The start logs it and `liam doctor` prints it; neither stops anything.

use std::path::Path;

use crate::config::Config;
use crate::embedder_fingerprint::holds_local_vectors;
use crate::models::NONE_PROVIDER;

/// Said when a store holds arctic vectors but the provider is none.
pub const LOCAL_VECTORS_WARNING: &str =
    "the store holds arctic vectors and recall is keyword-only until embedder.provider = \
     \"local\" in liam.toml";

/// Follows the reason the record could not be read.
const UNREADABLE_RECORD_ADVICE: &str =
    "the store may hold arctic vectors, and recall is keyword-only while embedder.provider is \
     none; set embedder.provider = \"local\" in liam.toml if it was built with the local embedder";

/// The reason the record could not be read, then what to do about the vectors.
pub(crate) fn unreadable_record_notice(error: &anyhow::Error) -> String {
    let reason = format!("{error:#}");
    format!(
        "{}: {UNREADABLE_RECORD_ADVICE}",
        reason.trim_end_matches('.')
    )
}

/// What the start and `liam doctor` say about the store's vectors, if anything.
pub fn unused_vectors_notice(database: &Path, config: &Config) -> Option<String> {
    if config.embedder.provider != NONE_PROVIDER {
        return None;
    }
    match holds_local_vectors(database) {
        Ok(true) => Some(LOCAL_VECTORS_WARNING.to_owned()),
        Ok(false) => None,
        Err(error) => Some(unreadable_record_notice(&error)),
    }
}

/// Logs the notice, once, as a warning.
pub fn warn_unused_vectors(database: &Path, config: &Config) {
    if let Some(notice) = unused_vectors_notice(database, config) {
        tracing::warn!("{notice}");
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::embedder_fingerprint::{
        fingerprint_path_for, record, verify_configured, EmbedderFingerprint,
    };
    use crate::models::{LOCAL_PROVIDER, MOCK_PROVIDER, NONE_PROVIDER};
    use crate::test_events::count_events;
    use tracing::Level;

    const TARGET: &str = "liam_daemon::embedder_start";
    const DATABASE_BYTES: &[u8] = b"existing rows";

    /// What sits beside the database.
    enum Sidecar {
        Absent,
        Provider(&'static str),
        /// A directory where the file should be, so reading it fails.
        Unreadable,
    }

    fn config_with(provider: &str) -> Config {
        let mut config = Config::with_mock_embedder();
        config.embedder.provider = provider.to_string();
        config
    }

    /// A database path in `dir` with the given sidecar; `data` makes the file hold rows.
    fn store(dir: &Path, data: bool, sidecar: &Sidecar) -> std::path::PathBuf {
        let database = dir.join("liam.db");
        if data {
            std::fs::write(&database, DATABASE_BYTES).unwrap();
        }
        match sidecar {
            Sidecar::Absent => {}
            Sidecar::Provider(provider) => {
                let fingerprint = EmbedderFingerprint {
                    provider: (*provider).to_string(),
                    ..EmbedderFingerprint::from_config(&Config::with_mock_embedder())
                };
                record(&database, &fingerprint).unwrap();
            }
            Sidecar::Unreadable => std::fs::create_dir(fingerprint_path_for(&database)).unwrap(),
        }
        database
    }

    #[test]
    fn a_local_record_under_none_warns_exactly_once_and_the_start_goes_on() {
        // Arrange
        let dir = tempfile::tempdir().unwrap();
        let database = store(dir.path(), true, &Sidecar::Provider(LOCAL_PROVIDER));
        let config = config_with(NONE_PROVIDER);
        let (events, _guard) = count_events(TARGET);

        // Act
        warn_unused_vectors(&database, &config);
        let verified = verify_configured(&database, &config);

        // Assert
        assert_eq!(events.at(Level::WARN), 1);
        assert!(verified.is_ok());
        assert_eq!(
            unused_vectors_notice(&database, &config).as_deref(),
            Some(LOCAL_VECTORS_WARNING)
        );
    }

    #[test]
    fn a_store_from_before_fingerprints_under_none_warns_exactly_once() {
        // Arrange
        let dir = tempfile::tempdir().unwrap();
        let database = store(dir.path(), true, &Sidecar::Absent);
        let (events, _guard) = count_events(TARGET);

        // Act
        warn_unused_vectors(&database, &config_with(NONE_PROVIDER));

        // Assert
        assert_eq!(events.at(Level::WARN), 1);
    }

    #[test]
    fn an_unreadable_record_under_none_warns_once_with_its_own_text_and_the_start_goes_on() {
        // Arrange
        let dir = tempfile::tempdir().unwrap();
        let database = store(dir.path(), true, &Sidecar::Unreadable);
        let config = config_with(NONE_PROVIDER);
        let (events, _guard) = count_events(TARGET);

        // Act
        warn_unused_vectors(&database, &config);
        let verified = verify_configured(&database, &config);

        // Assert
        assert_eq!(events.at(Level::WARN), 1);
        assert!(verified.is_ok());
        let notice = unused_vectors_notice(&database, &config).unwrap();
        assert_ne!(notice, LOCAL_VECTORS_WARNING);
        assert!(notice.contains("could not be read"), "{notice}");
    }

    #[test]
    fn stores_that_hold_no_arctic_vectors_or_a_provider_that_uses_them_stay_quiet() {
        for (name, data, sidecar, provider) in [
            ("a fresh store", false, Sidecar::Absent, NONE_PROVIDER),
            (
                "a none record",
                true,
                Sidecar::Provider(NONE_PROVIDER),
                NONE_PROVIDER,
            ),
            (
                "a mock record",
                true,
                Sidecar::Provider(MOCK_PROVIDER),
                NONE_PROVIDER,
            ),
            (
                "local provider",
                true,
                Sidecar::Provider(LOCAL_PROVIDER),
                LOCAL_PROVIDER,
            ),
            (
                "an unreadable record under mock",
                true,
                Sidecar::Unreadable,
                MOCK_PROVIDER,
            ),
        ] {
            // Arrange
            let dir = tempfile::tempdir().unwrap();
            let database = store(dir.path(), data, &sidecar);
            let (events, _guard) = count_events(TARGET);

            // Act
            warn_unused_vectors(&database, &config_with(provider));

            // Assert
            assert_eq!(events.at(Level::WARN), 0, "{name}");
            assert_eq!(
                unused_vectors_notice(&database, &config_with(provider)),
                None,
                "{name}"
            );
        }
    }
}
