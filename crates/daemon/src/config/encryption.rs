// SPDX-License-Identifier: Apache-2.0
//! The `[encryption]` section: which master key wraps the log's data keys.
//! Every log is encrypted. The section only chooses where the key lives.

use serde::Deserialize;
#[cfg(test)]
use serde::Serialize;

/// Where the master key lives.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[cfg_attr(test, derive(Serialize))]
#[serde(rename_all = "lowercase")]
pub enum MasterKeySource {
    /// The macOS login keychain.
    Keychain,
    /// A key file only its owner may read, named by `key_file`.
    File,
}

#[derive(Debug, Clone, Default, PartialEq, Deserialize)]
#[cfg_attr(test, derive(Serialize))]
#[serde(default, deny_unknown_fields)]
pub struct EncryptionConfig {
    /// Where the master key lives. Unset uses the macOS login keychain on
    /// macOS and a key file elsewhere. A log that predates encryption and
    /// holds plaintext stays plaintext until this is set, and then only new
    /// events are sealed: `liamd encrypt-log` seals the rest.
    pub master_key: Option<MasterKeySource>,
    /// The key file for `master_key = "file"`. Unset uses `~/.liam/master.key`
    /// where the default source is a file. Not allowed with the keychain.
    pub key_file: Option<String>,
}

impl MasterKeySource {
    /// The login keychain where macOS has one, else a key file.
    #[cfg(target_os = "macos")]
    pub const PLATFORM_DEFAULT: Self = Self::Keychain;
    #[cfg(not(target_os = "macos"))]
    pub const PLATFORM_DEFAULT: Self = Self::File;
}

impl EncryptionConfig {
    /// The source in use: the one chosen, else the platform default.
    pub fn source(&self) -> MasterKeySource {
        self.master_key.unwrap_or(MasterKeySource::PLATFORM_DEFAULT)
    }

    /// Expands `~` in `key_file` once, so every reader sees the same path.
    pub(super) fn expand_paths(&mut self, home: &str) -> anyhow::Result<()> {
        if let Some(text) = self.key_file.as_deref() {
            self.key_file = Some(crate::models::resolve_path_with_home(
                "encryption.key_file",
                text,
                home,
            )?);
        }
        Ok(())
    }

    /// Rejects a source without what it needs, naming the key to fix.
    pub fn validate(&self) -> anyhow::Result<()> {
        match (self.master_key, self.key_file.as_deref()) {
            (Some(MasterKeySource::File), None) => {
                anyhow::bail!(
                    "encryption.key_file is required when encryption.master_key = \"file\""
                )
            }
            (Some(MasterKeySource::File), Some(path)) => {
                anyhow::ensure!(
                    !path.trim().is_empty(),
                    "encryption.key_file must not be empty"
                );
            }
            (Some(MasterKeySource::Keychain), Some(_)) => {
                anyhow::bail!(
                    "encryption.key_file only applies when encryption.master_key = \"file\""
                )
            }
            (None, Some(_)) => {
                anyhow::bail!("encryption.key_file is set but encryption.master_key is not")
            }
            (Some(MasterKeySource::Keychain), None) | (None, None) => {}
        }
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

    #[test]
    fn a_config_without_the_section_uses_the_platform_default_source() {
        // Act
        let config = load("[gc]\n").unwrap();

        // Assert
        assert_eq!(config.encryption, EncryptionConfig::default());
        assert_eq!(
            config.encryption.source(),
            MasterKeySource::PLATFORM_DEFAULT
        );
    }

    #[test]
    fn keychain_and_file_sources_parse() {
        // Act
        let keychain = load("[encryption]\nmaster_key = \"keychain\"\n").unwrap();
        let file =
            load("[encryption]\nmaster_key = \"file\"\nkey_file = \"/keys/master\"\n").unwrap();

        // Assert
        assert_eq!(
            keychain.encryption.master_key,
            Some(MasterKeySource::Keychain)
        );
        assert_eq!(keychain.encryption.source(), MasterKeySource::Keychain);
        assert_eq!(file.encryption.master_key, Some(MasterKeySource::File));
        assert_eq!(file.encryption.key_file.as_deref(), Some("/keys/master"));
    }

    #[test]
    fn a_tilde_in_the_key_file_is_expanded() {
        // Arrange
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("liam.toml");
        std::fs::write(
            &path,
            "[encryption]\nmaster_key = \"file\"\nkey_file = \"~/m.key\"\n",
        )
        .unwrap();

        // Act
        let config = Config::load_with_home(&path, "/home/alice").unwrap();

        // Assert
        assert_eq!(
            config.encryption.key_file.as_deref(),
            Some("/home/alice/m.key")
        );
    }

    #[test]
    fn invalid_sections_fail_naming_the_key() {
        for (toml, expected) in [
            (
                "[encryption]\nmaster_key = \"file\"\n",
                "encryption.key_file is required",
            ),
            (
                "[encryption]\nmaster_key = \"file\"\nkey_file = \" \"\n",
                "must not be empty",
            ),
            (
                "[encryption]\nmaster_key = \"keychain\"\nkey_file = \"/k\"\n",
                "only applies",
            ),
            ("[encryption]\nkey_file = \"/k\"\n", "master_key is not"),
        ] {
            // Act
            let error = load(toml).unwrap_err().to_string();

            // Assert
            assert!(error.contains(expected), "{toml}: {error}");
        }
    }

    #[test]
    fn an_unknown_provider_or_key_is_rejected() {
        // Act
        let provider = load("[encryption]\nmaster_key = \"vault\"\n");
        let key = load("[encryption]\nmaster_ky = \"file\"\n");

        // Assert
        assert!(provider.is_err());
        assert!(key.is_err());
    }
}
