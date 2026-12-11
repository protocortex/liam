// SPDX-License-Identifier: Apache-2.0
//! Keeps an installed store on the local embedder across the change of the
//! default provider: `liam upgrade` writes `provider = "local"` into a config
//! that never named a provider, when the store was built with the local model.

use std::io::Write;
use std::path::{Path, PathBuf};

use anyhow::Context;
use liam_log::private_fs::private_file_options;

use crate::config::provider_line_present;
use crate::embedder_fingerprint;
use crate::embedder_start::unreadable_record_notice;

const EMBEDDER_HEADER: &str = "[embedder]";
const PIN_KEY_VALUE: &str = "provider = \"local\"";
const LF: &str = "\n";
const CRLF: &str = "\r\n";

/// Pins `embedder.provider = "local"` in the config file when it names neither
/// a provider nor a profile and the store at `database` was built with the
/// local embedder. A missing file is created holding the pin in that case,
/// because `Config::load` would otherwise fall back to the none default.
pub fn pin_local_provider(config_path: &Path, database: &Path) -> anyhow::Result<()> {
    let text = match std::fs::read_to_string(config_path) {
        Ok(text) => text,
        Err(source) if source.kind() == std::io::ErrorKind::NotFound => {
            if store_was_built_locally(database) {
                write_atomically(config_path, &with_pin(""))?;
                tracing::info!(
                    config = %config_path.display(),
                    "created the config with embedder.provider = \"local\" so the store keeps \
                     the embedder it was built with"
                );
            }
            return Ok(());
        }
        Err(source) => {
            return Err(source).with_context(|| {
                format!("could not read the config file {}", config_path.display())
            })
        }
    };
    // The message matches `Config::load`, so the caller reports one error either way.
    let value: toml::Value = toml::from_str(&text).map_err(|error| {
        anyhow::anyhow!(
            "could not parse the config file {}: {error}",
            config_path.display()
        )
    })?;
    if names_embedder_choice(&value) {
        return Ok(());
    }
    if !store_was_built_locally(database) {
        return Ok(());
    }
    let pinned = with_pin(&text);
    if toml::from_str::<toml::Value>(&pinned).is_err() {
        tracing::warn!(
            config = %config_path.display(),
            "the config file could not take a provider line, so it is left as it is: add \
             `provider = \"local\"` under [embedder] by hand if the store was built with the \
             local embedder"
        );
        return Ok(());
    }
    write_atomically(config_path, &pinned)?;
    tracing::info!(
        config = %config_path.display(),
        "pinned embedder.provider = \"local\" so the store keeps the embedder it was built with"
    );
    Ok(())
}

/// Whether the config already picks an embedder, by a provider or a profile line.
pub(crate) fn names_embedder_choice(value: &toml::Value) -> bool {
    provider_line_present(value)
        || value
            .get("embedder")
            .and_then(|embedder| embedder.get("profile"))
            .is_some()
}

/// Whether the store holds local vectors. A record that cannot be read counts
/// as no, with a warning.
fn store_was_built_locally(database: &Path) -> bool {
    match embedder_fingerprint::holds_local_vectors(database) {
        Ok(locally) => locally,
        Err(error) => {
            tracing::warn!("{}", unreadable_record_notice(&error));
            false
        }
    }
}

/// `text` with the provider line after the `[embedder]` header, or in a new
/// section at the end when there is no header. Every other byte stays.
pub(crate) fn with_pin(text: &str) -> String {
    let mut offset = 0;
    for line in text.split_inclusive('\n') {
        offset += line.len();
        if is_embedder_header(line) {
            let eol = if line.ends_with(CRLF) { CRLF } else { LF };
            let mut pinned = text[..offset].to_string();
            if line.ends_with(LF) {
                pinned.push_str(PIN_KEY_VALUE);
                pinned.push_str(eol);
            } else {
                pinned.push_str(eol);
                pinned.push_str(PIN_KEY_VALUE);
            }
            pinned.push_str(&text[offset..]);
            return pinned;
        }
    }
    let eol = if text.contains(CRLF) { CRLF } else { LF };
    let mut pinned = text.to_string();
    if !pinned.is_empty() && !pinned.ends_with(LF) {
        pinned.push_str(eol);
    }
    pinned.push_str(&format!("{EMBEDDER_HEADER}{eol}{PIN_KEY_VALUE}{eol}"));
    pinned
}

/// Whether the line is the `[embedder]` table header, with an optional
/// trailing comment.
fn is_embedder_header(line: &str) -> bool {
    line.trim_start()
        .strip_prefix(EMBEDDER_HEADER)
        .is_some_and(|rest| {
            let rest = rest.trim();
            rest.is_empty() || rest.starts_with('#')
        })
}

/// Replaces the file through a staged copy in the same directory, so a crash
/// leaves the old file or the new one. A symlink is followed, so the link
/// survives. The file keeps its permissions; a new one is owner-only.
pub(crate) fn write_atomically(path: &Path, text: &str) -> anyhow::Result<()> {
    let target = std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
    let permissions = std::fs::metadata(&target)
        .ok()
        .map(|metadata| metadata.permissions());
    let mut staged = target.as_os_str().to_owned();
    staged.push(".tmp");
    let staged = PathBuf::from(staged);
    let write = || -> std::io::Result<()> {
        let mut file = private_file_options()
            .write(true)
            .create(true)
            .truncate(true)
            .open(&staged)?;
        if let Some(permissions) = permissions {
            file.set_permissions(permissions)?;
        }
        file.write_all(text.as_bytes())?;
        file.sync_all()?;
        std::fs::rename(&staged, &target)
    };
    write().map_err(|source| {
        // The staged copy is of no use once the replace failed.
        let _ = std::fs::remove_file(&staged);
        anyhow::Error::new(source).context(format!(
            "could not write the config file {}",
            path.display()
        ))
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::Config;
    use crate::embedder_fingerprint::{fingerprint_path_for, record, EmbedderFingerprint};
    use crate::models::{LOCAL_PROVIDER, MOCK_PROVIDER, NONE_PROVIDER};
    use crate::test_events::count_events;
    use tracing::Level;

    const PIN_LINE: &str = "provider = \"local\"";
    const DATABASE_BYTES: &[u8] = b"existing rows";
    #[cfg(unix)]
    const CONFIG_MODE: u32 = 0o640;
    #[cfg(unix)]
    const PRIVATE_MODE: u32 = 0o600;
    const PIN_TARGET: &str = "liam_daemon::upgrade::config_pin";

    /// What the store beside the config looks like.
    enum Store {
        Missing,
        Recorded(&'static str),
        /// A database with data and no sidecar, as before fingerprints.
        Legacy,
        /// A sidecar that is not valid JSON.
        UnreadableRecord,
    }

    /// What the config file holds afterwards.
    enum Expect {
        Unchanged,
        Becomes(&'static str),
        /// The pinned file loads and resolves to the local provider.
        LoadsAsLocal,
        /// Unchanged, and the error names the file.
        ParseError,
        /// A new file holding exactly this text, readable by its owner only.
        Created(&'static str),
    }

    struct Case {
        name: &'static str,
        /// `None` is a config path with no file behind it.
        file: Option<&'static str>,
        store: Store,
        expect: Expect,
    }

    fn cases() -> Vec<Case> {
        vec![
            Case {
                name: "a commented section with a local record gets one added line",
                file: Some("# mine\n[embedder]\n# which model\ncache_dir = \"/m\"\n\n[other]\nx = 1\n"),
                store: Store::Recorded(LOCAL_PROVIDER),
                expect: Expect::Becomes(
                    "# mine\n[embedder]\nprovider = \"local\"\n# which model\ncache_dir = \"/m\"\n\n[other]\nx = 1\n",
                ),
            },
            Case {
                name: "a CRLF file gets a CRLF line",
                file: Some("[embedder]\r\ncache_dir = \"/m\"\r\n"),
                store: Store::Recorded(LOCAL_PROVIDER),
                expect: Expect::Becomes("[embedder]\r\nprovider = \"local\"\r\ncache_dir = \"/m\"\r\n"),
            },
            Case {
                name: "a trailing comment on the header is kept",
                file: Some("[embedder] # models\ncache_dir = \"/m\"\n"),
                store: Store::Recorded(LOCAL_PROVIDER),
                expect: Expect::Becomes("[embedder] # models\nprovider = \"local\"\ncache_dir = \"/m\"\n"),
            },
            Case {
                name: "a dotted provider key at the top level counts as a provider line",
                file: Some("embedder.provider = \"mock\"\n"),
                store: Store::Recorded(LOCAL_PROVIDER),
                expect: Expect::Unchanged,
            },
            Case {
                name: "a provider line is left alone",
                file: Some("[embedder]\nprovider = \"mock\"\n"),
                store: Store::Recorded(LOCAL_PROVIDER),
                expect: Expect::Unchanged,
            },
            Case {
                name: "a profile line is left alone",
                file: Some("[embedder]\nprofile = \"adaptive\"\n"),
                store: Store::Recorded(LOCAL_PROVIDER),
                expect: Expect::Unchanged,
            },
            Case {
                name: "a mock record leaves the file alone",
                file: Some("[embedder]\ncache_dir = \"/m\"\n"),
                store: Store::Recorded(MOCK_PROVIDER),
                expect: Expect::Unchanged,
            },
            Case {
                name: "a none record leaves the file alone",
                file: Some("[embedder]\ncache_dir = \"/m\"\n"),
                store: Store::Recorded(NONE_PROVIDER),
                expect: Expect::Unchanged,
            },
            Case {
                name: "no store leaves the file alone",
                file: Some("[embedder]\ncache_dir = \"/m\"\n"),
                store: Store::Missing,
                expect: Expect::Unchanged,
            },
            Case {
                name: "a store from before fingerprints is pinned",
                file: Some("[embedder]\n"),
                store: Store::Legacy,
                expect: Expect::Becomes("[embedder]\nprovider = \"local\"\n"),
            },
            Case {
                name: "an unreadable record leaves the file alone",
                file: Some("[embedder]\n"),
                store: Store::UnreadableRecord,
                expect: Expect::Unchanged,
            },
            Case {
                name: "no embedder section gets one appended that loads as local",
                file: Some("embedding_dims = 8\n"),
                store: Store::Recorded(LOCAL_PROVIDER),
                expect: Expect::LoadsAsLocal,
            },
            Case {
                name: "an unparseable file is not written and the error names it",
                file: Some("[embedder\n"),
                store: Store::Recorded(LOCAL_PROVIDER),
                expect: Expect::ParseError,
            },
            Case {
                name: "no file and a local record gets a new file with the pin",
                file: None,
                store: Store::Recorded(LOCAL_PROVIDER),
                expect: Expect::Created("[embedder]\nprovider = \"local\"\n"),
            },
            Case {
                name: "no file and a store from before fingerprints gets a new file with the pin",
                file: None,
                store: Store::Legacy,
                expect: Expect::Created("[embedder]\nprovider = \"local\"\n"),
            },
            Case {
                name: "no file and no store writes nothing",
                file: None,
                store: Store::Missing,
                expect: Expect::Unchanged,
            },
            Case {
                name: "no file and a none record writes nothing",
                file: None,
                store: Store::Recorded(NONE_PROVIDER),
                expect: Expect::Unchanged,
            },
            Case {
                name: "no file and a mock record writes nothing",
                file: None,
                store: Store::Recorded(MOCK_PROVIDER),
                expect: Expect::Unchanged,
            },
            Case {
                name: "a dotted embedder key at the top level is left as it is",
                file: Some("embedder.cache_dir = \"/m\"\n"),
                store: Store::Recorded(LOCAL_PROVIDER),
                expect: Expect::Unchanged,
            },
            Case {
                name: "a header with spaces inside the brackets is left as it is",
                file: Some("[ embedder ]\ncache_dir = \"/m\"\n"),
                store: Store::Recorded(LOCAL_PROVIDER),
                expect: Expect::Unchanged,
            },
        ]
    }

    fn arrange_store(database: &Path, store: &Store) {
        match store {
            Store::Missing => {}
            Store::Recorded(provider) => {
                std::fs::write(database, DATABASE_BYTES).unwrap();
                let fingerprint = EmbedderFingerprint {
                    provider: (*provider).to_string(),
                    ..EmbedderFingerprint::from_config(&Config::with_mock_embedder())
                };
                record(database, &fingerprint).unwrap();
            }
            Store::Legacy => std::fs::write(database, DATABASE_BYTES).unwrap(),
            Store::UnreadableRecord => {
                std::fs::write(database, DATABASE_BYTES).unwrap();
                std::fs::write(fingerprint_path_for(database), "{not json").unwrap();
            }
        }
    }

    #[test]
    fn the_upgrade_pins_the_local_provider_only_where_the_store_was_built_with_it() {
        for case in cases() {
            // Arrange
            let dir = tempfile::tempdir().unwrap();
            let config_path = dir.path().join("liam.toml");
            let database = dir.path().join("liam.db");
            arrange_store(&database, &case.store);
            if let Some(text) = case.file {
                std::fs::write(&config_path, text).unwrap();
                #[cfg(unix)]
                set_mode(&config_path, CONFIG_MODE);
            }

            // Act
            let result = pin_local_provider(&config_path, &database);

            // Assert
            let after = std::fs::read_to_string(&config_path).ok();
            match case.expect {
                Expect::Unchanged => {
                    result.unwrap_or_else(|error| panic!("{}: {error}", case.name));
                    assert_eq!(after.as_deref(), case.file, "{}", case.name);
                }
                Expect::Becomes(expected) => {
                    result.unwrap_or_else(|error| panic!("{}: {error}", case.name));
                    assert_eq!(after.as_deref(), Some(expected), "{}", case.name);
                    #[cfg(unix)]
                    assert_eq!(mode_of(&config_path), CONFIG_MODE, "{}", case.name);
                }
                Expect::LoadsAsLocal => {
                    result.unwrap_or_else(|error| panic!("{}: {error}", case.name));
                    let text = after.expect("the file stays");
                    assert!(text.starts_with(case.file.unwrap()), "{}", case.name);
                    assert!(text.contains(PIN_LINE), "{}", case.name);
                    let config = Config::load(&config_path).unwrap();
                    assert_eq!(config.embedder.provider, LOCAL_PROVIDER, "{}", case.name);
                }
                Expect::Created(expected) => {
                    result.unwrap_or_else(|error| panic!("{}: {error}", case.name));
                    assert_eq!(after.as_deref(), Some(expected), "{}", case.name);
                    #[cfg(unix)]
                    assert_eq!(mode_of(&config_path), PRIVATE_MODE, "{}", case.name);
                }
                Expect::ParseError => {
                    let error = result.expect_err(case.name).to_string();
                    assert!(
                        error.contains(&config_path.display().to_string()),
                        "{error}"
                    );
                    assert_eq!(after.as_deref(), case.file, "{}", case.name);
                }
            }
            assert!(
                !config_path.with_extension("toml.tmp").exists(),
                "{}: staged file left behind",
                case.name
            );
        }
    }

    #[test]
    fn an_unreadable_record_warns_once_and_leaves_the_file_alone() {
        // Arrange
        let dir = tempfile::tempdir().unwrap();
        let config_path = dir.path().join("liam.toml");
        let database = dir.path().join("liam.db");
        arrange_store(&database, &Store::UnreadableRecord);
        std::fs::write(&config_path, "[embedder]\n").unwrap();
        let (events, _guard) = count_events(PIN_TARGET);

        // Act
        pin_local_provider(&config_path, &database).unwrap();

        // Assert
        assert_eq!(events.at(Level::WARN), 1);
    }

    #[test]
    fn a_config_that_cannot_take_the_line_warns_once_and_the_upgrade_goes_on() {
        // Arrange
        let dir = tempfile::tempdir().unwrap();
        let config_path = dir.path().join("liam.toml");
        let database = dir.path().join("liam.db");
        arrange_store(&database, &Store::Recorded(LOCAL_PROVIDER));
        std::fs::write(&config_path, "embedder.cache_dir = \"/m\"\n").unwrap();
        let (events, _guard) = count_events(PIN_TARGET);

        // Act
        let result = pin_local_provider(&config_path, &database);

        // Assert
        assert!(result.is_ok());
        assert_eq!(events.at(Level::WARN), 1);
    }

    #[cfg(unix)]
    #[test]
    fn a_symlinked_config_keeps_its_link_and_the_target_takes_the_pin() {
        // Arrange
        let dir = tempfile::tempdir().unwrap();
        let target = dir.path().join("dotfiles-liam.toml");
        let link = dir.path().join("liam.toml");
        let database = dir.path().join("liam.db");
        std::fs::write(&target, "[embedder]\n").unwrap();
        std::os::unix::fs::symlink(&target, &link).unwrap();
        arrange_store(&database, &Store::Recorded(LOCAL_PROVIDER));

        // Act
        pin_local_provider(&link, &database).unwrap();

        // Assert
        assert!(std::fs::symlink_metadata(&link)
            .unwrap()
            .file_type()
            .is_symlink());
        assert_eq!(
            std::fs::read_to_string(&target).unwrap(),
            "[embedder]\nprovider = \"local\"\n"
        );
    }

    #[cfg(unix)]
    fn set_mode(path: &Path, mode: u32) {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(path, std::fs::Permissions::from_mode(mode)).unwrap();
    }

    #[cfg(unix)]
    fn mode_of(path: &Path) -> u32 {
        use std::os::unix::fs::PermissionsExt;
        std::fs::metadata(path).unwrap().permissions().mode() & 0o777
    }
}
