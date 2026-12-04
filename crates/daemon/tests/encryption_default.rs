// SPDX-License-Identifier: Apache-2.0
//! Encryption is the default and has no switch. These checks read the source
//! and the shipped docs, so a flag that turns it off cannot come back unseen.

use std::path::{Path, PathBuf};

fn workspace_file(relative: &str) -> String {
    let path: PathBuf = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
        .join(relative);
    std::fs::read_to_string(&path).unwrap_or_else(|error| panic!("{}: {error}", path.display()))
}

/// Phrases that said an unset section keeps a plaintext log, or that a setting
/// turns sealing on.
const SWITCH_PHRASES: [&str; 5] = [
    "unset keeps a plaintext log",
    "keeps a plaintext log",
    "seals new log events when set",
    "turns on sealing",
    "fn enabled",
];

#[test]
fn no_source_or_doc_describes_an_encryption_switch() {
    // Arrange
    let files = [
        "crates/daemon/src/config/encryption.rs",
        "crates/daemon/src/event_log.rs",
        "liam.toml",
        "docs/reference/configuration.md",
        "docs/operations/deleting-a-subject.md",
        "docs/getting-started/running.md",
    ];

    // Act
    let hits: Vec<String> = files
        .iter()
        .flat_map(|file| {
            let text = workspace_file(file).to_lowercase();
            SWITCH_PHRASES
                .iter()
                .filter(move |phrase| text.contains(*phrase))
                .map(move |phrase| format!("{file}: {phrase}"))
        })
        .collect();

    // Assert
    assert!(hits.is_empty(), "an encryption switch came back: {hits:?}");
}

#[test]
fn the_backup_guide_says_how_to_export_and_why_losing_the_key_loses_the_data() {
    // Act
    let guide = workspace_file("docs/operations/backup.md");

    // Assert
    assert!(guide.contains("liam key export"));
    assert!(guide.contains("lose the data"));
}
