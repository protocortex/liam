// SPDX-License-Identifier: Apache-2.0
//! The upgrade guide says what the command promises about the plaintext backup.

use std::path::Path;

fn workspace_file(relative: &str) -> String {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .join(relative);
    std::fs::read_to_string(&path).unwrap_or_else(|error| panic!("{}: {error}", path.display()))
}

#[test]
fn the_guide_names_the_backup_and_says_deleting_it_is_a_separate_confirmation() {
    // Act
    let guide = workspace_file("docs/operations/upgrading.md");

    // Assert
    assert!(guide.contains("~/.liam/backup-v0.1/"));
    assert!(guide.contains("keeps it by default"));
    assert!(guide.contains("a separate question"));
    assert!(guide.contains("## Recovering"));
}

#[test]
fn the_docs_index_links_the_guide() {
    // Act
    let index = workspace_file("docs/README.md");

    // Assert
    assert!(index.contains("operations/upgrading.md"));
}
