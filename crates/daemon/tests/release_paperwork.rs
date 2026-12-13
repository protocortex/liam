// SPDX-License-Identifier: Apache-2.0
//! The changelog and the upgrade guide are ready for the v0.2.0 release, and
//! the docs name the newest released version.

use std::path::Path;

const RELEASE_HEADING: &str = "## [0.2.0]";
const REMOVED_HEADING: &str = "### Removed";
const ENTRY_MARKER: &str = "- ";
const REMOVAL_WORDS: [&str; 2] = ["removed", "gone"];
const VERSION_HEADING_PREFIX: &str = "## [";
const UNRELEASED: &str = "Unreleased";
const DOCS_NAMING_THE_RELEASE: [&str; 2] = ["README.md", "docs/development/status-and-roadmap.md"];

fn workspace_path(relative: &str) -> std::path::PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .join(relative)
}

fn changelog() -> String {
    read("CHANGELOG.md")
}

fn read(relative: &str) -> String {
    let path = workspace_path(relative);
    std::fs::read_to_string(&path).unwrap_or_else(|error| panic!("{}: {error}", path.display()))
}

/// The version of the first changelog heading that is not the unreleased one.
fn newest_release(changelog: &str) -> &str {
    changelog
        .lines()
        .filter_map(|line| line.strip_prefix(VERSION_HEADING_PREFIX))
        .filter_map(|rest| rest.split_once(']').map(|(version, _)| version))
        .find(|version| *version != UNRELEASED)
        .expect("CHANGELOG.md has a released version")
}

fn release_section(changelog: &str) -> &str {
    let start = changelog
        .find(RELEASE_HEADING)
        .expect("CHANGELOG.md has a [0.2.0] section");
    let rest = &changelog[start + RELEASE_HEADING.len()..];
    let end = rest.find("\n## [").unwrap_or(rest.len());
    &rest[..end]
}

/// Splits a section into list entries: a top level `- ` line and its indented lines.
fn entries(section: &str) -> Vec<String> {
    let mut entries: Vec<String> = Vec::new();
    for line in section.lines() {
        if line.starts_with(ENTRY_MARKER) {
            entries.push(line.to_owned());
        } else if let Some(last) = entries.last_mut() {
            if line.starts_with(' ') {
                last.push('\n');
                last.push_str(line);
            }
        }
    }
    entries
}

fn names_ask(entry: &str) -> bool {
    entry.contains("synthesis_unavailable")
        || entry
            .split(|c: char| !(c.is_alphanumeric() || c == '_'))
            .any(|word| word == "ask")
}

#[test]
fn the_release_section_has_a_removed_heading() {
    // Arrange
    let changelog = changelog();

    // Act
    let section = release_section(&changelog);

    // Assert
    assert!(section.contains(REMOVED_HEADING));
}

#[test]
fn the_upgrade_guide_exists() {
    // Act
    let path = workspace_path("docs/operations/upgrading.md");

    // Assert
    assert!(path.is_file(), "{} is missing", path.display());
}

#[test]
fn v0_1_0_and_v0_1_1_are_marked_pre_release() {
    // Arrange
    let changelog = changelog();

    // Act
    let marked: Vec<&str> = changelog
        .lines()
        .filter(|line| line.starts_with("## [0.1.0]") || line.starts_with("## [0.1.1]"))
        .filter(|line| line.ends_with("[pre-release]"))
        .collect();

    // Assert
    assert_eq!(marked.len(), 2, "pre-release headings: {marked:?}");
}

#[test]
fn every_release_entry_that_names_ask_describes_its_removal() {
    // Arrange
    let changelog = changelog();

    // Act
    let live: Vec<String> = entries(release_section(&changelog))
        .into_iter()
        .filter(|entry| names_ask(entry))
        .filter(|entry| {
            let lower = entry.to_lowercase();
            !REMOVAL_WORDS.iter().any(|word| lower.contains(word))
        })
        .collect();

    // Assert
    assert!(
        live.is_empty(),
        "entries that present ask as live: {live:#?}"
    );
}

#[test]
fn the_docs_name_the_newest_released_version_as_the_latest_release() {
    // Arrange
    let changelog = changelog();
    let newest = newest_release(&changelog);
    let claim = format!("The latest release is v{newest} ");
    let denial = format!("v{newest} is not released yet");

    for doc in DOCS_NAMING_THE_RELEASE {
        // Act
        let text = read(doc);

        // Assert
        assert!(text.contains(&claim), "{doc} must say: {claim}");
        assert!(!text.contains(&denial), "{doc} still says: {denial}");
    }
}
