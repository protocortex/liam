// SPDX-License-Identifier: Apache-2.0
//! The shipped `liam.toml` and the configuration page name every key of the sections that
//! guard deletion, archive and metrics, so a key added in code
//! cannot ship undocumented.

use serde_json::Value;

use super::Config;

/// The name `sections` gives the keys that sit above every table.
const ROOT_SECTION: &str = "";

/// Keys kept only so an old `liam.toml` still loads, so no page documents them.
const REMOVED_KEYS: [&str; 7] = [
    "archive.enabled",
    "reranker",
    "llm",
    "embedder.device",
    "ask_sufficiency_check",
    "gc.full_synthesis_mention_threshold",
    "gc.full_synthesis_max_new_tokens",
];

/// Sections whose keys a concept page documents and its own test guards.
const SECTIONS_ON_OWN_PAGES: [&str; 3] = ["extraction", "summary", "tiering"];

/// Whether the configuration page owes rows for `section`.
fn on_configuration_page(section: &str) -> bool {
    let top = section.split('.').next().unwrap_or(section);
    !SECTIONS_ON_OWN_PAGES.contains(&top)
}

/// The name a page or `liam.toml` gives `key` of `section`.
fn qualified(section: &str, key: &str) -> String {
    if section == ROOT_SECTION {
        key.to_owned()
    } else {
        format!("{section}.{key}")
    }
}

/// The root keys and every table of the default `Config` as JSON, each table
/// nested in one a section of its own (`producers.clients`). A key whose default is
/// `None` stays visible as `null`.
fn sections() -> Vec<(String, Value)> {
    fn with_tables(name: &str, value: Value, found: &mut Vec<(String, Value)>) {
        let tables: Vec<(String, Value)> = value
            .as_object()
            .expect("a section serialises as a table")
            .iter()
            .filter(|(_, inner)| inner.is_object())
            .map(|(key, inner)| (format!("{name}.{key}"), inner.clone()))
            .collect();
        found.push((name.to_owned(), value));
        for (table, inner) in tables {
            with_tables(&table, inner, found);
        }
    }
    let root = serde_json::to_value(Config::default()).unwrap();
    let mut found = vec![(ROOT_SECTION.to_owned(), root.clone())];
    for (name, value) in root.as_object().unwrap() {
        if value.is_object() {
            with_tables(name, value.clone(), &mut found);
        }
    }
    found
}

/// The keys a section assigns itself. The tables nested in it are sections of
/// their own.
fn keys_of(section: &str, value: &Value) -> Vec<String> {
    value
        .as_object()
        .expect("a section serialises as a table")
        .iter()
        .filter(|(key, inner)| {
            !inner.is_object() && !REMOVED_KEYS.contains(&qualified(section, key).as_str())
        })
        .map(|(key, _)| key.clone())
        .collect()
}

/// The documentation pages the config tests read, relative to the repository root.
pub(super) const CONFIGURATION_PAGE: &str = "docs/reference/configuration.md";
pub(super) const TIERING_PAGE: &str = "docs/concepts/tiering.md";
pub(super) const SUMMARIES_PAGE: &str = "docs/concepts/summaries.md";
pub(super) const EXTRACTION_PAGE: &str = "docs/concepts/extraction.md";

/// A page's title heading. Everything after it belongs to the page.
pub(super) const PAGE_TITLE_MARK: &str = "# ";

pub(super) fn read_root(file: &str) -> String {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .join(file);
    std::fs::read_to_string(path).unwrap()
}

/// The lines of a docs page that follow its `# Title` heading, up to the next
/// heading of the same level. Empty when the page does not carry that title.
pub(super) fn page_body(text: &str, title_heading: &str) -> Vec<String> {
    text.lines()
        .skip_while(|line| *line != title_heading)
        .skip(1)
        .take_while(|line| !line.starts_with(PAGE_TITLE_MARK))
        .map(str::to_owned)
        .collect()
}

/// The lines of the `[section]` table, up to the next table. The root section
/// is the lines before the first table.
fn toml_table<'a>(text: &'a str, section: &str) -> Vec<&'a str> {
    if section == ROOT_SECTION {
        return text
            .lines()
            .take_while(|line| !line.starts_with('['))
            .collect();
    }
    let header = format!("[{section}]");
    text.lines()
        .skip_while(|line| line.trim_end() != header)
        .skip(1)
        .take_while(|line| !line.starts_with('['))
        .collect()
}

/// Whether `line` assigns `key`, commented out or not.
fn assigns(line: &str, key: &str) -> bool {
    let line = line.trim_start().trim_start_matches('#').trim_start();
    line.strip_prefix(key)
        .is_some_and(|rest| rest.trim_start().starts_with('='))
}

fn missing_from_toml(text: &str) -> Vec<String> {
    let mut missing = Vec::new();
    for (section, value) in sections() {
        if section != ROOT_SECTION
            && !text
                .lines()
                .any(|line| line.trim_end() == format!("[{section}]"))
        {
            missing.push(format!("[{section}]"));
        }
        let table = toml_table(text, &section);
        for key in keys_of(&section, &value) {
            if !table.iter().any(|line| assigns(line, &key)) {
                missing.push(qualified(&section, &key));
            }
        }
    }
    missing
}

fn missing_from_page(text: &str) -> Vec<String> {
    let mut missing = Vec::new();
    for (section, value) in sections() {
        if !on_configuration_page(&section) {
            continue;
        }
        let mut named: Vec<String> = keys_of(&section, &value)
            .into_iter()
            .map(|key| qualified(&section, &key))
            .collect();
        // A nested table has a row of its own, besides its keys.
        if section.contains('.') {
            named.push(section.clone());
        }
        for name in named {
            let row = format!("| `{name}` |");
            if !text.lines().any(|line| line.starts_with(&row)) {
                missing.push(name);
            }
        }
    }
    missing
}

#[test]
fn liam_toml_documents_every_key_of_the_new_sections() {
    // Arrange
    let text = read_root("liam.toml");

    // Act
    let missing = missing_from_toml(&text);

    // Assert
    assert!(missing.is_empty(), "liam.toml must document {missing:?}");
}

#[test]
fn the_configuration_page_documents_every_key_of_the_new_sections() {
    // Arrange
    let text = read_root(CONFIGURATION_PAGE);

    // Act
    let missing = missing_from_page(&text);

    // Assert
    assert!(
        missing.is_empty(),
        "{CONFIGURATION_PAGE} must document {missing:?}"
    );
}

#[test]
fn a_file_with_a_key_removed_fails_the_check() {
    // Arrange
    let toml: String = read_root("liam.toml")
        .lines()
        .filter(|line| !assigns(line, "deadline_days"))
        .map(|line| format!("{line}\n"))
        .collect();
    let page: String = read_root(CONFIGURATION_PAGE)
        .lines()
        .filter(|line| !line.starts_with("| `archive.after_days` |"))
        .map(|line| format!("{line}\n"))
        .collect();

    // Act
    let (from_toml, from_page) = (missing_from_toml(&toml), missing_from_page(&page));

    // Assert
    assert_eq!(from_toml, vec!["deletion.deadline_days".to_string()]);
    assert_eq!(from_page, vec!["archive.after_days".to_string()]);
}

#[test]
fn the_getting_started_pages_name_the_default_embedder() {
    for page in [
        "docs/getting-started/running.md",
        "docs/getting-started/install.md",
    ] {
        // Arrange
        let text = read_root(page);

        // Act
        let names_default = text.contains(liam_model::EMBEDDER_MODEL_ID);

        // Assert
        assert!(names_default, "{page} must name the default embedder");
    }
}

#[test]
fn the_getting_started_pages_name_the_model_free_default_and_the_opt_in() {
    for page in [
        "docs/getting-started/running.md",
        "docs/getting-started/install.md",
    ] {
        // Arrange
        let text = read_root(page);

        // Act
        let missing: Vec<&str> = ["model-free", "provider = \"local\"", "--with-model"]
            .into_iter()
            .filter(|phrase| !text.contains(phrase))
            .collect();

        // Assert
        assert!(missing.is_empty(), "{page} must name {missing:?}");
    }
}

#[test]
fn the_notices_name_each_dependency_the_core_changes_added() {
    // Arrange
    let text = read_root("THIRD-PARTY-NOTICES.md");
    let added = [
        "aes-gcm",
        "hmac",
        "sha2",
        "postcard",
        "parquet",
        "zstd",
        "zstd-sys",
        "fastbloom",
        "sysinfo",
        "object_store",
    ];

    // Act
    let missing: Vec<&str> = added
        .into_iter()
        .filter(|name| !text.contains(name))
        .collect();

    // Assert
    assert!(missing.is_empty(), "the notices must name {missing:?}");
}

#[test]
fn the_notices_name_each_crate_the_download_client_links() {
    // Arrange
    let text = read_root("THIRD-PARTY-NOTICES.md");
    let added = [
        "ureq",
        "ureq-proto",
        "rustls",
        "rustls-webpki",
        "rustls-pki-types",
        "webpki-roots",
        "ring",
        "untrusted",
        "subtle",
    ];

    // Act
    let missing: Vec<&str> = added
        .into_iter()
        .filter(|name| !text.contains(name))
        .collect();

    // Assert
    assert!(missing.is_empty(), "the notices must name {missing:?}");
}

/// Directories of history that keep the words of their day.
const HISTORICAL_DIRS: [&str; 2] = ["docs/adr", "docs/specs"];

/// The one page that names the removed `[hosted]` section, so an old `liam.toml`
/// that fails to load can be looked up.
const REMOVED_KEYS_PAGE: &str = "docs/reference/configuration.md";

/// The markdown files at `dir` and below, as paths relative to the repository root.
fn markdown_files(dir: &std::path::Path, root: &std::path::Path, found: &mut Vec<String>) {
    for entry in std::fs::read_dir(dir).unwrap() {
        let path = entry.unwrap().path();
        let relative = path
            .strip_prefix(root)
            .unwrap()
            .to_string_lossy()
            .into_owned();
        if path.is_dir() {
            if !HISTORICAL_DIRS.contains(&relative.as_str()) {
                markdown_files(&path, root, found);
            }
        } else if relative.ends_with(".md") {
            found.push(relative);
        }
    }
}

#[test]
fn no_current_doc_mentions_hosted_providers() {
    // Arrange
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let root = root.canonicalize().unwrap();
    let mut files = vec!["README.md".to_owned(), "THIRD-PARTY-NOTICES.md".to_owned()];
    markdown_files(&root.join("docs"), &root, &mut files);

    // Act
    let offenders: Vec<&String> = files
        .iter()
        .filter(|file| file.as_str() != REMOVED_KEYS_PAGE)
        .filter(|file| read_root(file).to_lowercase().contains("hosted"))
        .collect();

    // Assert
    assert!(
        offenders.is_empty(),
        "these files still mention hosted providers: {offenders:?}"
    );
}

#[test]
fn the_hosted_providers_page_is_gone() {
    // Arrange
    let page = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../docs/concepts/hosted-providers.md");

    // Act
    let exists = page.exists();

    // Assert
    assert!(
        !exists,
        "docs/concepts/hosted-providers.md must stay deleted"
    );
}
