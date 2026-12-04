// SPDX-License-Identifier: Apache-2.0
//! Source hygiene checks over the whole `crates/` tree: no comment cites a
//! plan work unit, none describes the removed generation model, and every
//! workspace dependency is inherited by at least one crate.

use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::LazyLock;

use regex::Regex;

const CONFIG_PATH: &str = "crates/daemon/src/config.rs";

/// A line the removed-model matcher accepts, keyed by path and text so it
/// survives line moves. Fix a new false positive by rewording the line, or
/// add an entry here with a comment giving the reason.
struct Allowed {
    path: &'static str,
    contains: &'static str,
}

// The fixture for the removed-key warning test: an old config that still sets the key.
const ALLOWED: &[Allowed] = &[Allowed {
    path: CONFIG_PATH,
    contains: "max_concurrent_generations = 0",
}];

static WORK_UNIT_ID: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(^|[^A-Za-z0-9_])[Ww][Uu]-[0-9]+[a-z]?").expect("valid pattern"));

static REMOVED_MODEL: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)kv.cache|max_concurrent_generations").expect("valid pattern")
});

/// One-based numbers of the lines of `text` that `pattern` matches and `skip` does not.
fn matching_lines(text: &str, pattern: &Regex, skip: impl Fn(&str) -> bool) -> Vec<usize> {
    text.lines()
        .enumerate()
        .filter(|(_, line)| pattern.is_match(line) && !skip(line))
        .map(|(index, _)| index + 1)
        .collect()
}

/// Lines that cite a plan work unit id such as `WU-12`.
fn work_unit_citations(_path: &str, text: &str) -> Vec<usize> {
    matching_lines(text, &WORK_UNIT_ID, |_| false)
}

/// Lines that describe the removed generation model, minus the `ALLOWED` ones.
fn removed_model_mentions(path: &str, text: &str) -> Vec<usize> {
    let allowed = |line: &str| {
        ALLOWED
            .iter()
            .any(|entry| entry.path == path && line.contains(entry.contains))
    };
    matching_lines(text, &REMOVED_MODEL, allowed)
}

const FIXTURE_LINE: &str = concat!(
    "        context_tokens = 8192\\nmax_concurrent_generations = 0",
    "\\ntokenizer_model = \\\"Qwen/Qwen2.5\\\"\\n\";",
);

#[test]
fn work_unit_citations_flags_plan_ids_and_only_those() {
    let cases: &[(&str, &str, Vec<usize>)] = &[
        ("a trailing comment", "// see WU-30", vec![1]),
        ("a parenthesised id", "(WU-6)", vec![1]),
        ("a possessive id", "WU-8's wiring", vec![1]),
        ("a divider", "// ---- WU-2: x ----", vec![1]),
        ("an underscore id", "WU_30", vec![]),
        ("an id glued to a word", "deadbeefwu-1", vec![]),
        ("the bare letters", "Wu", vec![]),
        (
            "a match on line two only",
            "let a = 1;\n// WU-3\nlet b = 2;",
            vec![2],
        ),
    ];
    for (name, text, expected) in cases {
        // Arrange
        let path = "crates/daemon/src/x.rs";

        // Act
        let found = work_unit_citations(path, text);

        // Assert
        assert_eq!(&found, expected, "case: {name}");
    }
}

#[test]
fn removed_model_mentions_flags_the_old_model_unless_allowed() {
    let cases: &[(&str, &str, &str, Vec<usize>)] = &[
        (
            "a cache sentence",
            "crates/daemon/src/x.rs",
            "holds its own KV cache",
            vec![1],
        ),
        (
            "the removed key",
            "crates/daemon/src/x.rs",
            "max_concurrent_generations",
            vec![1],
        ),
        (
            "the allowed fixture at its path",
            CONFIG_PATH,
            FIXTURE_LINE,
            vec![],
        ),
        (
            "the same fixture at another path",
            "crates/daemon/src/transport/socket.rs",
            FIXTURE_LINE,
            vec![1],
        ),
        (
            "unrelated text",
            "crates/daemon/src/x.rs",
            "a cache of rows",
            vec![],
        ),
    ];
    for (name, path, text, expected) in cases {
        // Act
        let found = removed_model_mentions(path, text);

        // Assert
        assert_eq!(&found, expected, "case: {name}");
    }
}

/// The tree holds well over this many `.rs` files; fewer means the walk missed it.
const MIN_RS_FILES: usize = 300;

const SELF_FILE: &str = "crates/daemon/tests/code_hygiene.rs";

struct SourceFile {
    /// Path from the workspace root, with `/` separators.
    path: String,
    text: String,
}

fn workspace_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("..").join("..")
}

/// Every `.rs` file and `Cargo.toml` under `<root>/crates`, in sorted path order.
fn read_crates_tree(root: &Path) -> Vec<SourceFile> {
    let mut files = Vec::new();
    walk(&root.join("crates"), root, &mut files);
    files
}

fn walk(dir: &Path, root: &Path, files: &mut Vec<SourceFile>) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    let mut children: Vec<(PathBuf, fs::FileType)> = entries
        .map(|entry| {
            let entry = entry.expect("readable entry");
            let file_type = entry.file_type().expect("readable file type");
            (entry.path(), file_type)
        })
        .collect();
    children.sort_by(|a, b| a.0.cmp(&b.0));
    for (path, file_type) in children {
        if file_type.is_symlink() {
            continue;
        }
        let name = path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or_default();
        if file_type.is_dir() {
            if name != "target" {
                walk(&path, root, files);
            }
        } else if name.ends_with(".rs") || name == "Cargo.toml" {
            let relative = path.strip_prefix(root).expect("under the root");
            let relative_path = relative.to_string_lossy().replace('\\', "/");
            if relative_path == SELF_FILE {
                continue;
            }
            let text = fs::read_to_string(&path)
                .unwrap_or_else(|error| panic!("cannot read {relative_path}: {error}"));
            files.push(SourceFile {
                path: relative_path,
                text,
            });
        }
    }
}

fn assert_walk_is_populated(files: &[SourceFile]) {
    let rs_files = files.iter().filter(|f| f.path.ends_with(".rs")).count();
    assert!(
        rs_files >= MIN_RS_FILES,
        "walked only {rs_files} .rs files, expected at least {MIN_RS_FILES}"
    );
    assert!(
        files.iter().any(|f| f.path == CONFIG_PATH),
        "{CONFIG_PATH} was not read"
    );
}

fn assert_no_matches(files: &[SourceFile], matcher: fn(&str, &str) -> Vec<usize>, what: &str) {
    let offenders: Vec<String> = files
        .iter()
        .flat_map(|file| {
            matcher(&file.path, &file.text)
                .into_iter()
                .map(move |line| format!("{}:{line}", file.path))
        })
        .collect();
    assert!(
        offenders.is_empty(),
        "{} lines {what}:\n{}",
        offenders.len(),
        offenders.join("\n")
    );
}

fn read_populated_tree(root: &Path) -> Vec<SourceFile> {
    let files = read_crates_tree(root);
    assert_walk_is_populated(&files);
    files
}

fn check_no_citations(root: &Path) {
    let files = read_populated_tree(root);
    assert_no_matches(&files, work_unit_citations, "cite a plan work unit");
}

fn check_no_removed_model_mentions(root: &Path) {
    let files = read_populated_tree(root);
    assert_no_matches(
        &files,
        removed_model_mentions,
        "describe the removed generation model",
    );
}

const DEPENDENCY_TABLES: [&str; 3] = ["dependencies", "dev-dependencies", "build-dependencies"];

/// Every dependency table of a manifest, including each `[target.<cfg>.*]` one.
fn dependency_tables(manifest: &toml::Table) -> Vec<&toml::Table> {
    let mut tables: Vec<&toml::Table> = DEPENDENCY_TABLES
        .iter()
        .filter_map(|name| manifest.get(*name).and_then(toml::Value::as_table))
        .collect();
    let targets = manifest.get("target").and_then(toml::Value::as_table);
    for target in targets
        .into_iter()
        .flat_map(|t| t.values())
        .filter_map(toml::Value::as_table)
    {
        tables.extend(
            DEPENDENCY_TABLES
                .iter()
                .filter_map(|name| target.get(*name).and_then(toml::Value::as_table)),
        );
    }
    tables
}

/// Both `key.workspace = true` and `key = { workspace = true }` parse to this shape.
fn inherits_from_workspace(spec: &toml::Value) -> bool {
    spec.get("workspace").and_then(toml::Value::as_bool) == Some(true)
}

/// Keys a manifest inherits from `[workspace.dependencies]`, in any dependency table.
fn inherited_keys(manifest: &toml::Table) -> BTreeSet<String> {
    dependency_tables(manifest)
        .into_iter()
        .flat_map(|table| table.iter())
        .filter(|(_, spec)| inherits_from_workspace(spec))
        .map(|(key, _)| key.clone())
        .collect()
}

fn check_every_workspace_dependency_is_inherited(root: &Path) {
    let files = read_populated_tree(root);
    let root_manifest: toml::Table = fs::read_to_string(root.join("Cargo.toml"))
        .expect("root manifest is readable")
        .parse()
        .expect("root manifest parses");
    let declared: Vec<&String> = root_manifest
        .get("workspace")
        .and_then(|w| w.get("dependencies"))
        .and_then(toml::Value::as_table)
        .expect("root manifest declares [workspace.dependencies]")
        .keys()
        .collect();
    let mut inherited: BTreeSet<String> = BTreeSet::new();
    for file in files.iter().filter(|f| f.path.ends_with("Cargo.toml")) {
        let manifest: toml::Table = file
            .text
            .parse()
            .unwrap_or_else(|error| panic!("{} does not parse: {error}", file.path));
        inherited.extend(inherited_keys(&manifest));
    }
    let unused: Vec<&&String> = declared
        .iter()
        .filter(|key| !inherited.contains(key.as_str()))
        .collect();
    assert!(
        unused.is_empty(),
        "{} [workspace.dependencies] keys no crate inherits:\n{}",
        unused.len(),
        unused
            .iter()
            .map(|k| k.as_str())
            .collect::<Vec<_>>()
            .join("\n")
    );
}

#[test]
fn no_source_under_crates_cites_a_plan_work_unit() {
    check_no_citations(&workspace_root());
}

#[test]
fn no_comment_describes_the_removed_generation_model() {
    check_no_removed_model_mentions(&workspace_root());
}

#[test]
fn every_workspace_dependency_is_inherited() {
    check_every_workspace_dependency_is_inherited(&workspace_root());
}

#[test]
fn inherited_keys_reads_every_dependency_table_and_form() {
    let cases: &[(&str, &str, &[&str])] = &[
        (
            "dotted form",
            "[dependencies]\nserde.workspace = true",
            &["serde"],
        ),
        (
            "inline table form",
            "[dependencies]\nserde = { workspace = true }",
            &["serde"],
        ),
        (
            "a target dev table",
            "[target.'cfg(unix)'.dev-dependencies]\nlibc = { workspace = true }",
            &["libc"],
        ),
        (
            "a build table",
            "[build-dependencies]\ncc.workspace = true",
            &["cc"],
        ),
        (
            "workspace false",
            "[dependencies]\nserde = { workspace = false }",
            &[],
        ),
        ("a plain version", "[dependencies]\nserde = \"1\"", &[]),
    ];
    for (name, text, expected) in cases {
        // Arrange
        let manifest: toml::Table = text.parse().expect("case manifest parses");

        // Act
        let found = inherited_keys(&manifest);

        // Assert
        let expected: BTreeSet<String> = expected.iter().map(|k| (*k).to_owned()).collect();
        assert_eq!(found, expected, "case: {name}");
    }
}

#[test]
fn every_tree_check_fails_its_precondition_on_an_empty_walk() {
    type Check = (&'static str, fn(&Path));
    let checks: &[Check] = &[
        ("citations", check_no_citations),
        ("removed model", check_no_removed_model_mentions),
        (
            "dependencies",
            check_every_workspace_dependency_is_inherited,
        ),
    ];
    for (name, check) in checks {
        // Arrange
        let empty_root =
            std::env::temp_dir().join(format!("code_hygiene_no_such_root_{}", std::process::id()));

        // Act
        let outcome = std::panic::catch_unwind(|| check(&empty_root));

        // Assert
        let payload = outcome.expect_err(name);
        let message = payload
            .downcast_ref::<String>()
            .map(String::as_str)
            .or_else(|| payload.downcast_ref::<&str>().copied())
            .unwrap_or_default();
        assert!(
            message.contains("walked only"),
            "case {name}: unexpected panic: {message}"
        );
    }
}
