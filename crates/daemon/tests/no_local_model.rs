// SPDX-License-Identifier: Apache-2.0
//! No code or config names the local model server or its model file format.
//! Arctic is the only model, so a `llama-server` or GGUF reference is a
//! leftover of the removed sidecar.

use std::fs;
use std::path::{Path, PathBuf};

/// Lowercase spellings that mark the removed sidecar and its model file.
const NEEDLES: [&str; 3] = ["llama-server", "llama_server", "gguf"];

/// Directories, relative to the workspace root, whose files are scanned.
const SCANNED_DIRS: [&str; 4] = ["crates", "packaging", ".github", "scripts"];

/// Files, relative to the workspace root, that are scanned on their own.
const SCANNED_FILES: [&str; 2] = ["liam.toml", "THIRD-PARTY-NOTICES.md"];

const SELF_FILE: &str = "crates/daemon/tests/no_local_model.rs";

/// Exact lines that may keep a needle, as (file, trimmed line, reason). A new
/// line in the same file does not pass.
const ALLOWED: [(&str, &str, &str); 13] = [
    (
        r#"crates/daemon/src/config.rs"#,
        r#"&["extraction", "llama_server_path"],"#,
        "a removed key that still stops the load",
    ),
    (
        r#"crates/daemon/src/config.rs"#,
        r#"&["extraction", "model_gguf"],"#,
        "a removed key that still stops the load",
    ),
    (
        r#"crates/daemon/src/config.rs"#,
        r#"model = \"Qwen/Qwen2.5-1.5B-Instruct-GGUF\"\ngguf_file = \"qwen2.5-1.5b-instruct-q4_k_m.gguf\"\n\"#,
        "a real old [llm] section, as users still have it",
    ),
    (
        r#"crates/daemon/src/config.rs"#,
        r#"model_gguf = \"m.gguf\"\nllm_enabled = false\n\"#,
        "tests that the removed keys stop the load",
    ),
    (
        r#"crates/daemon/src/config.rs"#,
        r#"llama_server_path = \"/bin/llama-server\"\n[summary]\nprovider = \"local\"\n";"#,
        "tests that the removed keys stop the load",
    ),
    (
        r#"crates/daemon/src/config.rs"#,
        r#""[extraction]\nllama_server_path = \"/bin/llama-server\"\n","#,
        "tests that the removed keys stop the load",
    ),
    (
        r#"crates/daemon/src/config.rs"#,
        r#""extraction.llama_server_path","#,
        "tests that the removed keys stop the load",
    ),
    (
        r#"crates/daemon/src/config.rs"#,
        r#""[extraction]\nmodel_gguf = \"m.gguf\"\n","#,
        "tests that the removed keys stop the load",
    ),
    (
        r#"crates/daemon/src/config.rs"#,
        r#""extraction.model_gguf","#,
        "tests that the removed keys stop the load",
    ),
    (
        r#"crates/daemon/src/embedder_fingerprint.rs"#,
        r#"const QWEN3_GGUF_MODEL_ID: &str = "Qwen/Qwen3-Embedding-0.6B-GGUF:Q8_0";"#,
        "the id an old store recorded for the embedder that was replaced",
    ),
    (
        r#"crates/daemon/src/embedder_fingerprint.rs"#,
        r#"start(&database, &local(QWEN3_GGUF_MODEL_ID)).unwrap();"#,
        "the id an old store recorded for the embedder that was replaced",
    ),
    (
        r#"crates/daemon/src/embedder_fingerprint.rs"#,
        r#"assert!(error.contains(QWEN3_GGUF_MODEL_ID), "{error}");"#,
        "the id an old store recorded for the embedder that was replaced",
    ),
    (
        r#"crates/daemon/src/extraction/setup.rs"#,
        r#"Stop any leftover `llama-server` process by hand, then delete the pidfile","#,
        "warns about a server left running by an older version",
    ),
];

/// A walk that finds fewer files than this missed part of the tree.
const MIN_FILES: usize = 300;

/// One-based numbers and text of the lines of `text` that hold a needle.
fn needle_lines(text: &str) -> Vec<(usize, &str)> {
    text.lines()
        .enumerate()
        .filter(|(_, line)| {
            let lower = line.to_lowercase();
            NEEDLES.iter().any(|needle| lower.contains(needle))
        })
        .map(|(index, line)| (index + 1, line))
        .collect()
}

fn is_allowed(path: &str, line: &str, allowed: &[(&str, &str, &str)]) -> bool {
    allowed
        .iter()
        .any(|(file, text, _)| *file == path && *text == line.trim())
}

/// One-based numbers of the needle lines of `text` that `allowed` does not cover.
fn offending_lines(path: &str, text: &str, allowed: &[(&str, &str, &str)]) -> Vec<usize> {
    needle_lines(text)
        .into_iter()
        .filter(|(_, line)| !is_allowed(path, line, allowed))
        .map(|(number, _)| number)
        .collect()
}

fn workspace_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("..").join("..")
}

/// Every text file under `dir`, as a path from `root` and its content. A file
/// that is not UTF-8 is skipped.
fn collect(dir: &Path, root: &Path, files: &mut Vec<(String, String)>) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    for entry in entries {
        let entry = entry.expect("readable entry");
        let file_type = entry.file_type().expect("readable file type");
        let path = entry.path();
        if file_type.is_symlink() || path.file_name().is_some_and(|name| name == "target") {
            continue;
        }
        if file_type.is_dir() {
            collect(&path, root, files);
        } else if let Ok(text) = fs::read_to_string(&path) {
            let relative = path.strip_prefix(root).expect("under the root");
            files.push((relative.to_string_lossy().replace('\\', "/"), text));
        }
    }
}

fn scanned_files(root: &Path) -> Vec<(String, String)> {
    let mut files = Vec::new();
    for dir in SCANNED_DIRS {
        collect(&root.join(dir), root, &mut files);
    }
    for file in SCANNED_FILES {
        let text = fs::read_to_string(root.join(file))
            .unwrap_or_else(|error| panic!("cannot read {file}: {error}"));
        files.push((file.to_owned(), text));
    }
    files
}

#[test]
fn the_matcher_flags_each_spelling_in_any_case_and_nothing_else() {
    let cases: [(&str, &str, Vec<usize>); 6] = [
        ("the server name", "run llama-server now", vec![1]),
        ("the config key", "llama_server_path = \"x\"", vec![1]),
        ("the file format", "a Model.GGUF file", vec![1]),
        ("a second line", "fine\nGGUF", vec![2]),
        ("the embedder", "snowflake-arctic-embed-m-v2.0", vec![]),
        ("the library name alone", "llama.cpp", vec![]),
    ];
    for (name, text, expected) in cases {
        // Act
        let found: Vec<usize> = needle_lines(text)
            .into_iter()
            .map(|(number, _)| number)
            .collect();

        // Assert
        assert_eq!(found, expected, "case: {name}");
    }
}

#[test]
fn an_allowed_file_still_fails_on_a_new_offending_line() {
    // Arrange
    let allowed = [("a.rs", "let old = \"gguf\";", "kept for a test")];
    let text = "let old = \"gguf\";\n    let old = \"gguf\";  \nlet new = \"llama-server\";";

    // Act
    let offenders = offending_lines("a.rs", text, &allowed);
    let elsewhere = offending_lines("b.rs", "let old = \"gguf\";", &allowed);

    // Assert
    assert_eq!(offenders, vec![3]);
    assert_eq!(elsewhere, vec![1]);
}

#[test]
fn no_code_or_config_names_the_local_model_server_or_gguf() {
    // Arrange
    let files = scanned_files(&workspace_root());
    assert!(
        files.len() >= MIN_FILES,
        "walked only {} files, expected at least {MIN_FILES}",
        files.len()
    );

    // Act
    let offenders: Vec<String> = files
        .iter()
        .filter(|(path, _)| path != SELF_FILE)
        .flat_map(|(path, text)| {
            offending_lines(path, text, &ALLOWED)
                .into_iter()
                .map(move |line| format!("{path}:{line}"))
        })
        .collect();

    // Assert
    assert!(
        offenders.is_empty(),
        "{} lines name the removed local model server:\n{}",
        offenders.len(),
        offenders.join("\n")
    );
}

#[test]
fn every_allowed_line_still_needs_its_allowance() {
    for (path, line, reason) in ALLOWED {
        // Arrange
        let text = fs::read_to_string(workspace_root().join(path))
            .unwrap_or_else(|error| panic!("cannot read {path}: {error}"));

        // Act
        let present = needle_lines(&text)
            .iter()
            .any(|(_, found)| found.trim() == line);

        // Assert
        assert!(present, "{path} no longer has `{line}`, kept for: {reason}");
    }
}
