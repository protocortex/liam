// SPDX-License-Identifier: Apache-2.0
//! In a build without the `onnx` feature, a `local` provider config makes the
//! store commands fail on the feature before they touch the store.
#![cfg(not(feature = "onnx"))]

mod support;

use std::collections::BTreeMap;
use std::path::Path;
use std::process::{Command, Output};

/// Every path under `dir` with its bytes (`None` for a directory).
fn snapshot(dir: &Path) -> BTreeMap<String, Option<Vec<u8>>> {
    fn walk(root: &Path, dir: &Path, into: &mut BTreeMap<String, Option<Vec<u8>>>) {
        for entry in std::fs::read_dir(dir).unwrap() {
            let path = entry.unwrap().path();
            let name = path.strip_prefix(root).unwrap().display().to_string();
            if path.is_dir() {
                into.insert(name, None);
                walk(root, &path, into);
            } else {
                into.insert(name, Some(std::fs::read(&path).unwrap()));
            }
        }
    }
    let mut found = BTreeMap::new();
    walk(dir, dir, &mut found);
    found
}

/// A home with a `local` config, a key file and a store directory holding one
/// stray file. Returns the home and the config path.
fn local_home() -> (tempfile::TempDir, std::path::PathBuf) {
    let home = tempfile::tempdir().unwrap();
    let store = home.path().join("store");
    std::fs::create_dir(&store).unwrap();
    std::fs::write(store.join("keep.txt"), "untouched").unwrap();
    let config = home.path().join("liam.toml");
    std::fs::write(
        &config,
        format!(
            "database_path = \"{store}/liam.db\"\n[embedder]\nprovider = \"local\"\n\
             [encryption]\nmaster_key = \"file\"\nkey_file = \"{home}/master.key\"\n",
            store = store.display(),
            home = home.path().display()
        ),
    )
    .unwrap();
    (home, config)
}

fn liam(home: &Path, config: &Path, args: &[&str]) -> Output {
    support::output(
        Command::new(env!("CARGO_BIN_EXE_liam"))
            .arg("--config")
            .arg(config)
            .args(args)
            .current_dir(home)
            .env("HOME", home)
            .env_remove("LIAM_CONFIG"),
    )
}

#[test]
fn rebuild_and_consolidate_name_the_feature_and_leave_the_store_alone() {
    for command in [&["rebuild"][..], &["consolidate"][..]] {
        // Arrange
        let (home, config) = local_home();
        let store = home.path().join("store");
        let before = snapshot(&store);

        // Act
        let output = liam(home.path(), &config, command);

        // Assert
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert_eq!(output.status.code(), Some(1), "{command:?}: {stderr}");
        assert!(stderr.contains("\"onnx\""), "{command:?}: {stderr}");
        assert!(!stderr.contains("liam setup"), "{command:?}: {stderr}");
        assert_eq!(snapshot(&store), before, "{command:?}");
        assert!(!store.join("liam.db.lock").exists(), "{command:?}");
    }
}
