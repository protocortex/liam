// SPDX-License-Identifier: Apache-2.0
//! The time `liam upgrade` takes over a v0.1.1 store on the real arctic
//! embedder, against the ceiling for the platform in `ci/eval-ceilings.toml`.
//! The embedder is the slow part: the rebuild embeds every node again.

mod support;

use std::path::Path;
use std::process::Command;
use std::time::{Duration, Instant};

use support::v011::{V011Store, REMOVED_KEYS};

/// Facts in the store. Enough that the re-embed dominates the run.
const NODES: usize = 200;

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
const PLATFORM: &str = "macos_arm64";
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
const PLATFORM: &str = "linux_x86_64";
#[cfg(all(target_os = "linux", target_arch = "aarch64"))]
const PLATFORM: &str = "linux_arm64";
#[cfg(not(any(
    all(target_os = "macos", target_arch = "aarch64"),
    all(target_os = "linux", target_arch = "x86_64"),
    all(target_os = "linux", target_arch = "aarch64")
)))]
const PLATFORM: &str = "unsupported";

const CEILING_KEY: &str = "upgrade_rebuild_secs";

/// The ceiling, in seconds, for `platform` in the shared ceilings file.
fn ceiling(platform: &str) -> u64 {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../ci/eval-ceilings.toml");
    let ceilings: toml::Value = toml::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    ceilings["ceilings"][platform][CEILING_KEY]
        .as_integer()
        .unwrap_or_else(|| panic!("no {CEILING_KEY} for {platform} in ci/eval-ceilings.toml"))
        .try_into()
        .unwrap()
}

/// Fails when a run took longer than its ceiling.
fn check_ceiling(measured: Duration, ceiling_secs: u64) -> Result<(), String> {
    if measured > Duration::from_secs(ceiling_secs) {
        return Err(format!(
            "the upgrade took {:.1}s, above the {ceiling_secs}s ceiling",
            measured.as_secs_f64()
        ));
    }
    Ok(())
}

#[test]
fn a_run_above_the_ceiling_fails() {
    // Act
    let slow = check_ceiling(Duration::from_secs(11), 10);
    let fast = check_ceiling(Duration::from_secs(10), 10);

    // Assert
    assert!(slow.is_err());
    assert!(fast.is_ok());
}

#[test]
fn every_platform_has_a_ceiling() {
    for platform in ["macos_arm64", "linux_x86_64", "linux_arm64"] {
        assert!(ceiling(platform) > 0, "{platform}");
    }
}

#[tokio::test]
#[ignore = "needs the arctic model; run by the arctic jobs in model-tests.yml"]
async fn a_v011_store_upgrade_on_arctic_stays_under_the_ceiling() {
    // Arrange
    let dir = tempfile::tempdir().unwrap();
    let cache =
        std::env::var("LIAM_EVAL_CACHE_DIR").expect("LIAM_EVAL_CACHE_DIR names the model cache");
    let key_lines = format!(
        "[embedder]\nprovider = \"local\"\ncache_dir = \"{cache}\"\n\
         [encryption]\nmaster_key = \"file\"\nkey_file = \"{}/master.key\"\n{REMOVED_KEYS}",
        dir.path().display()
    );
    let store = V011Store::build(dir.path(), NODES, &key_lines).await;

    // Act
    let started = Instant::now();
    let output = Command::new(env!("CARGO_BIN_EXE_liam"))
        .args(["--config", store.config_path.to_str().unwrap()])
        .args(["upgrade", "--yes", "--no-launchd"])
        .current_dir(dir.path())
        .env("HOME", dir.path())
        .env_remove("LIAM_CONFIG")
        .stdin(std::process::Stdio::null())
        .output()
        .expect("run liam");
    let took = started.elapsed();

    // Assert
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    println!(
        "upgrade of {NODES} nodes on {PLATFORM}: {:.1}s",
        took.as_secs_f64()
    );
    check_ceiling(took, ceiling(PLATFORM)).unwrap();
}
