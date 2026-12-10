// SPDX-License-Identifier: Apache-2.0
//! File-backed retrieval baseline and its gate against `bench/baseline.toml`.
//!
//! The text-only golden-set run is deterministic, so its recall@10 and nDCG@10
//! must match the committed values at [`RECALL_DECIMALS`] places, and the
//! store's page count must stay within [`PAGE_COUNT_SLACK`] pages of the value
//! recorded for the current OS.

use serde::Deserialize;

use crate::retrieval_eval::{
    average_category_metrics, run_text_only_scoring, Category, CategoryMetrics,
};

/// Decimal places both sides of a recall or nDCG comparison are rounded to.
const RECALL_DECIMALS: i32 = 4;
/// Pages the live store may differ from the committed count before the gate fails.
const PAGE_COUNT_SLACK: i64 = 2;
/// Embedding width of the text-only store. No fact carries a vector, so it only has to be valid.
const BASELINE_DIMS: usize = 8;

/// The deterministic numbers measured from one file-backed run.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Live {
    recall_at_10: f64,
    ndcg_at_10: f64,
    page_count: i64,
    page_size: i64,
}

#[derive(Debug, Deserialize)]
struct Baseline {
    deterministic: Deterministic,
}

#[derive(Debug, Deserialize)]
struct Deterministic {
    recall_at_10: f64,
    ndcg_at_10: f64,
    page_size: i64,
    page_count: PageCounts,
}

#[derive(Debug, Deserialize)]
struct PageCounts {
    linux: i64,
    macos: i64,
}

/// Seeds and scores the golden set on a file-backed store, then reads its size
/// after a TRUNCATE checkpoint. Overall metrics are the micro average over every
/// scored question, as the real-tier report computes them.
async fn measure(store_path: &str) -> Live {
    let run = run_text_only_scoring(store_path, BASELINE_DIMS).await;
    // Fixed category order: summing in HashMap order changes the last float digit between runs.
    let all: Vec<CategoryMetrics> = Category::ALL
        .iter()
        .filter_map(|category| run.per_category.get(category))
        .flatten()
        .copied()
        .collect();
    let overall = average_category_metrics(&all).expect("golden set scores at least one question");

    let database = libsql::Builder::new_local(store_path)
        .build()
        .await
        .expect("reopen store file");
    let connection = database.connect().expect("connect to store file");
    drain(&connection, "PRAGMA wal_checkpoint(TRUNCATE)").await;
    Live {
        recall_at_10: overall.recall_at_10,
        ndcg_at_10: overall.ndcg_at_10,
        page_count: pragma(&connection, "page_count").await,
        page_size: pragma(&connection, "page_size").await,
    }
}

async fn drain(connection: &libsql::Connection, sql: &str) {
    let mut rows = connection.query(sql, ()).await.expect("run pragma");
    while rows.next().await.expect("read pragma row").is_some() {}
}

async fn pragma(connection: &libsql::Connection, name: &str) -> i64 {
    let mut rows = connection
        .query(&format!("PRAGMA {name}"), ())
        .await
        .expect("run pragma");
    rows.next()
        .await
        .expect("read pragma row")
        .expect("pragma returns a row")
        .get::<i64>(0)
        .expect("pragma value is an integer")
}

fn parse(text: &str) -> Result<Baseline, String> {
    toml::from_str(text).map_err(|error| error.to_string())
}

/// The committed page count for `os`, or `None` when none is recorded for it.
fn expected_page_count(counts: &PageCounts, os: &str) -> Option<i64> {
    match os {
        "linux" => Some(counts.linux),
        "macos" => Some(counts.macos),
        _ => None,
    }
}

fn rounded(value: f64) -> i64 {
    (value * 10f64.powi(RECALL_DECIMALS)).round() as i64
}

/// Compares `live` with the committed numbers. Each failure names the OS, the
/// metric and the live value, so a deliberate update can be copied from it.
fn check(baseline: &Baseline, live: &Live, os: &str) -> Result<(), String> {
    let committed = &baseline.deterministic;
    let mut failures = Vec::new();

    for (metric, expected, actual) in [
        ("recall_at_10", committed.recall_at_10, live.recall_at_10),
        ("ndcg_at_10", committed.ndcg_at_10, live.ndcg_at_10),
    ] {
        if rounded(expected) != rounded(actual) {
            failures.push(format!(
                "{os}: {metric} is {actual:.prec$} live but the baseline says {expected:.prec$}",
                prec = RECALL_DECIMALS as usize
            ));
        }
    }
    if committed.page_size != live.page_size {
        failures.push(format!(
            "{os}: page_size is {} live but the baseline says {}",
            live.page_size, committed.page_size
        ));
    }

    match expected_page_count(&committed.page_count, os) {
        Some(expected) => {
            if (expected - live.page_count).abs() > PAGE_COUNT_SLACK {
                failures.push(format!(
                    "{os}: page_count is {} live but the baseline says {expected} \
                     (allowed difference {PAGE_COUNT_SLACK})",
                    live.page_count
                ));
            }
        }
        None => eprintln!("skipping the page_count check: no baseline value for OS {os}"),
    }

    if failures.is_empty() {
        Ok(())
    } else {
        Err(failures.join("\n"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const COMMITTED: &str = include_str!("../../../bench/baseline.toml");
    const RECALL_DRIFT: f64 = 0.0002;

    async fn live() -> Live {
        let dir = tempfile::tempdir().expect("temp dir");
        let path = dir.path().join("liam.db");
        measure(path.to_str().expect("utf-8 path")).await
    }

    fn inline_toml(live: &Live, recall_drift: f64, page_drift: i64) -> String {
        format!(
            "[deterministic]\nrecall_at_10 = {}\nndcg_at_10 = {}\npage_size = {}\n\n\
             [deterministic.page_count]\nlinux = {}\nmacos = {}\n",
            live.recall_at_10 + recall_drift,
            live.ndcg_at_10,
            live.page_size,
            live.page_count + page_drift,
            live.page_count + page_drift,
        )
    }

    #[tokio::test]
    async fn two_runs_on_two_files_agree() {
        // Arrange
        // Act
        let first = live().await;
        let second = live().await;

        // Assert
        assert_eq!(first, second);
    }

    #[tokio::test]
    async fn committed_baseline_is_within_tolerance() {
        // Arrange
        let baseline = parse(COMMITTED).expect("committed toml parses");
        let live = live().await;

        // Act
        let result = check(&baseline, &live, std::env::consts::OS);

        // Assert
        // The one-command script reads these lines from `--nocapture` output.
        println!("BASELINE recall_at_10={:.4}", live.recall_at_10);
        println!("BASELINE ndcg_at_10={:.4}", live.ndcg_at_10);
        println!("BASELINE page_count={}", live.page_count);
        println!("BASELINE page_size={}", live.page_size);
        assert_eq!(result, Ok(()));
    }

    #[tokio::test]
    async fn recall_drift_fails_and_names_the_metric() {
        // Arrange
        let live = live().await;
        let baseline = parse(&inline_toml(&live, RECALL_DRIFT, 0)).expect("parses");

        // Act
        let error = check(&baseline, &live, "linux").expect_err("drift must fail");

        // Assert
        assert!(error.contains("recall_at_10"), "{error}");
        assert!(error.contains("linux"), "{error}");
    }

    #[tokio::test]
    async fn page_count_slack_boundary() {
        // Arrange
        let live = live().await;
        let cases = [
            (PAGE_COUNT_SLACK, true),
            (PAGE_COUNT_SLACK + 1, false),
            (-(PAGE_COUNT_SLACK + 1), false),
        ];

        for (drift, passes) in cases {
            let baseline = parse(&inline_toml(&live, 0.0, drift)).expect("parses");

            // Act
            let result = check(&baseline, &live, "linux");

            // Assert
            assert_eq!(result.is_ok(), passes, "drift {drift}: {result:?}");
            if let Err(error) = result {
                assert!(error.contains("page_count"), "{error}");
                assert!(error.contains("linux"), "{error}");
                assert!(error.contains(&live.page_count.to_string()), "{error}");
            }
        }
    }

    #[test]
    fn unknown_os_has_no_expected_page_count() {
        // Arrange
        let counts = PageCounts { linux: 1, macos: 2 };

        // Act
        let expected = expected_page_count(&counts, "freebsd");

        // Assert
        assert_eq!(expected, None);
    }

    #[test]
    fn committed_reference_records_its_hardware() {
        // Arrange
        let table: toml::Table = COMMITTED.parse().expect("committed toml parses");

        // Act
        let hardware = table
            .get("reference")
            .and_then(|reference| reference.get("hardware"))
            .and_then(toml::Value::as_table)
            .expect("[reference.hardware] is present");

        // Assert
        for key in ["cpu", "memory_bytes", "os", "rustc"] {
            assert!(hardware.contains_key(key), "reference.hardware lacks {key}");
        }
    }

    #[test]
    fn known_oses_pick_their_own_count() {
        // Arrange
        let counts = PageCounts { linux: 1, macos: 2 };

        // Act
        let picked = (
            expected_page_count(&counts, "linux"),
            expected_page_count(&counts, "macos"),
        );

        // Assert
        assert_eq!(picked, (Some(1), Some(2)));
    }

    #[tokio::test]
    async fn unknown_os_skips_the_page_count_check() {
        // Arrange
        let live = live().await;
        let baseline = parse(&inline_toml(&live, 0.0, 100)).expect("parses");

        // Act
        let result = check(&baseline, &live, "freebsd");

        // Assert
        assert_eq!(result, Ok(()));
    }

    #[test]
    fn missing_table_or_key_names_what_is_missing() {
        // Arrange
        let no_table = "[other]\nx = 1\n";
        let no_key = "[deterministic]\nndcg_at_10 = 0.5\npage_size = 4096\n\
                      [deterministic.page_count]\nlinux = 1\nmacos = 1\n";

        // Act
        let table_error = parse(no_table).expect_err("missing table");
        let key_error = parse(no_key).expect_err("missing key");

        // Assert
        assert!(table_error.contains("deterministic"), "{table_error}");
        assert!(key_error.contains("recall_at_10"), "{key_error}");
    }
}
