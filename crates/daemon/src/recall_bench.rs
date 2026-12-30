// SPDX-License-Identifier: Apache-2.0
//! Recall benchmark: drives the real `MemoryServer` over an isolated store and
//! reports per-stage p50 and p95 latency (read from the metrics sink) and
//! nDCG@10 for a labelled pair file on an idle server.
//!
//! The pair file is tab separated, one pair per line: `query<TAB>relevant fact`.
//! Every distinct fact is remembered; the pair's fact is the one relevant
//! result for its query.
//!
//! # Two tiers
//!
//! - **Mock tier, always-on:** `MockEmbedder`, no network and
//!   never `~/.liam`. Runs under
//!   `cargo test -p liam-daemon --bin liamd recall_bench`.
//! - **Real tier, `#[ignore]`d:** the local embedder, downloading
//!   weights on first run. Reads the pair file named by `LIAM_RECALL_BENCH_PAIRS`
//!   (default: a small built-in set) and `LIAM_RECALL_BENCH_RUNS` (default 50).
//!   The embedder is built by the daemon's own `build_embedder`. The store
//!   is isolated in a temporary directory, but the model weights are read from
//!   and may be downloaded into the configured `embedder.cache_dir`;
//!   `LIAM_RECALL_BENCH_CACHE_DIR` overrides that directory:
//!
//!   ```text
//!   cargo test --release -p liam-daemon --bin liamd -- --ignored --nocapture recall_bench
//!   ```
//!
//! `LIAM_RECALL_BENCH_LOG_EXAMPLES` (`true` or `false`, default `true`) turns the
//! ranking log on or off for the real tier, so two runs show what logging
//! costs a recall.
//!
//! The metrics sink keeps the latest 50 samples per stage, so percentiles
//! describe the last 50 recalls of a phase however many runs are asked for.

use anyhow::Context as _;
use liam_daemon::retrieval_eval::ndcg_at_10;
use liam_model::Embedder;
use liam_store::{DefaultGraph, GraphConfig, SYSTEM_CLOCK};
use rmcp::handler::server::wrapper::Parameters;
use std::collections::HashMap;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use crate::config::Config;
use crate::mcp::{MemoryServer, RecallArgs, RememberArgs};
use crate::metrics::monotonic::Monotonic;
use crate::metrics::recorder::Metrics;
use crate::metrics::sink::{MemorySink, MetricsSink, Stage, Tool};
use crate::ranking_log::{self, RankingLogRun, RankingSink as _};
use crate::tiering::usage::UsageRecorder;
use crate::tool_eval::labels_in_order;

/// The environment variable that sets the number of runs per phase.
const RUNS_ENV: &str = "LIAM_RECALL_BENCH_RUNS";
/// The environment variable that overrides the model cache directory.
const CACHE_DIR_ENV: &str = "LIAM_RECALL_BENCH_CACHE_DIR";
/// The environment variable that turns the ranking log on or off.
#[cfg(test)]
const LOG_EXAMPLES_ENV: &str = "LIAM_RECALL_BENCH_LOG_EXAMPLES";
/// How long the bench waits for the ranking log to write what is queued.
const LOG_STOP_DEADLINE: std::time::Duration = std::time::Duration::from_secs(30);
/// Recalls per phase in the real tier unless `RUNS_ENV` says otherwise.
const DEFAULT_REAL_RUNS: usize = 50;
/// The name of the row for the whole `recall` call, after the stages.
const TOTAL_STAGE: &str = "total";

/// The kind every seeded fact carries.
const FACT_KIND: &str = "fact";
/// The database file inside the store directory.
const DB_FILE: &str = "recall-bench.db";
/// Results requested per recall, the depth nDCG@10 scores.
const RECALL_K: usize = 10;
/// Deadline `MemoryServer::new` requires for entity synthesis, which the bench
/// never triggers.
const SYNTHESIS_TIMEOUT_SECS: u64 = 300;
/// Alert minimum sample count; the bench raises no alerts.
const MIN_SAMPLES: usize = 1;

/// What one run of the benchmark needs.
#[derive(Debug, Clone)]
pub struct RecallBenchConfig {
    /// The labelled pair file.
    pub pairs: PathBuf,
    /// How many recalls to run per phase. Zero is an error.
    pub runs: usize,
    /// Where the isolated store is created.
    pub store_dir: PathBuf,
    /// A directory the store must never live under: the real `~/.liam`.
    pub forbidden_root: PathBuf,
    /// Whether recalls are queued for the ranking log, as in the daemon.
    pub log_examples: bool,
}

/// Latency percentiles of one stage, in milliseconds.
#[derive(Debug, Clone, PartialEq)]
pub struct StageLatency {
    pub stage: &'static str,
    pub p50_ms: f64,
    pub p95_ms: f64,
    /// Samples the sink recorded for the stage.
    pub samples: u64,
}

/// The result of one phase of recalls.
#[derive(Debug, Clone, PartialEq)]
pub struct PhaseReport {
    pub stages: Vec<StageLatency>,
    pub ndcg_at_10: f64,
}

/// The benchmark result.
#[derive(Debug, Clone, PartialEq)]
pub struct RecallBenchReport {
    pub runs: usize,
    pub store_dir: PathBuf,
    /// Recalls on an otherwise idle server.
    pub idle: PhaseReport,
    /// Rows the ranking log holds once the run is over.
    pub logged_rows: u64,
}

impl RecallBenchReport {
    /// The report as plain text, one line per stage.
    pub fn render(&self) -> String {
        let mut out = format!(
            "recall bench: {} runs per phase, store {}\n",
            self.runs,
            self.store_dir.display()
        );
        let _ = writeln!(out, "nDCG@10 {:.4}", self.idle.ndcg_at_10);
        let _ = writeln!(out, "ranking log rows {}", self.logged_rows);
        for stage in &self.idle.stages {
            let _ = writeln!(
                out,
                "  {:<14} p50 {:>9.3} ms  p95 {:>9.3} ms  ({} samples)",
                stage.stage, stage.p50_ms, stage.p95_ms, stage.samples
            );
        }
        out
    }
}

struct Pair {
    query: String,
    fact: String,
}

/// Runs the benchmark with the given embedder and timer. The timer measures the
/// stages, so a real run passes `InstantSource` and a test passes a ticking one.
///
/// # Errors
///
/// Fails when `runs` is zero, the store path is under the forbidden root, the
/// pair file cannot be read or parsed, or a seed fails.
pub async fn run_recall_bench(
    config: &RecallBenchConfig,
    embedder: Arc<dyn Embedder>,
    timer: Arc<dyn Monotonic>,
) -> anyhow::Result<RecallBenchReport> {
    tracing::debug!(runs = config.runs, "recall bench: validating");
    anyhow::ensure!(
        config.runs >= 1,
        "{RUNS_ENV} must be at least 1, got {}",
        config.runs
    );
    anyhow::ensure!(
        !config.store_dir.starts_with(&config.forbidden_root),
        "refusing to benchmark in {}: it is under {}",
        config.store_dir.display(),
        config.forbidden_root.display()
    );
    let pairs = read_pairs(&config.pairs)?;

    tracing::debug!(pairs = pairs.len(), "recall bench: seeding the store");
    let server = open_server(&config.store_dir, embedder).await?;
    seed(&server, &pairs).await?;
    let (server, ranking) = with_ranking_log(server, config.log_examples);

    tracing::debug!("recall bench: idle phase");
    let idle = run_phase(&server, &pairs, config.runs, &timer).await?;
    let logged_rows = finish_ranking_log(&server, ranking).await?;

    Ok(RecallBenchReport {
        runs: config.runs,
        store_dir: config.store_dir.clone(),
        idle,
        logged_rows,
    })
}

fn read_pairs(path: &Path) -> anyhow::Result<Vec<Pair>> {
    let text = std::fs::read_to_string(path)
        .with_context(|| format!("reading the pair file {}", path.display()))?;
    let mut pairs = Vec::new();
    for (index, line) in text.lines().enumerate() {
        if line.trim().is_empty() {
            continue;
        }
        let (query, fact) = line.split_once('\t').with_context(|| {
            format!(
                "pair file line {} needs `query<TAB>relevant fact`",
                index + 1
            )
        })?;
        pairs.push(Pair {
            query: query.trim().to_string(),
            fact: fact.trim().to_string(),
        });
    }
    anyhow::ensure!(
        !pairs.is_empty(),
        "the pair file {} has no pairs",
        path.display()
    );
    Ok(pairs)
}

/// Starts the ranking log task and gives the server its log, when `enabled`.
fn with_ranking_log(server: MemoryServer, enabled: bool) -> (MemoryServer, Option<RankingLogRun>) {
    if !enabled {
        return (server, None);
    }
    let ranking = crate::config::RankingConfig::default();
    let (log, task) = ranking_log::start(
        &ranking,
        server.shared_store() as Arc<dyn ranking_log::RankingSink>,
    );
    let server = match log {
        Some(log) => server.with_ranking_log(log),
        None => server,
    };
    (server, Some(RankingLogRun::start(task)))
}

/// Waits for the queued recalls to be written and counts the rows.
async fn finish_ranking_log(
    server: &MemoryServer,
    ranking: Option<RankingLogRun>,
) -> anyhow::Result<u64> {
    if let Some(ranking) = ranking {
        ranking.stop(LOG_STOP_DEADLINE).await;
    }
    let counts = server
        .shared_store()
        .ranking_log_counts()
        .await
        .context("counting the logged rows")?;
    Ok(counts.rows)
}

async fn open_server(dir: &Path, embedder: Arc<dyn Embedder>) -> anyhow::Result<MemoryServer> {
    std::fs::create_dir_all(dir)
        .with_context(|| format!("creating the store directory {}", dir.display()))?;
    let db = dir.join(DB_FILE);
    let store = DefaultGraph::open(&db.to_string_lossy(), GraphConfig::new(embedder.dims()))
        .await
        .context("opening the benchmark store")?;
    let defaults = Config::default();
    // Without these the record_usage and issue_handles stages would never run.
    let server = MemoryServer::new(store, embedder, SYNTHESIS_TIMEOUT_SECS);
    Ok(server
        .with_usage_recorder(Arc::new(UsageRecorder::new(
            defaults.tiering.max_tracked_items,
        )))
        .with_feedback(
            defaults.tiering.feedback_per_producer_per_hour,
            defaults.tiering.max_tracked_items,
        ))
}

/// Remembers each distinct fact once, labelled with its own text.
async fn seed(server: &MemoryServer, pairs: &[Pair]) -> anyhow::Result<()> {
    let mut seen = HashMap::new();
    for pair in pairs {
        if seen.insert(pair.fact.as_str(), ()).is_some() {
            continue;
        }
        let reply = server
            .remember(Parameters(RememberArgs {
                kind: FACT_KIND.to_string(),
                label: pair.fact.clone(),
                content: pair.fact.clone(),
                scope: None,
                subject: None,
                attributes: None,
                valid_from: None,
                confidence: None,
                episode: None,
            }))
            .await;
        anyhow::ensure!(reply.starts_with("remembered "), "seeding failed: {reply}");
    }
    Ok(())
}

/// `runs` recalls on a copy of `server` that reports to a fresh sink; scores
/// their mean nDCG@10 and reads each stage's percentiles from that sink.
async fn run_phase(
    server: &MemoryServer,
    pairs: &[Pair],
    runs: usize,
    timer: &Arc<dyn Monotonic>,
) -> anyhow::Result<PhaseReport> {
    let sink = Arc::new(MemorySink::new(&SYSTEM_CLOCK));
    let metrics = Arc::new(
        Metrics::new(sink.clone(), &SYSTEM_CLOCK, MIN_SAMPLES).with_monotonic(timer.clone()),
    );
    let metered = server.clone().with_metrics(metrics);

    let mut total = 0.0;
    for run in 0..runs {
        let pair = &pairs[run % pairs.len()];
        let reply = metered
            .recall(Parameters(RecallArgs {
                query: pair.query.clone(),
                kind: None,
                scope: None,
                k: Some(RECALL_K),
                as_of: None,
                mode: None,
            }))
            .await;
        let ranked = labels_in_order(&reply);
        total += ndcg_at_10(&ranked, &[pair.fact.as_str()].into());
    }
    Ok(PhaseReport {
        stages: read_stages(sink.as_ref()),
        ndcg_at_10: total / runs as f64,
    })
}

fn read_stages(sink: &MemorySink) -> Vec<StageLatency> {
    let readings = sink.snapshot().readings;
    let find = |metric| readings.iter().find(|reading| reading.metric == metric);
    let stages = Stage::ALL.map(|stage| (stage.name(), stage.metrics()));
    let total = (TOTAL_STAGE, Tool::Recall.metrics());
    stages
        .into_iter()
        .chain([total])
        .map(|(stage, [p50, p95])| StageLatency {
            stage,
            p50_ms: find(p50).map_or(0.0, |reading| reading.value),
            p95_ms: find(p95).map_or(0.0, |reading| reading.value),
            samples: find(p50).map_or(0, |reading| reading.samples),
        })
        .collect()
}

#[cfg(test)]
mod pairs_tests;

#[cfg(test)]
mod tests {
    use super::*;

    use std::time::Duration;

    use crate::metrics::monotonic::{InstantSource, TickingMonotonic};

    const RUNS: usize = 5;
    const PAIRS: &str = "how do we retry safely\tclients send an idempotency key on every retry\n\
        why did login loop\tthe sso callback dropped the session cookie\n\
        which db pool size\tledger-core caps the postgres pool at 40 connections\n";
    const MOCK_DIMS: usize = 8;

    /// A tick under a millisecond, so every stage lasts a nonzero time.
    const TICK: Duration = Duration::from_micros(250);

    fn config(dir: &Path, runs: usize) -> RecallBenchConfig {
        let pairs = dir.join("pairs.tsv");
        std::fs::write(&pairs, PAIRS).unwrap();
        RecallBenchConfig {
            pairs,
            runs,
            store_dir: dir.join("store"),
            forbidden_root: dir.join("fake-home").join(".liam"),
            log_examples: false,
        }
    }

    async fn run(config: &RecallBenchConfig) -> anyhow::Result<RecallBenchReport> {
        run_recall_bench(
            config,
            Arc::new(liam_model::MockEmbedder::new(MOCK_DIMS)),
            Arc::new(TickingMonotonic::new(TICK)),
        )
        .await
    }

    fn stage<'a>(phase: &'a PhaseReport, name: &str) -> &'a StageLatency {
        phase.stages.iter().find(|s| s.stage == name).unwrap()
    }

    #[tokio::test]
    async fn the_report_has_p50_and_p95_for_every_stage_and_an_ndcg() {
        // Arrange
        let dir = tempfile::tempdir().unwrap();
        let config = config(dir.path(), RUNS);

        // Act
        let report = run(&config).await.unwrap();

        // Assert
        let expected: Vec<&str> = Stage::ALL
            .iter()
            .map(|stage| stage.name())
            .chain([TOTAL_STAGE])
            .collect();
        let names: Vec<&str> = report.idle.stages.iter().map(|s| s.stage).collect();
        assert_eq!(names, expected);
        for s in &report.idle.stages {
            assert!(s.p50_ms > 0.0, "{} p50", s.stage);
            assert!(s.p95_ms >= s.p50_ms, "{} p95 below p50", s.stage);
        }
        assert!(report.idle.ndcg_at_10 > 0.0 && report.idle.ndcg_at_10 <= 1.0);
        let text = report.render();
        assert!(text.contains("p50") && text.contains("p95") && text.contains("nDCG@10"));
    }

    #[tokio::test]
    async fn zero_runs_is_a_clear_error() {
        // Arrange
        let dir = tempfile::tempdir().unwrap();
        let config = config(dir.path(), 0);

        // Act
        let error = run(&config).await.unwrap_err();

        // Assert
        assert!(
            error
                .to_string()
                .contains("LIAM_RECALL_BENCH_RUNS must be at least 1"),
            "{error:#}"
        );
    }

    #[tokio::test]
    async fn the_store_lives_under_the_injected_dir_and_a_forbidden_root_is_refused() {
        // Arrange
        let dir = tempfile::tempdir().unwrap();
        let allowed = config(dir.path(), RUNS);
        let mut forbidden = config(dir.path(), RUNS);
        forbidden.store_dir = forbidden.forbidden_root.join("store");

        // Act
        let report = run(&allowed).await.unwrap();
        let error = run(&forbidden).await.unwrap_err();

        // Assert
        assert!(report.store_dir.starts_with(dir.path()));
        assert!(report.store_dir.join(DB_FILE).exists());
        assert!(error.to_string().contains("refusing"), "{error:#}");
        assert!(!forbidden.store_dir.exists());
    }

    #[tokio::test]
    async fn record_usage_and_issue_handles_are_sampled() {
        // Arrange
        let dir = tempfile::tempdir().unwrap();
        let config = config(dir.path(), RUNS);

        // Act
        let report = run(&config).await.unwrap();

        // Assert
        for name in ["record_usage", "issue_handles"] {
            assert!(stage(&report.idle, name).samples > 0, "{name}");
        }
        assert_eq!(stage(&report.idle, "total").samples, RUNS as u64);
    }

    #[tokio::test]
    async fn with_the_log_on_each_recall_is_logged_and_with_it_off_none_is() {
        // Arrange
        let dir = tempfile::tempdir().unwrap();
        let off = RecallBenchConfig {
            store_dir: dir.path().join("off"),
            ..config(dir.path(), RUNS)
        };
        let on = RecallBenchConfig {
            store_dir: dir.path().join("on"),
            log_examples: true,
            ..config(dir.path(), RUNS)
        };

        // Act
        let without_log = run(&off).await.unwrap();
        let with_log = run(&on).await.unwrap();

        // Assert
        assert_eq!(without_log.logged_rows, 0);
        assert!(with_log.logged_rows >= RUNS as u64, "{with_log:?}");
    }

    /// Real tier: prints the report for the local embedder. See
    /// the module doc for the run command.
    #[tokio::test]
    #[ignore = "downloads model weights; see module doc for the run command"]
    async fn real_models_report_recall_latency_and_ndcg() {
        // Arrange
        let mut daemon_config = Config::default();
        daemon_config.embedder.provider = liam_daemon::models::LOCAL_PROVIDER.into();
        if let Ok(dir) = std::env::var(CACHE_DIR_ENV) {
            daemon_config.embedder.cache_dir = dir;
        }
        let embedder = liam_daemon::models::build_embedder(&daemon_config)
            .expect("load the real embedder; needs network access for the first download");
        let dir = tempfile::tempdir().unwrap();
        let mut config = config(dir.path(), DEFAULT_REAL_RUNS);
        if let Ok(pairs) = std::env::var("LIAM_RECALL_BENCH_PAIRS") {
            config.pairs = PathBuf::from(pairs);
        }
        if let Ok(runs) = std::env::var(RUNS_ENV) {
            config.runs = runs.parse().expect("LIAM_RECALL_BENCH_RUNS is a number");
        }
        config.forbidden_root = Path::new(&std::env::var("HOME").unwrap_or_default()).join(".liam");
        config.log_examples = std::env::var(LOG_EXAMPLES_ENV).map_or(true, |value| {
            value.parse().expect("the switch is true or false")
        });

        // Act
        let report = run_recall_bench(&config, embedder, Arc::new(InstantSource::new()))
            .await
            .unwrap();

        // Assert
        println!("{}", report.render());
        assert!(report.idle.ndcg_at_10 > 0.0);
    }
}
