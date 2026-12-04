// SPDX-License-Identifier: Apache-2.0
//! Recall quality with tiering on, measured through the `recall` tool.
//!
//! The corpora and floors are the ones `retrieval_eval::crosslingual_baseline`
//! and `retrieval_eval::multilingual` use on a store that keeps every vector.
//! Here the store runs with `tiering.enabled`, and [`DEMOTED_FRACTION`] of the
//! memories are demoted before any question is asked, so they are found only
//! through the cold signature arm. The tool lives in this binary, which is why
//! these runs sit here and not beside the baselines. A run that finishes
//! prints a PASS or FAIL verdict and never fails the test: the verdict is
//! recorded in `ci/eval-ceilings.toml`, and a FAIL keeps tiering off by default.
//!
//! ```text
//! LIAM_EVAL_CACHE_DIR=<model dir> cargo test --release -p liam-daemon --bin liamd -- \
//!     --ignored --nocapture tool_eval::tiering_on::
//! ```

use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::Arc;

use liam_daemon::retrieval_eval::ndcg_at_10;
use liam_model::{Embedder, TextKind};
use liam_store::{Millis, NewNode, Tier, TierMove};
use rmcp::handler::server::wrapper::Parameters;
use serde::Deserialize;
use tokio_util::sync::CancellationToken;

use crate::config::Config;
use crate::mcp::{MemoryServer, RecallArgs};

const CROSS_CASES: &str = include_str!("../retrieval_eval/fusion/confirm/cross_cases.txt");
const SAME_CASES: &str = include_str!("../retrieval_eval/fusion/confirm/same_cases.txt");
const CROSS_FILLER: &str = include_str!("../retrieval_eval/crosslingual/filler.txt");
const NATURAL_FILLER: &str = include_str!("../retrieval_eval/fusion/naturalistic_filler.txt");
const PAIRS_JSON: &str = include_str!("../retrieval_eval/multilingual/pairs.json");
const BASELINE_JSON: &str =
    include_str!("../retrieval_eval/multilingual/baseline-arctic-embed-m-v2-384.json");
const EN_JSON: &str = include_str!("../retrieval_eval/multilingual/en.json");
const PT_JSON: &str = include_str!("../retrieval_eval/multilingual/pt.json");
const ES_JSON: &str = include_str!("../retrieval_eval/multilingual/es.json");

/// The share of memories demoted to the cold tier before the questions run.
pub(crate) const DEMOTED_FRACTION: f64 = 0.5;

const DIMS: usize = 384;
const SYNTHESIS_TIMEOUT_SECS: u64 = 300;
/// Production recall asks for 8 hits by default.
const RECALL_K: usize = 8;
const NDCG_K: usize = 10;
const CACHE_DIR_ENV: &str = "LIAM_EVAL_CACHE_DIR";
const DEMOTE_SOURCE: &str = "tiering-eval";
const DEMOTE_RUN_ID: &str = "tiering-eval-run";
const DEMOTE_REASON: &str = "eval";

/// The cross-language floor on hit@8, as in `crosslingual_baseline`: 44 of 48.
const HIT_AT_8_FLOOR: f64 = 44.0 / 48.0;
/// The multilingual gate, as in `multilingual`.
const LANGUAGE_TOLERANCE: f64 = 0.05;
const MEAN_TOLERANCE: f64 = 0.02;
const FLOAT_SLACK: f64 = 1e-9;
const GATING_LANGUAGES: [(&str, &str); 3] = [("en", EN_JSON), ("pt", PT_JSON), ("es", ES_JSON)];

/// One question and the indices of the memories that answer it.
struct Question {
    id: String,
    text: String,
    relevant: Vec<usize>,
}

struct Corpus {
    memories: Vec<String>,
    questions: Vec<Question>,
}

/// Whether memory `index` is demoted: spreads `DEMOTED_FRACTION` evenly, so
/// the gold memories are demoted at the same rate as the rest.
fn is_demoted(index: usize) -> bool {
    let share = |n: usize| (n as f64 * DEMOTED_FRACTION).floor();
    share(index + 1) > share(index)
}

fn demoted_count(memories: usize) -> usize {
    (0..memories).filter(|i| is_demoted(*i)).count()
}

fn data_lines(raw: &str) -> impl Iterator<Item = Vec<&str>> {
    raw.lines()
        .filter(|line| !line.trim().is_empty() && !line.starts_with('#'))
        .map(|line| line.split('|').map(str::trim).collect())
}

fn crosslingual_corpus() -> Corpus {
    let mut memories = Vec::new();
    let mut questions = Vec::new();
    for f in data_lines(CROSS_CASES) {
        questions.push(Question {
            id: f[0].into(),
            text: f[3].into(),
            relevant: vec![memories.len()],
        });
        memories.extend([f[4], f[5], f[6], f[7]].map(String::from));
    }
    for f in data_lines(SAME_CASES) {
        memories.extend(f[3..7].iter().map(|t| t.to_string()));
    }
    let filler = data_lines(CROSS_FILLER).chain(data_lines(NATURAL_FILLER));
    memories.extend(filler.map(|f| f[1].to_string()));
    Corpus {
        memories,
        questions,
    }
}

#[derive(Deserialize)]
struct Pair {
    qid: String,
    relevant: Vec<String>,
}

#[derive(Deserialize)]
struct PairsFile {
    pairs: Vec<Pair>,
}

#[derive(Deserialize)]
struct LanguageData {
    queries: BTreeMap<String, String>,
    facts: BTreeMap<String, String>,
}

fn language_corpus(raw: &str) -> Corpus {
    let data: LanguageData = serde_json::from_str(raw).expect("parse a language file");
    let pairs: PairsFile = serde_json::from_str(PAIRS_JSON).expect("parse pairs.json");
    let index_of: HashMap<&str, usize> = data
        .facts
        .keys()
        .enumerate()
        .map(|(i, id)| (id.as_str(), i))
        .collect();
    let questions = pairs
        .pairs
        .iter()
        .map(|pair| Question {
            id: pair.qid.clone(),
            text: data.queries[&pair.qid].clone(),
            relevant: pair
                .relevant
                .iter()
                .map(|id| index_of[id.as_str()])
                .collect(),
        })
        .collect();
    Corpus {
        memories: data.facts.values().cloned().collect(),
        questions,
    }
}

/// A server on a store opened the way `liamd` opens it with tiering on, with
/// every memory written and the demoted share moved to the cold tier.
struct Tiered {
    server: MemoryServer,
    index_of_handle: HashMap<String, usize>,
    demoted: usize,
    _dir: tempfile::TempDir,
}

fn tiering_on_config(provider: &str) -> Config {
    let mut config = Config::default();
    config.embedder.provider = provider.into();
    config.embedding_dims = DIMS;
    config.tiering.enabled = true;
    if let Some(dir) = std::env::var_os(CACHE_DIR_ENV) {
        config.embedder.cache_dir = dir.into_string().expect("cache dir is UTF-8");
    }
    config
}

async fn tiered_server(
    config: &Config,
    embedder: Arc<dyn Embedder>,
    memories: &[String],
) -> Tiered {
    let dir = tempfile::tempdir().expect("temp dir");
    let store = liam_daemon::store_open::open_database(config, &dir.path().join("eval.db"))
        .await
        .expect("open store");
    let mut index_of_handle = HashMap::new();
    let mut inserted = Vec::new();
    for (i, text) in memories.iter().enumerate() {
        let vector = embedder
            .embed(text, TextKind::Document)
            .await
            .expect("embed memory");
        let node =
            NewNode::now("fact", format!("memory-{i}"), text.as_str()).with_embedding(vector);
        let id = store.insert(node).await.expect("insert");
        index_of_handle.insert(id.handle().to_string(), i);
        inserted.push(id);
    }
    let went_cold_at = Millis::now();
    let mut demoted = 0;
    for (i, id) in inserted.iter().enumerate().filter(|(i, _)| is_demoted(*i)) {
        let key = store
            .lineage_of(id)
            .await
            .expect("read lineage")
            .unwrap_or_else(|| panic!("memory {i} has no lineage"));
        let change = TierMove {
            lineage_key: key,
            to: Tier::Cold,
            run_id: DEMOTE_RUN_ID.into(),
            reason: DEMOTE_REASON.into(),
            changed_at: went_cold_at,
            residency_until: None,
        };
        let outcome = store
            .demote_lineage(&change, DEMOTE_SOURCE)
            .await
            .expect("demote");
        assert_eq!(outcome, liam_store::ApplyOutcome::Applied, "memory {i}");
        demoted += 1;
    }
    let server = MemoryServer::new(Arc::new(store), embedder, SYNTHESIS_TIMEOUT_SECS);
    Tiered {
        server,
        index_of_handle,
        demoted,
        _dir: dir,
    }
}

/// The memory indices a `recall` reply names, best first. A hit opens with
/// `[kind handle] label` and the hits are separated by a blank line.
fn indices_in_reply(text: &str, index_of_handle: &HashMap<String, usize>) -> Vec<usize> {
    text.split("\n\n")
        .filter_map(|block| {
            let head = block.lines().next()?.strip_prefix('[')?;
            let (_, rest) = head.split_once(' ')?;
            let (handle, _) = rest.split_once(']')?;
            index_of_handle.get(handle).copied()
        })
        .collect()
}

async fn recall_indices(tiered: &Tiered, question: &str, k: usize) -> Vec<usize> {
    let args = RecallArgs {
        query: question.to_string(),
        kind: None,
        scope: None,
        k: Some(k),
        as_of: None,
        mode: None,
    };
    let reply = tiered
        .server
        .recall_tool(Parameters(args), CancellationToken::new())
        .await;
    let text = &reply.content[0].as_text().expect("a text reply").text;
    indices_in_reply(text, &tiered.index_of_handle)
}

/// What a tiering-on run measured, and whether it stayed within its floor.
#[derive(Debug)]
struct Verdict {
    pass: bool,
    summary: String,
}

impl Verdict {
    fn line(&self, name: &str) -> String {
        let word = if self.pass { "PASS" } else { "FAIL" };
        format!("tiering_gate {name}: {word}: {}", self.summary)
    }
}

struct CrosslingualRun {
    demoted: usize,
    memories: usize,
    questions: usize,
    verdict: Verdict,
}

async fn run_crosslingual(provider: &str) -> CrosslingualRun {
    let config = tiering_on_config(provider);
    let embedder = liam_daemon::models::build_embedder(&config).expect("load the embedder");
    let corpus = crosslingual_corpus();
    let tiered = tiered_server(&config, embedder.clone(), &corpus.memories).await;
    let mut hits = 0;
    for q in &corpus.questions {
        let order = recall_indices(&tiered, &q.text, RECALL_K).await;
        if order.iter().any(|i| q.relevant.contains(i)) {
            hits += 1;
        } else {
            println!("miss {}", q.id);
        }
    }
    let hit8 = hits as f64 / corpus.questions.len() as f64;
    let verdict = Verdict {
        pass: hit8 >= HIT_AT_8_FLOOR,
        summary: format!(
            "hit@8 {hit8:.3} against the floor {HIT_AT_8_FLOOR:.3}, {} of {} memories demoted",
            tiered.demoted,
            corpus.memories.len()
        ),
    };
    CrosslingualRun {
        demoted: tiered.demoted,
        memories: corpus.memories.len(),
        questions: corpus.questions.len(),
        verdict,
    }
}

/// Fails when a gating language, or their mean, falls past its tolerance.
fn multilingual_gate(
    baseline: &BTreeMap<String, f64>,
    measured: &BTreeMap<String, f64>,
) -> Verdict {
    let mut reasons = Vec::new();
    let mut lines = Vec::new();
    let (mut base_sum, mut now_sum) = (0.0, 0.0);
    for (code, _) in GATING_LANGUAGES {
        let (base, now) = (baseline[code], measured[code]);
        base_sum += base;
        now_sum += now;
        lines.push(format!("{code} {now:.3} (baseline {base:.3})"));
        if now < base - LANGUAGE_TOLERANCE - FLOAT_SLACK {
            reasons.push(format!("{code} fell more than {LANGUAGE_TOLERANCE}"));
        }
    }
    let n = GATING_LANGUAGES.len() as f64;
    let (base_mean, now_mean) = (base_sum / n, now_sum / n);
    if now_mean < base_mean - MEAN_TOLERANCE - FLOAT_SLACK {
        reasons.push(format!("the mean fell more than {MEAN_TOLERANCE}"));
    }
    let detail = if reasons.is_empty() {
        String::new()
    } else {
        format!("; {}", reasons.join(", "))
    };
    Verdict {
        pass: reasons.is_empty(),
        summary: format!("nDCG@10 {}, mean {now_mean:.3}{detail}", lines.join(", ")),
    }
}

async fn run_multilingual(provider: &str) -> (usize, Verdict) {
    #[derive(Deserialize)]
    struct Baseline {
        ndcg_at_10: BTreeMap<String, f64>,
    }
    let baseline: Baseline = serde_json::from_str(BASELINE_JSON).expect("parse the baseline");
    let config = tiering_on_config(provider);
    let embedder = liam_daemon::models::build_embedder(&config).expect("load the embedder");
    let mut measured = BTreeMap::new();
    let mut demoted = 0;
    for (code, raw) in GATING_LANGUAGES {
        let corpus = language_corpus(raw);
        let tiered = tiered_server(&config, embedder.clone(), &corpus.memories).await;
        demoted += tiered.demoted;
        let mut total = 0.0;
        for q in &corpus.questions {
            let order = recall_indices(&tiered, &q.text, NDCG_K).await;
            let retrieved: Vec<String> = order.iter().map(|i| i.to_string()).collect();
            let relevant_ids: Vec<String> = q.relevant.iter().map(|i| i.to_string()).collect();
            let relevant: HashSet<&str> = relevant_ids.iter().map(String::as_str).collect();
            total += ndcg_at_10(&retrieved, &relevant);
        }
        measured.insert(code.to_string(), total / corpus.questions.len() as f64);
    }
    (demoted, multilingual_gate(&baseline.ndcg_at_10, &measured))
}

#[cfg(test)]
mod tests {
    use super::*;

    const RECORD_PATH: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../ci/eval-ceilings.toml");
    const PLATFORMS: [&str; 3] = ["macos_arm64", "linux_x86_64", "linux_arm64"];

    #[test]
    fn half_of_the_memories_are_demoted_at_a_fraction_of_one_half() {
        // Arrange
        let memories = 444;

        // Act
        let demoted = demoted_count(memories);

        // Assert
        assert_eq!(demoted, memories / 2);
    }

    #[tokio::test]
    async fn a_crosslingual_run_with_tiering_on_goes_through_recall_and_completes() {
        // Arrange
        let provider = liam_daemon::models::MOCK_PROVIDER;

        // Act
        let run = run_crosslingual(provider).await;

        // Assert
        // The mock vectors carry no meaning, so only the shape of the run is checked.
        assert_eq!(run.questions, 48);
        assert_eq!(run.memories, 444);
        assert_eq!(run.demoted, demoted_count(run.memories));
        assert!(run.verdict.line("crosslingual").contains("tiering_gate"));
    }

    #[tokio::test]
    async fn a_multilingual_run_with_tiering_on_demotes_memories_and_reports_every_language() {
        // Arrange
        let provider = liam_daemon::models::MOCK_PROVIDER;

        // Act
        let (demoted, verdict) = run_multilingual(provider).await;

        // Assert
        assert!(demoted > 0);
        for (code, _) in GATING_LANGUAGES {
            assert!(verdict.summary.contains(code), "{}", verdict.summary);
        }
    }

    #[test]
    fn every_gating_language_corpus_points_each_question_at_a_memory_it_holds() {
        for (code, raw) in GATING_LANGUAGES {
            // Arrange
            let expected_questions = serde_json::from_str::<PairsFile>(PAIRS_JSON)
                .unwrap()
                .pairs
                .len();

            // Act
            let corpus = language_corpus(raw);

            // Assert
            assert_eq!(corpus.questions.len(), expected_questions, "{code}");
            for question in &corpus.questions {
                assert!(!question.text.is_empty(), "{code} {}", question.id);
                assert!(!question.relevant.is_empty(), "{code} {}", question.id);
                assert!(
                    question.relevant.iter().all(|i| *i < corpus.memories.len()),
                    "{code} {}",
                    question.id
                );
            }
        }
    }

    #[test]
    fn the_gate_fails_when_the_mean_falls_past_its_tolerance_though_no_language_does() {
        // Arrange
        let baseline: BTreeMap<String, f64> = GATING_LANGUAGES
            .iter()
            .map(|(code, _)| (code.to_string(), 0.9))
            .collect();
        let each_drop = LANGUAGE_TOLERANCE - 0.001;
        let measured: BTreeMap<String, f64> = baseline
            .iter()
            .map(|(code, base)| (code.clone(), base - each_drop))
            .collect();

        // Act
        let verdict = multilingual_gate(&baseline, &measured);

        // Assert
        assert!(!verdict.pass);
        assert!(verdict.summary.contains("the mean fell more than"));
        assert!(!verdict.summary.contains("fell more than 0.05"));
    }

    #[tokio::test]
    async fn a_hit_in_a_reply_maps_back_to_its_memory() {
        // Arrange
        let config = tiering_on_config(liam_daemon::models::MOCK_PROVIDER);
        let embedder = liam_daemon::models::build_embedder(&config).unwrap();
        let memories = vec!["alpha one".to_string(), "beta two".to_string()];
        let tiered = tiered_server(&config, embedder, &memories).await;

        // Act
        let order = recall_indices(&tiered, "alpha one", RECALL_K).await;

        // Assert
        let mut seen = order.clone();
        seen.sort_unstable();
        assert_eq!(seen, vec![0, 1]);
    }

    #[test]
    fn the_gate_fails_when_a_language_falls_past_the_tolerance() {
        // Arrange
        let baseline: BTreeMap<String, f64> = GATING_LANGUAGES
            .iter()
            .map(|(code, _)| (code.to_string(), 0.9))
            .collect();
        let mut measured = baseline.clone();

        // Act
        let at_tolerance = {
            measured.insert("en".into(), 0.9 - LANGUAGE_TOLERANCE);
            multilingual_gate(&baseline, &measured)
        };
        measured.insert("en".into(), 0.9 - LANGUAGE_TOLERANCE - 0.01);
        let past = multilingual_gate(&baseline, &measured);

        // Assert
        assert!(past.summary.contains("en fell more than"), "{past:?}");
        assert!(!past.pass);
        assert!(!at_tolerance.summary.contains("en fell more than"));
    }

    #[test]
    fn every_platform_has_a_recorded_result_at_the_stated_fraction() {
        // Arrange
        let raw = std::fs::read_to_string(RECORD_PATH).expect("read ci/eval-ceilings.toml");

        // Act
        let record: toml::Table = raw.parse().expect("parse ci/eval-ceilings.toml");

        // Assert
        let gate = record["tiering_gate"].as_table().expect("[tiering_gate]");
        assert_eq!(gate["demoted_fraction"].as_float(), Some(DEMOTED_FRACTION));
        let mut all_pass = true;
        for platform in PLATFORMS {
            let result = gate[platform]["result"].as_str().expect(platform);
            assert!(matches!(result, "pass" | "fail"), "{platform}: {result}");
            all_pass &= result == "pass";
        }
        let overall = if all_pass { "pass" } else { "fail" };
        assert_eq!(gate["result"].as_str(), Some(overall));
    }

    /// Needs the arctic weights; see the module doc for the run command.
    #[tokio::test]
    #[ignore = "downloads embedder weights; see the module doc for the run command"]
    async fn cross_language_recall_with_tiering_on() {
        // Act
        let run = run_crosslingual(liam_daemon::models::LOCAL_PROVIDER).await;

        // Assert
        println!("{}", run.verdict.line("crosslingual"));
        assert_eq!(run.questions, 48);
    }

    /// Needs the arctic weights; see the module doc for the run command.
    #[tokio::test]
    #[ignore = "downloads embedder weights; see the module doc for the run command"]
    async fn multilingual_recall_with_tiering_on() {
        // Act
        let (demoted, verdict) = run_multilingual(liam_daemon::models::LOCAL_PROVIDER).await;

        // Assert
        println!("{}", verdict.line("multilingual"));
        assert!(demoted > 0);
    }
}
