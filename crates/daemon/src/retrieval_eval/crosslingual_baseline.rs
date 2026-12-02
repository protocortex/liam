// SPDX-License-Identifier: Apache-2.0
//! Baseline for cross-language recall through the store's fused query.
//!
//! 48 hand-written questions, 8 for each direction among en, pt and es, are
//! asked of a 444-memory store at 384 dims through `query_explained`, the way
//! production recall does: the text goes through `lexical_text`, the store
//! fuses `candidate_pool(8)` candidates, and the first 8 hits are kept. Each question has one gold memory in
//! another language and three near-topic distractors. The store also holds a
//! same-language set and unrelated filler, so common words are as frequent as
//! in a real store.
//!
//! ```text
//! LIAM_EVAL_CACHE_DIR=<model dir> cargo test --release -j 2 -p liam-daemon --lib -- \
//!     --ignored --nocapture crosslingual_baseline::
//! ```

use std::collections::{BTreeMap, HashMap, HashSet};

use liam_model::{Embedder, TextKind};
use liam_store::{DefaultGraph, GraphConfig, NewNode, Query};

use super::ndcg_at_10;
use crate::recall::{candidate_pool, lexical_text};

const CROSS_CASES: &str = include_str!("fusion/confirm/cross_cases.txt");
const SAME_CASES: &str = include_str!("fusion/confirm/same_cases.txt");
const CROSS_FILLER: &str = include_str!("crosslingual/filler.txt");
const NATURAL_FILLER: &str = include_str!("fusion/naturalistic_filler.txt");

const DIMS: usize = 384;
/// Production recall asks for 8 hits by default.
const K: usize = 8;
const NDCG_K: usize = 10;

/// Measured on this set at 384 dims: 45 of 48 on Apple Silicon and 44 of 48 on the
/// x86 Linux CI runner, whose ONNX math differs slightly. The floor is the lower.
const HIT_AT_8_FLOOR: f64 = 44.0 / 48.0;

struct Question {
    id: String,
    text: String,
    gold: usize,
}

struct Scenario {
    memories: Vec<String>,
    questions: Vec<Question>,
}

fn data_lines(raw: &str) -> impl Iterator<Item = Vec<&str>> {
    raw.lines()
        .filter(|line| !line.trim().is_empty() && !line.starts_with('#'))
        .map(|line| line.split('|').map(str::trim).collect())
}

fn scenario() -> Scenario {
    let mut memories = Vec::new();
    let mut questions = Vec::new();
    for f in data_lines(CROSS_CASES) {
        questions.push(Question {
            id: f[0].into(),
            text: f[3].into(),
            gold: memories.len(),
        });
        memories.extend([f[4], f[5], f[6], f[7]].map(String::from));
    }
    for f in data_lines(SAME_CASES) {
        memories.extend(f[3..7].iter().map(|t| t.to_string()));
    }
    let filler = data_lines(CROSS_FILLER).chain(data_lines(NATURAL_FILLER));
    memories.extend(filler.map(|f| f[1].to_string()));
    Scenario {
        memories,
        questions,
    }
}

/// The question's language pair, such as `enpt`, from ids like `enpt03`.
fn direction(id: &str) -> &str {
    &id[..4]
}

/// What one question measured: the 1-based rank of the gold memory at k = 8
/// (`K + 1` when absent), its rank over the whole store, and its nDCG@10.
struct Outcome {
    rank_at_k: usize,
    full_rank: usize,
    ndcg: f64,
}

fn rank_of(order: &[usize], gold: usize, missing: usize) -> usize {
    order
        .iter()
        .position(|i| *i == gold)
        .map_or(missing, |p| p + 1)
}

async fn ids_in_order(
    store: &DefaultGraph,
    ids: &HashMap<String, usize>,
    q: &Question,
    vector: &[f32],
    pool: usize,
) -> Vec<usize> {
    let text = lexical_text(&q.text);
    let query = Query::text(text.as_str())
        .with_embedding(vector.to_vec())
        .with_k(pool);
    let hits = store.query_explained(&query).await.expect("query");
    hits.iter().map(|h| ids[h.hit.id.as_str()]).collect()
}

/// The first `k` hits of the pool production recall fuses for `k`.
async fn recall_order(
    store: &DefaultGraph,
    ids: &HashMap<String, usize>,
    q: &Question,
    vector: &[f32],
    k: usize,
) -> Vec<usize> {
    let mut order = ids_in_order(store, ids, q, vector, candidate_pool(k)).await;
    order.truncate(k);
    order
}

async fn measure(embedder: &dyn Embedder, scn: &Scenario) -> Vec<(String, Outcome)> {
    let dir = tempfile::tempdir().expect("temp dir");
    let path = dir.path().join("baseline.db");
    let store = DefaultGraph::open(path.to_str().expect("utf-8 path"), GraphConfig::new(DIMS))
        .await
        .expect("open store");
    let mut ids = HashMap::new();
    for (i, text) in scn.memories.iter().enumerate() {
        let vector = embedder
            .embed(text, TextKind::Document)
            .await
            .expect("embed memory");
        let node =
            NewNode::now("fact", format!("memory-{i}"), text.as_str()).with_embedding(vector);
        let id = store.insert(node).await.expect("insert");
        ids.insert(id.as_str().to_string(), i);
    }
    let n = scn.memories.len();
    let mut results = Vec::new();
    for q in &scn.questions {
        let vector = embedder
            .embed(&q.text, TextKind::Query)
            .await
            .expect("embed question");
        let at_k = recall_order(&store, &ids, q, &vector, K).await;
        let wide = ids_in_order(&store, &ids, q, &vector, n).await;
        let ten = recall_order(&store, &ids, q, &vector, NDCG_K).await;
        let retrieved: Vec<String> = ten.iter().map(|i| i.to_string()).collect();
        let gold = q.gold.to_string();
        let relevant = HashSet::from([gold.as_str()]);
        results.push((
            q.id.clone(),
            Outcome {
                rank_at_k: rank_of(&at_k, q.gold, K + 1),
                full_rank: rank_of(&wide, q.gold, n + 1),
                ndcg: ndcg_at_10(&retrieved, &relevant),
            },
        ));
    }
    results
}

struct Summary {
    n: usize,
    hit1: f64,
    hit3: f64,
    hit8: f64,
    mrr: f64,
    ndcg: f64,
}

fn summarize(results: &[&Outcome]) -> Summary {
    let n = results.len().max(1) as f64;
    let share = |f: &dyn Fn(&Outcome) -> bool| results.iter().filter(|r| f(r)).count() as f64 / n;
    Summary {
        n: results.len(),
        hit1: share(&|r| r.rank_at_k <= 1),
        hit3: share(&|r| r.rank_at_k <= 3),
        hit8: share(&|r| r.rank_at_k <= K),
        mrr: results
            .iter()
            .map(|r| 1.0 / r.full_rank as f64)
            .sum::<f64>()
            / n,
        ndcg: results.iter().map(|r| r.ndcg).sum::<f64>() / n,
    }
}

fn render(results: &[(String, Outcome)]) -> String {
    let mut by_direction: BTreeMap<&str, Vec<&Outcome>> = BTreeMap::new();
    for (id, r) in results {
        by_direction.entry(direction(id)).or_default().push(r);
    }
    let mut out = String::from(
        "| direction | n | hit@1 | hit@3 | hit@8 | MRR | nDCG@10 |\n|---|---|---|---|---|---|---|\n",
    );
    let all: Vec<&Outcome> = results.iter().map(|(_, r)| r).collect();
    let rows = by_direction
        .iter()
        .map(|(d, rs)| (*d, summarize(rs)))
        .chain([("total", summarize(&all))]);
    for (name, s) in rows {
        out.push_str(&format!(
            "| {name} | {} | {:.3} | {:.3} | {:.3} | {:.3} | {:.3} |\n",
            s.n, s.hit1, s.hit3, s.hit8, s.mrr, s.ndcg
        ));
    }
    out
}

/// Fails when total hit@8 is below the pinned floor.
fn check_floor(results: &[(String, Outcome)]) -> Result<(), String> {
    let all: Vec<&Outcome> = results.iter().map(|(_, r)| r).collect();
    let hit8 = summarize(&all).hit8;
    if hit8 < HIT_AT_8_FLOOR {
        return Err(format!(
            "cross-language hit@8 {hit8:.3} fell below the floor {HIT_AT_8_FLOOR:.3}"
        ));
    }
    Ok(())
}

fn build_embedder(provider: &str) -> std::sync::Arc<dyn Embedder> {
    let mut config = crate::config::Config::default();
    config.embedder.provider = provider.into();
    config.embedding_dims = DIMS;
    if let Some(dir) = std::env::var_os("LIAM_EVAL_CACHE_DIR") {
        config.embedder.cache_dir = dir.into_string().expect("cache dir is UTF-8");
    }
    crate::models::build_embedder(&config).expect("load the embedder")
}

/// Measures with the named embedder provider, prints the table and applies the
/// floor.
async fn run(provider: &str) -> Result<(), String> {
    let embedder = build_embedder(provider);
    let results = measure(embedder.as_ref(), &scenario()).await;
    println!("{}", render(&results));
    check_floor(&results)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn outcome(rank_at_k: usize, full_rank: usize, ndcg: f64) -> Outcome {
        Outcome {
            rank_at_k,
            full_rank,
            ndcg,
        }
    }

    #[test]
    fn the_store_holds_every_case_with_its_distractors_and_filler() {
        // Arrange and Act
        let scn = scenario();
        let directions: HashSet<&str> = scn.questions.iter().map(|q| direction(&q.id)).collect();
        let unique: HashSet<&str> = scn.memories.iter().map(String::as_str).collect();

        // Assert
        assert_eq!(scn.questions.len(), 48);
        assert_eq!(directions.len(), 6);
        assert_eq!(scn.memories.len(), 444);
        assert_eq!(unique.len(), scn.memories.len());
        assert!(scn.questions.iter().all(|q| q.gold % 4 == 0));
    }

    #[test]
    fn rank_of_is_one_based_and_falls_back_when_absent() {
        // Arrange
        let order = [4, 7, 2];

        // Act and Assert
        assert_eq!(rank_of(&order, 4, 9), 1);
        assert_eq!(rank_of(&order, 2, 9), 3);
        assert_eq!(rank_of(&order, 5, 9), 9);
    }

    #[test]
    fn summarize_counts_hits_at_each_cut_and_averages_the_rest() {
        // Arrange
        let (a, b, c) = (outcome(1, 1, 1.0), outcome(3, 3, 0.5), outcome(9, 12, 0.0));

        // Act
        let s = summarize(&[&a, &b, &c]);

        // Assert
        assert_eq!(s.n, 3);
        assert!((s.hit1 - 1.0 / 3.0).abs() < 1e-9);
        assert!((s.hit3 - 2.0 / 3.0).abs() < 1e-9);
        assert!((s.hit8 - 2.0 / 3.0).abs() < 1e-9);
        assert!((s.mrr - (1.0 + 1.0 / 3.0 + 1.0 / 12.0) / 3.0).abs() < 1e-9);
        assert!((s.ndcg - 0.5).abs() < 1e-9);
    }

    #[test]
    fn render_prints_one_row_per_direction_and_a_total() {
        // Arrange
        let results = vec![
            ("enpt01".to_string(), outcome(1, 1, 1.0)),
            ("esen01".to_string(), outcome(9, 9, 0.0)),
        ];

        // Act
        let table = render(&results);

        // Assert
        assert!(table.contains("| enpt | 1 | 1.000 |"), "{table}");
        assert!(table.contains("| esen | 1 | 0.000 |"), "{table}");
        assert!(table.contains("| total | 2 | 0.500 |"), "{table}");
    }

    #[tokio::test]
    async fn a_mock_embedder_run_prints_the_table_and_reports_the_floor() {
        // Arrange and Act
        let outcome = run(crate::models::MOCK_PROVIDER).await;

        // Assert
        // The mock vectors carry no meaning, so only the floor verdict is checked.
        assert!(outcome.is_err_and(|m| m.contains("fell below the floor")));
    }

    #[test]
    fn the_floor_check_passes_at_the_floor_and_fails_below_it() {
        // Arrange
        let with_hits = |hits: usize| -> Vec<(String, Outcome)> {
            (0..48)
                .map(|i| {
                    (
                        format!("enpt{i:02}"),
                        outcome(if i < hits { 1 } else { 9 }, 9, 0.0),
                    )
                })
                .collect()
        };

        // Act and Assert
        assert!(check_floor(&with_hits(44)).is_ok());
        let err = check_floor(&with_hits(43)).unwrap_err();
        assert!(err.contains("fell below the floor"), "{err}");
    }

    /// Needs the arctic weights, about 311 MB on the first run; set
    /// `LIAM_EVAL_CACHE_DIR` to keep them out of `embedder.cache_dir`.
    #[tokio::test]
    #[ignore = "downloads embedder weights; see the module doc for the run command"]
    async fn cross_language_recall_meets_the_baseline() {
        // Act
        let outcome = run(crate::models::LOCAL_PROVIDER).await;

        // Assert
        assert!(outcome.is_ok(), "{outcome:?}");
    }
}
