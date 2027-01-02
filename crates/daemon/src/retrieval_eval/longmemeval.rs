// SPDX-License-Identifier: Apache-2.0
//! LongMemEval retrieval benchmark: each question gets its own store with one
//! node per non-empty chat turn, and nDCG@10 is measured over the turns the
//! dataset marks as holding the answer.
//!
//! Every question is scored on two corpora, all turns and user turns only.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::LazyLock;

use anyhow::{bail, Context as _};
use liam_model::{Embedder, TextKind};
use liam_store::{DefaultGraph, FixedClock, GraphConfig, Millis, NewNode, Query};
use rand_chacha::rand_core::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use serde::{Deserialize, Serialize};
use serde_json::value::RawValue;

use super::{ndcg_at_10, HEADLINE_K};
use crate::recall::{candidate_pool, lexical_text};

mod bootstrap;
mod real_run;

use bootstrap::{paired_bootstrap, Interval};

/// Ids of questions the dataset built to have no answer in the history.
const ABSTENTION_MARKER: &str = "_abs";
const USER_ROLE: &str = "user";
/// Nodes carry no label: a label would add a word to the text being ranked.
const TURN_LABEL: &str = "";
const TURN_KIND: &str = "turn";
/// Vector width of a store that is only searched by keyword.
const KEYWORD_ONLY_DIMS: usize = 8;
const IN_MEMORY: &str = ":memory:";

/// One instant for every turn, so that age never decides the order.
static TURN_CLOCK: LazyLock<FixedClock> =
    LazyLock::new(|| FixedClock::new(Millis(1_700_000_000_000)));

#[derive(Debug, Deserialize)]
pub(super) struct Turn {
    pub role: String,
    pub content: String,
    #[serde(default)]
    pub has_answer: bool,
}

#[derive(Debug, Deserialize)]
pub(super) struct Question {
    pub question_id: String,
    pub question_type: String,
    pub question: String,
    pub haystack_sessions: Vec<Vec<Turn>>,
}

#[derive(Deserialize)]
struct QuestionId {
    question_id: Option<String>,
}

/// The nDCG@10 of one question. `user_turns` is `None` when no user turn holds
/// the answer.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub(super) struct QuestionScore {
    pub question_id: String,
    #[serde(with = "exact_f64")]
    pub all_turns: f64,
    #[serde(with = "exact_f64::option")]
    pub user_turns: Option<f64>,
}

/// Scores are written as text: serde_json without `float_roundtrip` can read a
/// number back one bit off, and `f64` formatting is the shortest exact form.
mod exact_f64 {
    use serde::{de::Error, Deserialize, Deserializer, Serializer};

    pub fn serialize<S: Serializer>(value: &f64, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.collect_str(value)
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(deserializer: D) -> Result<f64, D::Error> {
        String::deserialize(deserializer)?
            .parse()
            .map_err(D::Error::custom)
    }

    pub mod option {
        use super::*;

        pub fn serialize<S: Serializer>(
            value: &Option<f64>,
            serializer: S,
        ) -> Result<S::Ok, S::Error> {
            match value {
                Some(value) => super::serialize(value, serializer),
                None => serializer.serialize_none(),
            }
        }

        pub fn deserialize<'de, D: Deserializer<'de>>(
            deserializer: D,
        ) -> Result<Option<f64>, D::Error> {
            Option::<String>::deserialize(deserializer)?
                .map(|text| text.parse().map_err(D::Error::custom))
                .transpose()
        }
    }
}

#[derive(Debug)]
pub(super) struct Scored {
    pub scores: Vec<QuestionScore>,
    /// Questions left out for being an abstention or having no marked turn.
    pub skipped: usize,
}

/// Reads the dataset, naming the question in the error when one is malformed.
pub(super) fn parse(json: &str) -> anyhow::Result<Vec<Question>> {
    let raw: Vec<Box<RawValue>> =
        serde_json::from_str(json).context("dataset is not a JSON array of questions")?;
    raw.iter()
        .enumerate()
        .map(|(position, item)| {
            serde_json::from_str::<Question>(item.get()).map_err(|error| {
                let id = serde_json::from_str::<QuestionId>(item.get())
                    .ok()
                    .and_then(|found| found.question_id)
                    .unwrap_or_else(|| format!("at position {position}"));
                anyhow::anyhow!("question {id} is malformed: {error}")
            })
        })
        .collect()
}

/// A turn that takes part in the corpus: the empty ones are dropped.
struct FlatTurn<'a> {
    /// Position among the question's non-empty turns, the same in both corpora.
    index: usize,
    role: &'a str,
    text: &'a str,
    has_answer: bool,
}

fn flat_turns(question: &Question) -> Vec<FlatTurn<'_>> {
    question
        .haystack_sessions
        .iter()
        .flatten()
        .filter(|turn| !turn.content.trim().is_empty())
        .enumerate()
        .map(|(index, turn)| FlatTurn {
            index,
            role: &turn.role,
            text: &turn.content,
            has_answer: turn.has_answer,
        })
        .collect()
}

fn is_eligible(question: &Question) -> bool {
    !question.question_id.contains(ABSTENTION_MARKER)
        && flat_turns(question).iter().any(|turn| turn.has_answer)
}

/// The questions that can be scored, and how many were left out.
pub(super) fn filter<'a>(
    questions: impl IntoIterator<Item = &'a Question>,
) -> (Vec<&'a Question>, usize) {
    let (kept, skipped): (Vec<_>, Vec<_>) = questions.into_iter().partition(|q| is_eligible(q));
    (kept, skipped.len())
}

fn shuffle<T>(items: &mut [T], rng: &mut ChaCha8Rng) {
    for i in 0..items.len() {
        let j = i + (rng.next_u64() % (items.len() - i) as u64) as usize;
        items.swap(i, j);
    }
}

/// `size` questions spread evenly over the question types, the same ones for
/// the same seed. Every type is present when `size` allows it.
pub(super) fn sample<'a>(
    questions: &[&'a Question],
    size: usize,
    seed: u64,
) -> anyhow::Result<Vec<&'a Question>> {
    if size == 0 {
        bail!("the sample size must be at least 1");
    }
    if size >= questions.len() {
        return Ok(questions.to_vec());
    }
    let mut by_type: BTreeMap<&str, Vec<usize>> = BTreeMap::new();
    for (index, question) in questions.iter().enumerate() {
        by_type
            .entry(question.question_type.as_str())
            .or_default()
            .push(index);
    }
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mut pools: Vec<Vec<usize>> = by_type.into_values().collect();
    for pool in &mut pools {
        shuffle(pool, &mut rng);
    }
    let mut picked: Vec<usize> = Vec::with_capacity(size);
    let mut round = 0;
    while picked.len() < size {
        for pool in &pools {
            if picked.len() < size {
                picked.extend(pool.get(round).copied());
            }
        }
        round += 1;
    }
    picked.sort_unstable();
    Ok(picked.into_iter().map(|index| questions[index]).collect())
}

/// The query the store gets: the keyword arm reads the reduced text and the
/// vector arm the embedding of the raw question, as in production recall.
fn build_query(question: &str, vector: Option<Vec<f32>>) -> Query {
    let query = Query::text(lexical_text(question)).with_k(candidate_pool(HEADLINE_K));
    match vector {
        Some(vector) => query.with_embedding(vector),
        None => query,
    }
}

/// One turn as the store returned it.
struct Ranked {
    turn: usize,
    vector_rank: Option<usize>,
}

/// Fills a fresh store with `turns` and runs `query`, hits in the order the
/// store returns them. The store is dropped before this returns.
async fn search(
    turns: &[&FlatTurn<'_>],
    vectors: Option<&[Vec<f32>]>,
    dims: usize,
    query: &Query,
) -> anyhow::Result<Vec<Ranked>> {
    let store =
        DefaultGraph::open_with_clock(IN_MEMORY, GraphConfig::new(dims), &*TURN_CLOCK).await?;
    let nodes = turns
        .iter()
        .map(|turn| {
            let node = NewNode::now(TURN_KIND, TURN_LABEL, turn.text);
            match vectors {
                Some(all) => node.with_embedding(all[turn.index].clone()),
                None => node,
            }
        })
        .collect();
    let episode = store.ingest_episode(nodes, Vec::new()).await?;
    let turn_of: HashMap<&str, usize> = episode
        .node_ids
        .iter()
        .zip(turns)
        .map(|(id, turn)| (id.as_str(), turn.index))
        .collect();
    let hits = store.query_explained(query).await?;
    Ok(hits
        .iter()
        .map(|explained| Ranked {
            turn: turn_of[explained.hit.id.as_str()],
            vector_rank: explained.vector_rank,
        })
        .collect())
}

async fn ndcg_over(
    turns: &[&FlatTurn<'_>],
    vectors: Option<&[Vec<f32>]>,
    dims: usize,
    query: &Query,
) -> anyhow::Result<f64> {
    let ranked = search(turns, vectors, dims, query).await?;
    let retrieved: Vec<String> = ranked.iter().map(|r| r.turn.to_string()).collect();
    let relevant: Vec<String> = turns
        .iter()
        .filter(|turn| turn.has_answer)
        .map(|turn| turn.index.to_string())
        .collect();
    let relevant: HashSet<&str> = relevant.iter().map(String::as_str).collect();
    Ok(ndcg_at_10(&retrieved, &relevant))
}

async fn score_question(
    question: &Question,
    embedder: Option<&dyn Embedder>,
) -> anyhow::Result<QuestionScore> {
    let turns = flat_turns(question);
    let (vectors, query_vector, dims) = match embedder {
        Some(embedder) => {
            let texts: Vec<String> = turns.iter().map(|turn| turn.text.to_string()).collect();
            let vectors = embedder.embed_batch(&texts, TextKind::Document).await?;
            let query = embedder.embed(&question.question, TextKind::Query).await?;
            (Some(vectors), Some(query), embedder.dims())
        }
        None => (None, None, KEYWORD_ONLY_DIMS),
    };
    let query = build_query(&question.question, query_vector);
    let vectors = vectors.as_deref();

    let all: Vec<&FlatTurn> = turns.iter().collect();
    let all_turns = ndcg_over(&all, vectors, dims, &query).await?;

    let users: Vec<&FlatTurn> = turns.iter().filter(|t| t.role == USER_ROLE).collect();
    let user_turns = if users.iter().any(|turn| turn.has_answer) {
        Some(ndcg_over(&users, vectors, dims, &query).await?)
    } else {
        None
    };
    Ok(QuestionScore {
        question_id: question.question_id.clone(),
        all_turns,
        user_turns,
    })
}

/// Scores every eligible question on both corpora. Each turn is embedded once
/// and its vector is used by both. Without an embedder only the keyword arm runs.
pub(super) async fn score<'a>(
    questions: impl IntoIterator<Item = &'a Question>,
    embedder: Option<&dyn Embedder>,
) -> anyhow::Result<Scored> {
    let (eligible, skipped) = filter(questions);
    let mut scores = Vec::with_capacity(eligible.len());
    for question in eligible {
        let score = score_question(question, embedder)
            .await
            .with_context(|| format!("scoring question {}", question.question_id))?;
        scores.push(score);
    }
    Ok(Scored { scores, skipped })
}

/// How a run retrieves: by keyword or by vector.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub(super) enum Mode {
    Keyword,
    Vector,
}

/// The questions a run was limited to. A run over every question has none.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub(super) struct SampleSpec {
    pub size: usize,
    pub seed: u64,
}

/// What a run writes, so that a later run can be compared against it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub(super) struct ResultsFile {
    pub mode: Mode,
    pub sample: Option<SampleSpec>,
    pub dataset_sha256: String,
    pub skipped: usize,
    pub questions: Vec<QuestionScore>,
}

impl ResultsFile {
    pub(super) fn to_json(&self) -> anyhow::Result<String> {
        serde_json::to_string_pretty(self).context("writing the results file")
    }

    pub(super) fn from_json(json: &str) -> anyhow::Result<Self> {
        serde_json::from_str(json).context("reading the results file")
    }
}

/// The change from a baseline run to a new one. A corpus no question was
/// scored on has no interval.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct Comparison {
    pub all_turns: Option<Interval>,
    pub user_turns: Option<Interval>,
}

/// Pairs the two runs by question id and bootstraps the change in each corpus.
/// Refuses runs that are not comparable, naming the field that differs.
pub(super) fn compare(
    baseline: &ResultsFile,
    new: &ResultsFile,
    seed: u64,
) -> anyhow::Result<Comparison> {
    if baseline.mode != new.mode {
        bail!(
            "the runs differ in mode: the baseline is {:?} and the new run is {:?}",
            baseline.mode,
            new.mode
        );
    }
    if baseline.dataset_sha256 != new.dataset_sha256 {
        bail!(
            "the runs differ in dataset_sha256: the baseline has {} and the new run has {}",
            baseline.dataset_sha256,
            new.dataset_sha256
        );
    }
    let baseline_scores = by_id(baseline)?;
    let new_scores = by_id(new)?;
    let only_baseline = missing_from(&baseline_scores, &new_scores);
    let only_new = missing_from(&new_scores, &baseline_scores);
    if !only_baseline.is_empty() || !only_new.is_empty() {
        bail!(
            "the runs differ in question_id: only in the baseline {only_baseline:?}, only in the new run {only_new:?}"
        );
    }
    let (mut all_before, mut all_after) = (Vec::new(), Vec::new());
    let (mut user_before, mut user_after) = (Vec::new(), Vec::new());
    for (id, before) in &baseline_scores {
        let after = new_scores[id];
        all_before.push(before.all_turns);
        all_after.push(after.all_turns);
        match (before.user_turns, after.user_turns) {
            (Some(b), Some(a)) => {
                user_before.push(b);
                user_after.push(a);
            }
            (None, None) => {}
            _ => {
                bail!("the runs differ in user_turns for question_id {id}: only one has the score")
            }
        }
    }
    Ok(Comparison {
        all_turns: paired_bootstrap(&all_before, &all_after, seed),
        user_turns: paired_bootstrap(&user_before, &user_after, seed),
    })
}

type ScoresById<'a> = BTreeMap<&'a str, &'a QuestionScore>;

/// The ids in `scores` that `other` lacks.
fn missing_from<'a>(scores: &ScoresById<'a>, other: &ScoresById<'a>) -> Vec<&'a str> {
    scores
        .keys()
        .filter(|id| !other.contains_key(*id))
        .copied()
        .collect()
}

/// The scores keyed by question id, so that file order does not matter.
fn by_id(run: &ResultsFile) -> anyhow::Result<ScoresById<'_>> {
    let mut scores = BTreeMap::new();
    for score in &run.questions {
        if scores.insert(score.question_id.as_str(), score).is_some() {
            bail!("question_id {} appears twice in one run", score.question_id);
        }
    }
    Ok(scores)
}

#[cfg(test)]
mod tests {
    use std::sync::Mutex;

    use async_trait::async_trait;
    use liam_model::MockEmbedder;

    use super::*;

    const FIXTURE: &str = include_str!("longmemeval/fixture.json");

    fn fixture() -> Vec<Question> {
        parse(FIXTURE).expect("fixture parses")
    }

    fn named<'a>(questions: &'a [Question], id: &str) -> &'a Question {
        questions
            .iter()
            .find(|q| q.question_id == id)
            .expect("fixture question")
    }

    fn typed(id: &str, question_type: &str) -> Question {
        Question {
            question_id: id.into(),
            question_type: question_type.into(),
            question: "q".into(),
            haystack_sessions: Vec::new(),
        }
    }

    fn user_turn(content: &str, has_answer: bool) -> Turn {
        Turn {
            role: USER_ROLE.into(),
            content: content.into(),
            has_answer,
        }
    }

    /// Records every text it embeds, then answers like `MockEmbedder`.
    struct Recording {
        inner: MockEmbedder,
        seen: Mutex<Vec<(String, TextKind)>>,
    }

    impl Recording {
        fn new(dims: usize) -> Self {
            Self {
                inner: MockEmbedder::new(dims),
                seen: Mutex::new(Vec::new()),
            }
        }

        fn texts(&self, kind: TextKind) -> Vec<String> {
            let seen = self.seen.lock().unwrap();
            seen.iter()
                .filter(|(_, k)| *k == kind)
                .map(|(text, _)| text.clone())
                .collect()
        }
    }

    #[async_trait]
    impl Embedder for Recording {
        fn dims(&self) -> usize {
            self.inner.dims()
        }
        async fn embed(&self, text: &str, kind: TextKind) -> liam_model::Result<Vec<f32>> {
            self.seen.lock().unwrap().push((text.to_string(), kind));
            self.inner.embed(text, kind).await
        }
    }

    #[tokio::test]
    async fn a_best_match_scores_one_and_a_second_place_match_scores_by_rank() {
        // Arrange
        let questions = fixture();
        let picked = [named(&questions, "q-first"), named(&questions, "q-second")];

        // Act
        let scored = score(picked, None).await.expect("score");

        // Assert
        let all: Vec<f64> = scored.scores.iter().map(|s| s.all_turns).collect();
        let rank_two = 1.0 / 3f64.log2();
        assert!((all[0] - 1.0).abs() < 1e-9, "answer first: {}", all[0]);
        assert!(
            (all[1] - rank_two).abs() < 1e-9,
            "answer second: {}",
            all[1]
        );
    }

    #[tokio::test]
    async fn abstention_and_unmarked_questions_are_skipped_and_counted() {
        // Arrange
        let questions = fixture();
        let picked = [
            named(&questions, "q-abstain_abs"),
            named(&questions, "q-unmarked"),
        ];

        // Act
        let scored = score(picked, None).await.expect("score");

        // Assert
        assert!(scored.scores.is_empty());
        assert_eq!(scored.skipped, 2);
    }

    #[tokio::test]
    async fn an_assistant_only_answer_is_scored_for_all_turns_but_not_user_turns() {
        // Arrange
        let questions = fixture();
        let picked = [named(&questions, "q-assistant-only")];

        // Act
        let scored = score(picked, None).await.expect("score");

        // Assert
        assert_eq!(scored.skipped, 0);
        assert!((scored.scores[0].all_turns - 1.0).abs() < 1e-9);
        assert_eq!(scored.scores[0].user_turns, None);
    }

    #[tokio::test]
    async fn a_user_answer_is_scored_on_both_corpora() {
        // Arrange
        let questions = fixture();
        let picked = [named(&questions, "q-first")];

        // Act
        let scored = score(picked, None).await.expect("score");

        // Assert
        let user = scored.scores[0].user_turns.expect("user corpus scored");
        assert!((user - 1.0).abs() < 1e-9);
    }

    #[test]
    fn a_sample_is_repeatable_and_holds_every_type_when_it_can() {
        // Arrange
        let types = ["a", "b", "c"];
        let questions: Vec<Question> = (0..30)
            .map(|i| typed(&format!("q{i}"), types[i % types.len()]))
            .collect();
        let refs: Vec<&Question> = questions.iter().collect();

        // Act
        let first = sample(&refs, 3, 7).expect("sample");
        let second = sample(&refs, 3, 7).expect("sample");

        // Assert
        let ids = |picked: &[&Question]| -> Vec<String> {
            picked.iter().map(|q| q.question_id.clone()).collect()
        };
        assert_eq!(ids(&first), ids(&second));
        let held: HashSet<&str> = first.iter().map(|q| q.question_type.as_str()).collect();
        assert_eq!(held, HashSet::from(types));
    }

    #[test]
    fn a_sample_gives_each_type_an_even_share() {
        // Arrange
        let types = ["a", "b"];
        let questions: Vec<Question> = (0..20)
            .map(|i| typed(&format!("q{i}"), types[i % types.len()]))
            .collect();
        let refs: Vec<&Question> = questions.iter().collect();

        // Act
        let picked = sample(&refs, 6, 1).expect("sample");

        // Assert
        let of_a = picked.iter().filter(|q| q.question_type == "a").count();
        assert_eq!(of_a, 3);
        assert_eq!(picked.len(), 6);
    }

    #[test]
    fn a_zero_sample_fails_and_an_oversized_one_takes_every_question_once() {
        // Arrange
        let questions: Vec<Question> = (0..4).map(|i| typed(&format!("q{i}"), "a")).collect();
        let refs: Vec<&Question> = questions.iter().collect();

        // Act
        let zero = sample(&refs, 0, 1);
        let large = sample(&refs, 100, 1).expect("sample");

        // Assert
        let message = zero.expect_err("zero size").to_string();
        assert!(message.contains("at least 1"), "message: {message}");
        assert_eq!(large.len(), 4);
    }

    #[test]
    fn a_malformed_question_is_named_in_the_error() {
        // Arrange
        let json = r#"[{"question_id": "q-broken", "question_type": "t", "question": 5,
            "haystack_sessions": []}]"#;

        // Act
        let error = parse(json).expect_err("malformed");

        // Assert
        assert!(error.to_string().contains("q-broken"), "{error}");
    }

    #[test]
    fn the_keyword_arm_reads_the_reduced_question() {
        // Arrange
        let raw = "the cat the dog";

        // Act
        let query = build_query(raw, None);

        // Assert
        assert_eq!(query.text.as_deref(), Some("the cat dog"));
        assert_eq!(query.k, candidate_pool(HEADLINE_K));
    }

    #[tokio::test]
    async fn the_embedder_gets_the_raw_question_and_each_turn_once_for_both_corpora() {
        // Arrange
        let mut question = typed("q-repeat", "a");
        question.question = "echo echo".into();
        question.haystack_sessions = vec![vec![
            user_turn("echo one", true),
            Turn {
                role: "assistant".into(),
                content: "two".into(),
                has_answer: false,
            },
            user_turn("   ", false),
        ]];
        let embedder = Recording::new(4);

        // Act
        let scored = score([&question], Some(&embedder)).await.expect("score");

        // Assert
        assert_eq!(scored.scores.len(), 1);
        assert_eq!(embedder.texts(TextKind::Query), vec!["echo echo"]);
        assert_eq!(embedder.texts(TextKind::Document), vec!["echo one", "two"]);
    }

    /// With two dimensions `MockEmbedder` maps a two letter text to
    /// (first byte, second byte). The query "ab" is (97, 98), at 45.295 degrees.
    /// "ab" is 0 degrees away, "zz" (122, 122) is 0.295, "ba" (98, 97) is 0.59,
    /// and "a" (97, 0) is 45.
    #[tokio::test]
    async fn the_vector_order_follows_the_mock_vectors() {
        // Arrange
        let mut question = typed("q-vector", "a");
        question.question = "ab".into();
        question.haystack_sessions = vec![vec![
            user_turn("a", false),
            user_turn("ba", false),
            user_turn("zz", false),
            user_turn("ab", true),
        ]];
        let embedder = MockEmbedder::new(2);
        let turns = flat_turns(&question);
        let refs: Vec<&FlatTurn> = turns.iter().collect();
        let texts: Vec<String> = turns.iter().map(|t| t.text.to_string()).collect();
        let vectors = embedder
            .embed_batch(&texts, TextKind::Document)
            .await
            .expect("vectors");
        let query_vector = embedder
            .embed("ab", TextKind::Query)
            .await
            .expect("query vector");
        let query = build_query("ab", Some(query_vector));

        // Act
        let mut ranked = search(&refs, Some(&vectors), 2, &query)
            .await
            .expect("search");

        // Assert
        ranked.retain(|r| r.vector_rank.is_some());
        ranked.sort_by_key(|r| r.vector_rank);
        let order: Vec<usize> = ranked.iter().map(|r| r.turn).collect();
        assert_eq!(order, vec![3, 2, 1, 0]);
    }

    fn question_score(id: &str, all_turns: f64, user_turns: Option<f64>) -> QuestionScore {
        QuestionScore {
            question_id: id.into(),
            all_turns,
            user_turns,
        }
    }

    fn results(mode: Mode, questions: Vec<QuestionScore>) -> ResultsFile {
        ResultsFile {
            mode,
            sample: None,
            dataset_sha256: "abc123".into(),
            skipped: 30,
            questions,
        }
    }

    #[test]
    fn a_results_file_read_back_equals_what_was_written() {
        // Arrange
        let one_over_log2_3 = 1.0 / 3.0_f64.log2();
        let awkward: Vec<QuestionScore> = (1..=2000)
            .map(|i| {
                let x = f64::from(i);
                question_score(
                    &format!("q{i}"),
                    1.0 / (x + 1.0).log2(),
                    Some(x.sqrt() / 97.0),
                )
            })
            .chain([
                question_score("log", one_over_log2_3, None),
                question_score("zero", 0.0, Some(0.0)),
                question_score("one", 1.0, Some(1.0)),
            ])
            .collect();
        let mut written = results(Mode::Vector, awkward);
        written.sample = Some(SampleSpec { size: 60, seed: 7 });

        // Act
        let json = written.to_json().unwrap();
        let read = ResultsFile::from_json(&json).unwrap();

        // Assert
        assert_eq!(read, written);
    }

    const COMPARE_SEED: u64 = 3;

    #[test]
    fn runs_in_different_modes_are_refused() {
        // Arrange
        let scores = vec![question_score("a", 0.5, None)];
        let baseline = results(Mode::Keyword, scores.clone());
        let new = results(Mode::Vector, scores);

        // Act
        let error = compare(&baseline, &new, COMPARE_SEED).unwrap_err();

        // Assert
        assert!(error.to_string().contains("mode"), "{error}");
    }

    #[test]
    fn runs_over_different_datasets_are_refused() {
        // Arrange
        let scores = vec![question_score("a", 0.5, None)];
        let baseline = results(Mode::Keyword, scores.clone());
        let mut new = results(Mode::Keyword, scores);
        new.dataset_sha256 = "def456".into();

        // Act
        let error = compare(&baseline, &new, COMPARE_SEED).unwrap_err();

        // Assert
        assert!(error.to_string().contains("dataset_sha256"), "{error}");
    }

    #[test]
    fn runs_over_different_questions_are_refused_and_name_the_ids() {
        // Arrange
        let baseline = results(
            Mode::Keyword,
            vec![
                question_score("a", 0.5, None),
                question_score("only_old", 0.5, None),
            ],
        );
        let new = results(
            Mode::Keyword,
            vec![
                question_score("a", 0.5, None),
                question_score("only_new", 0.5, None),
            ],
        );

        // Act
        let error = compare(&baseline, &new, COMPARE_SEED)
            .unwrap_err()
            .to_string();

        // Assert
        assert!(error.contains("question_id"), "{error}");
        assert!(
            error.contains("only_old") && error.contains("only_new"),
            "{error}"
        );
    }

    #[test]
    fn a_user_score_in_only_one_run_is_refused_and_names_the_question() {
        // Arrange
        let baseline = results(
            Mode::Keyword,
            vec![question_score("q_user", 0.5, Some(0.4))],
        );
        let new = results(Mode::Keyword, vec![question_score("q_user", 0.5, None)]);

        // Act
        let error = compare(&baseline, &new, COMPARE_SEED)
            .unwrap_err()
            .to_string();

        // Assert
        assert!(error.contains("user_turns"), "{error}");
        assert!(error.contains("q_user"), "{error}");
    }

    #[test]
    fn runs_are_paired_by_question_id_whatever_the_file_order() {
        // Arrange
        let baseline = results(
            Mode::Keyword,
            vec![
                question_score("q1", 0.2, Some(0.1)),
                question_score("q2", 0.4, None),
                question_score("q3", 0.6, Some(0.5)),
            ],
        );
        let new = results(
            Mode::Keyword,
            vec![
                question_score("q3", 0.7, Some(0.6)),
                question_score("q1", 0.3, Some(0.2)),
                question_score("q2", 0.5, None),
            ],
        );

        // Act
        let comparison = compare(&baseline, &new, COMPARE_SEED).unwrap();

        // Assert
        let all = comparison.all_turns.unwrap();
        let user = comparison.user_turns.unwrap();
        assert!(
            (all.mean - 0.1).abs() < 1e-9 && (all.low - 0.1).abs() < 1e-9,
            "{all:?}"
        );
        assert!(
            (user.mean - 0.1).abs() < 1e-9 && (user.high - 0.1).abs() < 1e-9,
            "{user:?}"
        );
    }

    #[test]
    fn a_corpus_with_no_scored_question_has_no_interval() {
        // Arrange
        let baseline = results(Mode::Keyword, vec![question_score("q1", 0.2, None)]);
        let new = results(Mode::Keyword, vec![question_score("q1", 0.4, None)]);

        // Act
        let comparison = compare(&baseline, &new, COMPARE_SEED).unwrap();

        // Assert
        assert_eq!(comparison.user_turns, None);
        assert!((comparison.all_turns.unwrap().mean - 0.2).abs() < 1e-9);
    }

    #[test]
    fn equal_runs_have_a_zero_change() {
        // Arrange
        let run = results(
            Mode::Vector,
            vec![
                question_score("q1", 0.2, Some(0.1)),
                question_score("q2", 0.9, Some(0.3)),
            ],
        );
        let zero = Interval {
            mean: 0.0,
            low: 0.0,
            high: 0.0,
        };

        // Act
        let comparison = compare(&run, &run.clone(), COMPARE_SEED).unwrap();

        // Assert
        assert_eq!(comparison.all_turns, Some(zero));
        assert_eq!(comparison.user_turns, Some(zero));
    }

    #[test]
    fn a_question_id_repeated_in_one_run_is_refused() {
        // Arrange
        let twice = vec![
            question_score("q_twice", 0.2, None),
            question_score("q_twice", 0.3, None),
        ];
        let baseline = results(Mode::Keyword, twice.clone());
        let new = results(Mode::Keyword, twice);

        // Act
        let error = compare(&baseline, &new, COMPARE_SEED)
            .unwrap_err()
            .to_string();

        // Assert
        assert!(error.contains("question_id q_twice"), "{error}");
    }
}
