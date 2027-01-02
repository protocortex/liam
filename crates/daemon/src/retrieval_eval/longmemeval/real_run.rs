// SPDX-License-Identifier: Apache-2.0
//! The two real runs over the LongMemEval dataset, both `#[ignore]`d: they
//! need the dataset file, and the vector run also needs the embedder weights.
//!
//! Run with `LIAM_LONGMEMEVAL_PATH=<file> cargo test --release -p liam-daemon
//! --lib -- --ignored --exact --nocapture
//! retrieval_eval::longmemeval::real_run::keyword_run` (or `vector_run`).
//! `scripts/fetch-longmemeval.sh` downloads the file. The other variables are
//! `LIAM_LONGMEMEVAL_QUESTIONS` (sample size), `LIAM_LONGMEMEVAL_SEED`,
//! `LIAM_LONGMEMEVAL_BASELINE` (an earlier results file to compare with) and
//! `LIAM_LONGMEMEVAL_OUT` (where to write the results file).

use std::io::Read;
use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{bail, Context as _};
use liam_model::Embedder;
use sha2::{Digest, Sha256};

use super::{
    compare, filter, parse, sample, score, Mode, Question, QuestionScore, ResultsFile, SampleSpec,
};

const PATH_VAR: &str = "LIAM_LONGMEMEVAL_PATH";
const QUESTIONS_VAR: &str = "LIAM_LONGMEMEVAL_QUESTIONS";
const SEED_VAR: &str = "LIAM_LONGMEMEVAL_SEED";
const BASELINE_VAR: &str = "LIAM_LONGMEMEVAL_BASELINE";
const OUT_VAR: &str = "LIAM_LONGMEMEVAL_OUT";

/// The sample seed when `LIAM_LONGMEMEVAL_SEED` is unset.
const DEFAULT_SAMPLE_SEED: u64 = 1;
/// The vector run embeds about 490 turns per question, so it samples by default.
const DEFAULT_VECTOR_QUESTIONS: usize = 60;
/// Seed of the bootstrap that compares a run with its baseline.
const BOOTSTRAP_SEED: u64 = 7;
/// Questions scored between two progress lines.
const PROGRESS_EVERY: usize = 25;
/// Under the workspace target folder, which git ignores.
const DEFAULT_OUT_DIR: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../target");

/// Parsed run variables.
#[derive(Debug, PartialEq)]
struct Settings {
    dataset: PathBuf,
    /// The sample size, or `None` to score every question.
    questions: Option<usize>,
    seed: u64,
    baseline: Option<PathBuf>,
    out: PathBuf,
}

/// The raw variable values. `None` and an empty string both mean unset, so a
/// workflow can pass an empty expression.
#[derive(Default)]
struct Values<'a> {
    path: Option<&'a str>,
    questions: Option<&'a str>,
    seed: Option<&'a str>,
    baseline: Option<&'a str>,
    out: Option<&'a str>,
}

fn set(value: Option<&str>) -> Option<&str> {
    value.filter(|text| !text.is_empty())
}

fn number<T: std::str::FromStr>(name: &str, value: Option<&str>) -> anyhow::Result<Option<T>> {
    set(value)
        .map(|text| {
            text.parse()
                .map_err(|_| anyhow::anyhow!("{name} must be a whole number, got {text:?}"))
        })
        .transpose()
}

impl Settings {
    fn from_values(mode: Mode, values: &Values<'_>) -> anyhow::Result<Self> {
        let Some(dataset) = set(values.path) else {
            bail!(
                "{PATH_VAR} is not set: point it at longmemeval_s_cleaned.json, \
                 which scripts/fetch-longmemeval.sh downloads"
            );
        };
        let questions = match number::<usize>(QUESTIONS_VAR, values.questions)? {
            Some(0) => bail!("{QUESTIONS_VAR} must be at least 1"),
            Some(size) => Some(size),
            None => match mode {
                Mode::Keyword => None,
                Mode::Vector => Some(DEFAULT_VECTOR_QUESTIONS),
            },
        };
        let default_out = Path::new(DEFAULT_OUT_DIR).join(match mode {
            Mode::Keyword => "longmemeval-keyword.json",
            Mode::Vector => "longmemeval-vector.json",
        });
        Ok(Self {
            dataset: dataset.into(),
            questions,
            seed: number(SEED_VAR, values.seed)?.unwrap_or(DEFAULT_SAMPLE_SEED),
            baseline: set(values.baseline).map(PathBuf::from),
            out: set(values.out).map_or(default_out, PathBuf::from),
        })
    }

    fn from_env(mode: Mode) -> anyhow::Result<Self> {
        let read = |name: &str| std::env::var(name).ok();
        let (path, questions, seed) = (read(PATH_VAR), read(QUESTIONS_VAR), read(SEED_VAR));
        let (baseline, out) = (read(BASELINE_VAR), read(OUT_VAR));
        Self::from_values(
            mode,
            &Values {
                path: path.as_deref(),
                questions: questions.as_deref(),
                seed: seed.as_deref(),
                baseline: baseline.as_deref(),
                out: out.as_deref(),
            },
        )
    }
}

/// Hashes everything that is read through it, so the dataset is read once.
struct HashingReader<R> {
    inner: R,
    hasher: Sha256,
}

impl<R: Read> HashingReader<R> {
    fn new(inner: R) -> Self {
        Self {
            inner,
            hasher: Sha256::new(),
        }
    }

    fn finish(self) -> String {
        self.hasher
            .finalize()
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect()
    }
}

impl<R: Read> Read for HashingReader<R> {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        let count = self.inner.read(buf)?;
        self.hasher.update(&buf[..count]);
        Ok(count)
    }
}

/// The questions in the file and its hash. The text is dropped before this returns.
fn load(path: &Path) -> anyhow::Result<(Vec<Question>, String)> {
    let file = std::fs::File::open(path)
        .with_context(|| format!("opening the dataset at {}", path.display()))?;
    let mut reader = HashingReader::new(file);
    let mut text = String::new();
    reader
        .read_to_string(&mut text)
        .with_context(|| format!("reading the dataset at {}", path.display()))?;
    let questions = parse(&text)?;
    Ok((questions, reader.finish()))
}

/// Mean nDCG@10 and the number of questions behind it, per corpus.
#[derive(Debug, PartialEq)]
struct Summary {
    all_turns: (f64, usize),
    user_turns: (f64, usize),
}

fn mean_of(values: &[f64]) -> (f64, usize) {
    let count = values.len();
    (values.iter().sum::<f64>() / count.max(1) as f64, count)
}

fn summarise(scores: &[QuestionScore]) -> Summary {
    let all: Vec<f64> = scores.iter().map(|score| score.all_turns).collect();
    let user: Vec<f64> = scores.iter().filter_map(|score| score.user_turns).collect();
    Summary {
        all_turns: mean_of(&all),
        user_turns: mean_of(&user),
    }
}

async fn run(
    mode: Mode,
    embedder: Option<&dyn Embedder>,
    settings: Settings,
) -> anyhow::Result<()> {
    let started = Instant::now();
    let (questions, dataset_sha256) = load(&settings.dataset)?;
    let (eligible, skipped) = filter(&questions);
    let chosen = match settings.questions {
        Some(size) => sample(&eligible, size, settings.seed)?,
        None => eligible.clone(),
    };
    let sample_spec = settings
        .questions
        .filter(|size| *size < eligible.len())
        .map(|size| SampleSpec {
            size,
            seed: settings.seed,
        });
    println!(
        "{mode:?} run over {} of {} scorable questions, {skipped} skipped, dataset {dataset_sha256}",
        chosen.len(),
        eligible.len(),
    );

    let mut scores = Vec::with_capacity(chosen.len());
    for batch in chosen.chunks(PROGRESS_EVERY) {
        scores.extend(score(batch.iter().copied(), embedder).await?.scores);
        println!("scored {} of {} questions", scores.len(), chosen.len());
    }

    let results = ResultsFile {
        mode,
        sample: sample_spec,
        dataset_sha256,
        skipped,
        questions: scores,
    };
    std::fs::write(&settings.out, results.to_json()?)
        .with_context(|| format!("writing the results to {}", settings.out.display()))?;
    println!("results written to {}", settings.out.display());

    let summary = summarise(&results.questions);
    println!(
        "all turns: mean nDCG@10 {:.4} over {} questions",
        summary.all_turns.0, summary.all_turns.1
    );
    println!(
        "user turns: mean nDCG@10 {:.4} over {} questions",
        summary.user_turns.0, summary.user_turns.1
    );
    println!("elapsed: {:.1} s", started.elapsed().as_secs_f64());

    if let Some(path) = &settings.baseline {
        let text = std::fs::read_to_string(path)
            .with_context(|| format!("reading the baseline at {}", path.display()))?;
        let change = compare(&ResultsFile::from_json(&text)?, &results, BOOTSTRAP_SEED)?;
        for (corpus, interval) in [
            ("all turns", change.all_turns),
            ("user turns", change.user_turns),
        ] {
            match interval {
                Some(found) => println!(
                    "{corpus}: change {:+.4}, 95% interval [{:+.4}, {:+.4}]",
                    found.mean, found.low, found.high
                ),
                None => println!("{corpus}: no question to compare"),
            }
        }
    }
    Ok(())
}

#[tokio::test]
#[ignore = "needs the LongMemEval dataset: set LIAM_LONGMEMEVAL_PATH, see the module doc"]
async fn keyword_run() {
    // Arrange
    let settings = Settings::from_env(Mode::Keyword).unwrap_or_else(|error| panic!("{error}"));

    // Act
    let outcome = run(Mode::Keyword, None, settings).await;

    // Assert
    outcome.unwrap_or_else(|error| panic!("{error:#}"));
}

#[tokio::test]
#[ignore = "needs the LongMemEval dataset and downloads embedder weights; see the module doc"]
async fn vector_run() {
    // Arrange
    let settings = Settings::from_env(Mode::Vector).unwrap_or_else(|error| panic!("{error}"));
    let mut config = crate::config::Config::default();
    config.embedder.provider = crate::models::LOCAL_PROVIDER.into();
    config.embedder.cache_dir = crate::retrieval_eval::eval_cache_dir(&config.embedder.cache_dir);
    let embedder = crate::models::build_embedder(&config).expect("load the real embedder");

    // Act
    let outcome = run(Mode::Vector, Some(embedder.as_ref()), settings).await;

    // Assert
    outcome.unwrap_or_else(|error| panic!("{error:#}"));
}

#[cfg(test)]
mod tests {
    use super::*;

    const DEFAULT_SEED: u64 = super::DEFAULT_SAMPLE_SEED;

    fn values(path: &str) -> Values<'_> {
        Values {
            path: Some(path),
            ..Values::default()
        }
    }

    #[test]
    fn an_unset_path_fails_and_names_the_variable() {
        // Arrange
        let unset = Values::default();

        // Act
        let error = Settings::from_values(Mode::Keyword, &unset).unwrap_err();

        // Assert
        assert!(
            error.to_string().contains("LIAM_LONGMEMEVAL_PATH"),
            "{error}"
        );
    }

    #[test]
    fn an_empty_value_counts_as_unset() {
        // Arrange
        let empty = Values {
            path: Some("data.json"),
            questions: Some(""),
            baseline: Some(""),
            out: Some(""),
            ..Values::default()
        };

        // Act
        let settings = Settings::from_values(Mode::Vector, &empty).unwrap();

        // Assert
        assert_eq!(settings.questions, Some(60));
        assert_eq!(settings.baseline, None);
        assert!(settings.out.ends_with("longmemeval-vector.json"));
    }

    #[test]
    fn the_keyword_run_defaults_to_every_question() {
        // Arrange
        let only_path = values("data.json");

        // Act
        let settings = Settings::from_values(Mode::Keyword, &only_path).unwrap();

        // Assert
        assert_eq!(settings.dataset, PathBuf::from("data.json"));
        assert_eq!(settings.questions, None);
        assert_eq!(settings.seed, DEFAULT_SEED);
        assert!(settings.out.ends_with("target/longmemeval-keyword.json"));
    }

    #[test]
    fn the_vector_run_defaults_to_sixty_questions() {
        // Arrange
        let only_path = values("data.json");

        // Act
        let settings = Settings::from_values(Mode::Vector, &only_path).unwrap();

        // Assert
        assert_eq!(settings.questions, Some(60));
    }

    #[test]
    fn explicit_values_replace_the_defaults() {
        // Arrange
        let given = Values {
            path: Some("data.json"),
            questions: Some("25"),
            seed: Some("9"),
            baseline: Some("old.json"),
            out: Some("new.json"),
        };

        // Act
        let settings = Settings::from_values(Mode::Vector, &given).unwrap();

        // Assert
        assert_eq!(
            settings,
            Settings {
                dataset: PathBuf::from("data.json"),
                questions: Some(25),
                seed: 9,
                baseline: Some(PathBuf::from("old.json")),
                out: PathBuf::from("new.json"),
            }
        );
    }

    #[test]
    fn a_bad_number_fails_and_names_the_variable() {
        // Arrange
        let bad_questions = Values {
            questions: Some("many"),
            ..values("data.json")
        };
        let bad_seed = Values {
            seed: Some("-1"),
            ..values("data.json")
        };
        let zero_questions = Values {
            questions: Some("0"),
            ..values("data.json")
        };

        // Act
        let questions = Settings::from_values(Mode::Keyword, &bad_questions).unwrap_err();
        let seed = Settings::from_values(Mode::Keyword, &bad_seed).unwrap_err();
        let zero = Settings::from_values(Mode::Keyword, &zero_questions).unwrap_err();

        // Assert
        assert!(questions.to_string().contains("LIAM_LONGMEMEVAL_QUESTIONS"));
        assert!(seed.to_string().contains("LIAM_LONGMEMEVAL_SEED"));
        assert!(zero.to_string().contains("LIAM_LONGMEMEVAL_QUESTIONS"));
    }

    #[test]
    fn the_reader_hashes_what_it_passes_on() {
        // Arrange
        let mut reader = HashingReader::new(&b"abc"[..]);
        let mut text = String::new();

        // Act
        reader.read_to_string(&mut text).unwrap();
        let digest = reader.finish();

        // Assert
        assert_eq!(text, "abc");
        assert_eq!(
            digest,
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
    }

    #[test]
    fn the_summary_averages_each_corpus_over_its_own_questions() {
        // Arrange
        let score = |id: &str, all_turns, user_turns| QuestionScore {
            question_id: id.into(),
            all_turns,
            user_turns,
        };
        let scores = [
            score("a", 1.0, Some(0.5)),
            score("b", 0.5, None),
            score("c", 0.0, Some(1.0)),
        ];

        // Act
        let summary = summarise(&scores);

        // Assert
        assert_eq!(
            summary,
            Summary {
                all_turns: (0.5, 3),
                user_turns: (0.75, 2),
            }
        );
    }

    #[test]
    fn an_empty_run_summarises_to_zero_questions() {
        // Act
        let summary = summarise(&[]);

        // Assert
        assert_eq!(summary.all_turns.1, 0);
        assert_eq!(summary.user_turns.1, 0);
    }

    const FIXTURE: &str = include_str!("fixture.json");
    const VECTOR_DIMS: usize = 8;
    /// Questions of the fixture that can be scored.
    const SCORABLE_QUESTIONS: usize = 3;

    fn settings_in(dir: &Path, questions: Option<usize>, baseline: Option<PathBuf>) -> Settings {
        let dataset = dir.join("dataset.json");
        std::fs::write(&dataset, FIXTURE).expect("write the dataset");
        Settings {
            dataset,
            questions,
            seed: DEFAULT_SEED,
            baseline,
            out: dir.join("results.json"),
        }
    }

    fn read_results(path: &Path) -> ResultsFile {
        let text = std::fs::read_to_string(path).expect("read the results");
        ResultsFile::from_json(&text).expect("parse the results")
    }

    #[tokio::test]
    async fn a_keyword_run_scores_every_scorable_question_and_writes_the_results() {
        // Arrange
        let dir = tempfile::tempdir().expect("scratch folder");
        let settings = settings_in(dir.path(), None, None);
        let out = settings.out.clone();

        // Act
        run(Mode::Keyword, None, settings).await.expect("the run");

        // Assert
        let results = read_results(&out);
        assert_eq!(results.mode, Mode::Keyword);
        assert_eq!(results.questions.len(), SCORABLE_QUESTIONS);
        assert_eq!(results.sample, None);
    }

    #[tokio::test]
    async fn a_run_with_a_sample_size_records_the_sample() {
        // Arrange
        let dir = tempfile::tempdir().expect("scratch folder");
        let settings = settings_in(dir.path(), Some(2), None);
        let out = settings.out.clone();

        // Act
        run(Mode::Keyword, None, settings).await.expect("the run");

        // Assert
        let results = read_results(&out);
        assert_eq!(results.questions.len(), 2);
        assert_eq!(
            results.sample,
            Some(SampleSpec {
                size: 2,
                seed: DEFAULT_SEED
            })
        );
    }

    #[tokio::test]
    async fn a_vector_run_scores_with_the_embedder_it_is_given() {
        // Arrange
        let dir = tempfile::tempdir().expect("scratch folder");
        let settings = settings_in(dir.path(), None, None);
        let out = settings.out.clone();
        let embedder = liam_model::MockEmbedder::new(VECTOR_DIMS);

        // Act
        run(Mode::Vector, Some(&embedder), settings)
            .await
            .expect("the run");

        // Assert
        let results = read_results(&out);
        assert_eq!(results.mode, Mode::Vector);
        assert_eq!(results.questions.len(), SCORABLE_QUESTIONS);
    }

    #[tokio::test]
    async fn a_run_compares_itself_with_a_baseline_results_file() {
        // Arrange
        let dir = tempfile::tempdir().expect("scratch folder");
        let first = settings_in(dir.path(), None, None);
        let baseline = dir.path().join("baseline.json");
        run(Mode::Keyword, None, first)
            .await
            .expect("the first run");
        std::fs::rename(dir.path().join("results.json"), &baseline).expect("keep the baseline");
        let second = settings_in(dir.path(), None, Some(baseline));

        // Act
        let outcome = run(Mode::Keyword, None, second).await;

        // Assert
        outcome.expect("the run that compares");
    }

    #[tokio::test]
    async fn a_baseline_that_cannot_be_read_fails_the_run_and_names_the_path() {
        // Arrange
        let dir = tempfile::tempdir().expect("scratch folder");
        let missing = dir.path().join("missing.json");
        let settings = settings_in(dir.path(), None, Some(missing.clone()));

        // Act
        let error = run(Mode::Keyword, None, settings).await.unwrap_err();

        // Assert
        assert!(format!("{error:#}").contains(&missing.display().to_string()));
    }

    #[tokio::test]
    async fn a_dataset_that_is_missing_fails_the_run_and_names_the_path() {
        // Arrange
        let dir = tempfile::tempdir().expect("scratch folder");
        let mut settings = settings_in(dir.path(), None, None);
        settings.dataset = dir.path().join("absent.json");
        let absent = settings.dataset.clone();

        // Act
        let error = run(Mode::Keyword, None, settings).await.unwrap_err();

        // Assert
        assert!(format!("{error:#}").contains(&absent.display().to_string()));
    }
}
