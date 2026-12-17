// SPDX-License-Identifier: Apache-2.0
//! The summarize step over a store in memory: which summaries one pass
//! writes, keeps and closes, and what a failure leaves.

use std::collections::BTreeSet;

use liam_store::{child_hash, EmbedError, GraphConfig, InputVectors, NewNode, NodeId};

use super::*;
use crate::summary::tree::SummaryBasis;

const DIMS: usize = 8;
const GROUP_NAMES: [&str; 3] = ["alpha", "beta", "gamma"];
const GROUP_SIZE: usize = 4;
const SEED_TEXT: &str = "These ledger notes cover quarterly forecasts for the team.";
/// The target the summary hooks log under.
const HOOKS_TARGET: &str = "liamd::summary::hooks";
const SOURCE: &str = "consolidation:test";

fn axis(index: usize) -> Vec<f32> {
    let mut vector = vec![0.0; DIMS];
    vector[index] = 1.0;
    vector
}

struct FixedEmbedder;

#[async_trait]
impl ContentEmbedder for FixedEmbedder {
    async fn embed(&self, _text: &str) -> Result<Vec<f32>, EmbedError> {
        Ok(axis(0))
    }
}

/// An embedder that is down, so no sentence can be embedded.
struct BrokenEmbedder;

#[async_trait]
impl ContentEmbedder for BrokenEmbedder {
    async fn embed(&self, _text: &str) -> Result<Vec<f32>, EmbedError> {
        Err(EmbedError::from("the embedder is down".to_string()))
    }
}

/// An embedder the adaptive profile has unloaded.
struct DormantEmbedder;

#[async_trait]
impl ContentEmbedder for DormantEmbedder {
    async fn embed(&self, _text: &str) -> Result<Vec<f32>, EmbedError> {
        Err(Box::new(liam_model::ModelError::Dormant))
    }
}

struct Rig {
    store: DefaultGraph,
}

impl Rig {
    async fn new() -> Self {
        Self {
            store: DefaultGraph::open(":memory:", GraphConfig::new(DIMS))
                .await
                .unwrap(),
        }
    }

    async fn add(&self, group: usize, n: usize, scope: Option<&str>) -> NodeId {
        let content = format!(
            "ledger notes number {n} cover quarterly forecasts for the {} team",
            GROUP_NAMES[group]
        );
        let mut node = NewNode::now("fact", format!("Note {n}"), content)
            .with_embedding(axis(group))
            .with_valid_from(Millis(1000 + (group * 100 + n) as i64));
        if let Some(scope) = scope {
            node = node.with_scope(scope);
        }
        self.store.insert(node).await.unwrap()
    }

    /// A node of `group`'s text that sits on the first axis whatever its group.
    async fn add_on_first_axis(&self, group: usize, n: usize) -> NodeId {
        let content = format!(
            "ledger notes number {n} cover quarterly forecasts for the {} team",
            GROUP_NAMES[group]
        );
        let node = NewNode::now("fact", format!("Note {n}"), content)
            .with_embedding(axis(0))
            .with_valid_from(Millis(1000 + (group * 100 + n) as i64));
        self.store.insert(node).await.unwrap()
    }

    /// Stores a summary of `children` as an earlier pass would have.
    async fn seed_summary(&self, children: &[NodeId]) -> String {
        self.seed_summary_by(children, extractive::WRITER_VERSION)
            .await
    }

    /// As `seed_summary`, as a writer of `prompt_version` would have.
    async fn seed_summary_by(&self, children: &[NodeId], prompt_version: &str) -> String {
        let ids: Vec<SummaryChild> = children
            .iter()
            .map(|id| SummaryChild {
                id: id.as_str().to_string(),
                kind: ChildKind::Node,
            })
            .collect();
        let source = EventRef {
            event_id: "event-seed".to_string(),
            synthetic: false,
        };
        let summary = NewSummary {
            level: 1,
            scope: String::new(),
            text: SEED_TEXT.to_string(),
            events_fed: 1,
            valid_min: Millis(1000),
            valid_max: Millis(2000),
            model_id: extractive::WRITER_ID.to_string(),
            prompt_version: prompt_version.to_string(),
        };
        match self
            .store
            .put_summary(summary, &ids, &[source], Some(&axis(0)), &[], SOURCE)
            .await
            .unwrap()
        {
            PutOutcome::Inserted(id) | PutOutcome::Unchanged(id) => id,
        }
    }

    async fn add_groups(&self, groups: usize) -> Vec<Vec<NodeId>> {
        let mut all = Vec::new();
        for group in 0..groups {
            let mut ids = Vec::new();
            for n in 0..GROUP_SIZE {
                ids.push(self.add(group, n, None).await);
            }
            all.push(ids);
        }
        all
    }

    async fn run(&self, config: SummaryConfig) -> SummaryReport {
        self.run_with(config, Arc::new(FixedEmbedder)).await
    }

    async fn run_with(
        &self,
        config: SummaryConfig,
        embedder: Arc<dyn ContentEmbedder>,
    ) -> SummaryReport {
        self.run_on(config, embedder, SummaryBasis::Vectors).await
    }

    async fn run_on(
        &self,
        config: SummaryConfig,
        embedder: Arc<dyn ContentEmbedder>,
        basis: SummaryBasis,
    ) -> SummaryReport {
        SummaryHooks {
            config,
            embedder,
            basis,
        }
        .summarize(&SummaryCtx {
            store: &self.store,
            source: SOURCE.to_string(),
        })
        .await
        .unwrap()
    }

    /// A node of `text` with no vector, as the model-free profile stores it.
    async fn add_text(&self, text: &str, n: usize) -> NodeId {
        let node = NewNode::now("fact", format!("Note {n}"), text)
            .with_valid_from(Millis(1000 + n as i64));
        self.store.insert(node).await.unwrap()
    }

    async fn add_topics(&self) -> Vec<NodeId> {
        let mut ids = Vec::new();
        for (n, text) in DEPLOY.iter().chain(BILLING.iter()).enumerate() {
            ids.push(self.add_text(text, n).await);
        }
        ids
    }

    async fn run_words(&self, embedder: Arc<dyn ContentEmbedder>) -> SummaryReport {
        self.run_on(enabled(), embedder, SummaryBasis::Words).await
    }

    async fn live(&self, level: u8) -> Vec<Summary> {
        self.store.live_summaries(level, "").await.unwrap()
    }

    async fn live_ids(&self) -> BTreeSet<String> {
        let mut ids = BTreeSet::new();
        for level in 1..=MAX_LEVELS {
            ids.extend(self.live(level).await.into_iter().map(|s| s.id));
        }
        ids
    }
}

const MAX_LEVELS: u8 = 3;

fn enabled() -> SummaryConfig {
    SummaryConfig {
        enabled: true,
        ..SummaryConfig::default()
    }
}

#[tokio::test]
async fn twelve_items_in_three_groups_get_three_summaries_and_one_above_them() {
    // Arrange
    let rig = Rig::new().await;
    let groups = rig.add_groups(3).await;

    // Act
    let report = rig.run(enabled()).await;

    // Assert
    assert_eq!(report.written, 4);
    assert!(!report.partial());
    let level_one = rig.live(1).await;
    assert_eq!(level_one.len(), 3);
    let mut covered: Vec<String> = Vec::new();
    for summary in &level_one {
        let children = rig.store.summary_children(&summary.id).await.unwrap();
        assert_eq!(children.len(), GROUP_SIZE);
        assert!(children.iter().all(|c| c.kind == ChildKind::Node));
        assert!(rig
            .store
            .check_closure(&summary.id)
            .await
            .unwrap()
            .is_closed());
        covered.extend(children.into_iter().map(|c| c.id));
    }
    covered.sort();
    let mut expected: Vec<String> = groups
        .iter()
        .flatten()
        .map(|id| id.as_str().to_string())
        .collect();
    expected.sort();
    assert_eq!(covered, expected);
    let level_two = rig.live(2).await;
    assert_eq!(level_two.len(), 1);
    assert!(level_one
        .iter()
        .any(|summary| summary.text == level_two[0].text));
    let above = rig.store.summary_children(&level_two[0].id).await.unwrap();
    assert_eq!(above.len(), 3);
    assert!(above.iter().all(|c| c.kind == ChildKind::Summary));
    assert!(rig
        .store
        .check_closure(&level_two[0].id)
        .await
        .unwrap()
        .is_closed());
}

#[tokio::test]
async fn each_scope_gets_summaries_of_its_own() {
    // Arrange
    let rig = Rig::new().await;
    for n in 0..GROUP_SIZE {
        rig.add(0, n, Some("work")).await;
        rig.add(1, n, Some("home")).await;
    }

    // Act
    let report = rig.run(enabled()).await;

    // Assert
    assert_eq!(report.written, 2);
    for scope in ["work", "home"] {
        let live = rig.store.live_summaries(1, scope).await.unwrap();
        assert_eq!(live.len(), 1, "{scope}");
        assert_eq!(live[0].scope, scope);
    }
    assert!(rig.live(1).await.is_empty());
}

#[tokio::test]
async fn a_disabled_step_writes_nothing() {
    // Arrange
    let rig = Rig::new().await;
    rig.add_groups(3).await;

    let disabled = SummaryConfig {
        enabled: false,
        ..SummaryConfig::default()
    };

    // Act
    let report = rig.run(disabled).await;

    // Assert
    assert_eq!(report, SummaryReport::default());
    assert!(rig.live_ids().await.is_empty());
}

#[tokio::test]
async fn a_second_pass_over_the_same_items_writes_nothing() {
    // Arrange
    let rig = Rig::new().await;
    rig.add_groups(3).await;
    rig.run(enabled()).await;
    let before = rig.live_ids().await;

    // Act
    let report = rig.run(enabled()).await;

    // Assert
    assert_eq!(report.written, 0);
    assert!(!report.partial());
    assert_eq!(rig.live_ids().await, before);
}

#[tokio::test]
async fn a_summary_whose_sentences_cannot_be_embedded_is_reported_partial_and_not_written() {
    // Arrange
    let rig = Rig::new().await;
    rig.add_groups(3).await;

    // Act
    let report = rig.run_with(enabled(), Arc::new(BrokenEmbedder)).await;

    // Assert
    assert_eq!(report.written, 0);
    assert_eq!(report.unwritten, 3);
    assert!(report.partial());
    assert!(rig.live_ids().await.is_empty());
}

#[tokio::test]
async fn a_dormant_embedder_leaves_every_cluster_unwritten_without_a_warning() {
    // Arrange
    let rig = Rig::new().await;
    rig.add_groups(3).await;
    let (events, _guard) = crate::test_events::count_events(HOOKS_TARGET);

    // Act
    let report = rig.run_with(enabled(), Arc::new(DormantEmbedder)).await;

    // Assert
    assert_eq!((report.written, report.unwritten), (0, 3));
    assert_eq!(events.at(tracing::Level::WARN), 0);
}

#[tokio::test]
async fn a_cluster_whose_members_hold_no_sentence_is_reported_unwritten() {
    // Arrange
    let rig = Rig::new().await;
    for n in 0..GROUP_SIZE {
        let node = NewNode::now("fact", format!("Blank {n}"), " \n \n ")
            .with_embedding(axis(0))
            .with_valid_from(Millis(1000 + n as i64));
        rig.store.insert(node).await.unwrap();
    }

    // Act
    let report = rig.run(enabled()).await;

    // Assert
    assert_eq!((report.written, report.unwritten), (0, 1));
    assert!(rig.live_ids().await.is_empty());
}

#[tokio::test]
async fn a_cap_below_the_cluster_count_stops_the_level_and_the_next_pass_finishes_it() {
    // Arrange
    let rig = Rig::new().await;
    rig.add_groups(3).await;
    let capped = SummaryConfig {
        max_summaries_per_run: 2,
        ..enabled()
    };

    // Act
    let first = rig.run(capped).await;

    // Assert
    assert_eq!(first.written, 2);
    assert_eq!(first.unwritten, 1);
    assert!(first.partial());
    assert!(
        rig.live(2).await.is_empty(),
        "a capped level does not feed the one above"
    );

    // Act
    let second = rig.run(enabled()).await;

    // Assert
    assert_eq!(second.written, 2);
    assert!(!second.partial());
    assert_eq!(rig.live(1).await.len(), 3);
    assert_eq!(rig.live(2).await.len(), 1);
}

#[tokio::test]
async fn a_cluster_that_gained_a_member_replaces_its_summary_in_one_step() {
    // Arrange
    let rig = Rig::new().await;
    rig.add_groups(3).await;
    rig.run(enabled()).await;
    let before = rig.live_ids().await;
    let rig_again = rig;
    rig_again.add(1, GROUP_SIZE, None).await;

    // Act
    let report = rig_again.run(enabled()).await;

    // Assert
    assert_eq!(report.written, 2);
    assert!(!report.partial());
    let after = rig_again.live_ids().await;
    assert_eq!(after.len(), before.len());
    assert_eq!(
        before.intersection(&after).count(),
        2,
        "the two untouched level one summaries stay"
    );
    let grown = rig_again
        .live(1)
        .await
        .into_iter()
        .find(|s| !before.contains(&s.id))
        .expect("a new level one summary");
    let children = rig_again.store.summary_children(&grown.id).await.unwrap();
    assert_eq!(children.len(), GROUP_SIZE + 1);
}

/// Supersedes every item of the second group, so its summary has no cluster.
async fn rig_with_a_gone_group(grace: u32) -> (Rig, SummaryConfig) {
    let rig = Rig::new().await;
    let groups = rig.add_groups(3).await;
    rig.run(enabled()).await;
    for id in &groups[1] {
        let bare = NewNode::now("fact", "gone", "left without a vector");
        rig.store.supersede(id, bare).await.unwrap();
    }
    let config = SummaryConfig {
        dissolve_grace_runs: grace,
        ..enabled()
    };
    (rig, config)
}

#[tokio::test]
async fn a_cluster_whose_items_are_gone_has_its_summary_closed_when_its_grace_is_one_run() {
    // Arrange
    let (rig, config) = rig_with_a_gone_group(1).await;

    // Act
    let report = rig.run(config).await;

    // Assert
    assert_eq!(report.closed, 1);
    assert_eq!(rig.live(1).await.len(), 2);
    assert!(!report.partial());
}

#[tokio::test]
async fn a_summary_with_no_replacement_stays_open_until_its_grace_runs_out() {
    // Arrange
    let (rig, config) = rig_with_a_gone_group(2).await;

    // Act
    let first = rig.run(config.clone()).await;
    let after_first = rig.live(1).await.len();
    let second = rig.run(config).await;

    // Assert
    assert_eq!((first.closed, after_first), (0, 3));
    assert_eq!((second.closed, rig.live(1).await.len()), (1, 2));
}

/// Eight items on one axis, summarized earlier as two halves.
async fn rig_with_two_summaries_of_one_cluster() -> (Rig, [String; 2], [Vec<NodeId>; 2]) {
    let rig = Rig::new().await;
    let mut halves = [Vec::new(), Vec::new()];
    for (half, group) in halves.iter_mut().zip(0..) {
        for n in 0..GROUP_SIZE {
            half.push(rig.add_on_first_axis(group, n).await);
        }
    }
    let old = [
        rig.seed_summary(&halves[0]).await,
        rig.seed_summary(&halves[1]).await,
    ];
    (rig, old, halves)
}

#[tokio::test]
async fn a_merge_closes_the_second_old_summary_once_the_new_one_is_stored() {
    // Arrange
    let (rig, old, _) = rig_with_two_summaries_of_one_cluster().await;

    // Act
    let report = rig.run(enabled()).await;

    // Assert
    assert_eq!((report.written, report.closed), (1, 1));
    let live = rig.live(1).await;
    assert_eq!(live.len(), 1);
    assert!(old.iter().all(|id| *id != live[0].id));
}

#[tokio::test]
async fn a_merge_whose_summary_cannot_be_written_leaves_both_old_summaries_open() {
    // Arrange
    let (rig, old, _) = rig_with_two_summaries_of_one_cluster().await;

    // Act
    let report = rig.run_with(enabled(), Arc::new(BrokenEmbedder)).await;

    // Assert
    assert_eq!((report.written, report.closed), (0, 0));
    let live: BTreeSet<String> = rig.live(1).await.into_iter().map(|s| s.id).collect();
    assert_eq!(live, BTreeSet::from(old));
}

#[tokio::test]
async fn a_dissolved_summary_is_closed_when_its_grace_runs_out_without_a_replacement() {
    // Arrange
    let (rig, old, _) = rig_with_two_summaries_of_one_cluster().await;
    let config = SummaryConfig {
        dissolve_grace_runs: 2,
        ..enabled()
    };

    // Act
    let first = rig.run_with(config.clone(), Arc::new(BrokenEmbedder)).await;
    let second = rig.run_with(config, Arc::new(BrokenEmbedder)).await;

    // Assert
    assert_eq!((first.closed, second.closed), (0, 1));
    assert_eq!(rig.live(1).await.len(), 1, "{old:?}");
}

#[tokio::test]
async fn a_replacement_closes_an_old_summary_only_when_it_holds_enough_of_its_items() {
    for (overlap, closed) in [(0.5, 0), (0.25, 1)] {
        // Arrange: of the first half's four items only one is left in the new cluster
        let (rig, _old, halves) = rig_with_two_summaries_of_one_cluster().await;
        for id in &halves[0][1..] {
            let bare = NewNode::now("fact", "gone", "left without a vector");
            rig.store.supersede(id, bare).await.unwrap();
        }
        let config = SummaryConfig {
            dissolve_overlap: overlap,
            ..enabled()
        };

        // Act
        let report = rig.run(config).await;

        // Assert: the second half's summary is replaced in the same step either way
        assert_eq!(report.written, 1, "overlap {overlap}");
        assert_eq!(report.closed, closed, "overlap {overlap}");
    }
}

#[tokio::test]
async fn a_summary_of_an_older_writer_over_an_unchanged_cluster_is_rewritten() {
    // Arrange
    let rig = Rig::new().await;
    let groups = rig.add_groups(3).await;
    let old = rig.seed_summary_by(&groups[0], "model-v3").await;

    // Act
    let report = rig.run(enabled()).await;

    // Assert
    assert!(!report.partial());
    let level_one = rig.live(1).await;
    assert_eq!(level_one.len(), 3);
    assert!(level_one.iter().all(|s| s.id != old));
    assert!(level_one
        .iter()
        .all(|s| s.prompt_version == extractive::WRITER_VERSION));
}

/// Words every memory has, so that the one sentence of a topic that its summary
/// quotes shares them with the other topics' summaries. Each memory also has a
/// sentence of words of its own, which dilutes the similarity of memories of
/// different topics but is not quoted.
const SHARED_WORDS: &str = "owners review backlog weekly status team report";
const LEVEL_TWO_TOPICS: [&str; 3] = [
    "deploy pipeline release staging",
    "billing ledger invoice totals",
    "support desk ticket queue",
];

const DEPLOY: [&str; 3] = [
    "The deploy pipeline builds the release container image for staging.",
    "The deploy pipeline pushes the release container image to the registry. Lunch is at noon.",
    "The deploy pipeline rolls the release container image out to production.",
];
const BILLING: [&str; 3] = [
    "Invoice totals are rounded half even in the billing ledger.",
    "The billing ledger posts invoice totals every night.",
    "Each billing ledger entry keeps invoice totals.",
];

/// Counts how often it is asked to embed.
struct CountingEmbedder(Arc<std::sync::atomic::AtomicUsize>);

#[async_trait]
impl ContentEmbedder for CountingEmbedder {
    async fn embed(&self, _text: &str) -> Result<Vec<f32>, EmbedError> {
        self.0.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        Ok(axis(0))
    }
}

fn member_sentences() -> BTreeSet<String> {
    DEPLOY
        .iter()
        .chain(BILLING.iter())
        .flat_map(|text| extractive::sentences(text))
        .collect()
}

#[tokio::test]
async fn six_memories_without_vectors_on_two_topics_get_two_summaries_quoting_their_members() {
    // Arrange
    let rig = Rig::new().await;
    rig.add_topics().await;

    // Act
    let report = rig.run_words(Arc::new(FixedEmbedder)).await;

    // Assert
    assert_eq!(report.written, 2);
    let level_one = rig.live(1).await;
    assert_eq!(level_one.len(), 2);
    let quotable = member_sentences();
    for summary in &level_one {
        assert!(
            quotable.contains(summary.text.as_str()),
            "{}",
            summary.text.as_str()
        );
        assert_eq!(summary.model_id, extractive::WORDS_WRITER_ID);
        assert_eq!(summary.prompt_version, extractive::WORDS_WRITER_VERSION);
        let children = rig.store.summary_children(&summary.id).await.unwrap();
        assert_eq!(children.len(), 3);
    }
    let texts: Vec<&str> = level_one.iter().map(|s| s.text.as_str()).collect();
    assert!(texts.iter().any(|t| DEPLOY.iter().any(|d| d.contains(t))));
    assert!(texts.iter().any(|t| BILLING.iter().any(|b| b.contains(t))));
}

/// The texts of the level one summaries after a words run over the topics,
/// with a stored vector on every memory or on none.
async fn word_summary_texts(with_vectors: bool) -> (BTreeSet<String>, usize) {
    let rig = Rig::new().await;
    for (n, text) in DEPLOY.iter().chain(BILLING.iter()).enumerate() {
        let mut node = NewNode::now("fact", format!("Note {n}"), *text)
            .with_valid_from(Millis(1000 + n as i64));
        if with_vectors {
            node = node.with_embedding(axis(n % 2));
        }
        rig.store.insert(node).await.unwrap();
    }
    let (events, _guard) = crate::test_events::count_events(HOOKS_TARGET);
    rig.run_words(Arc::new(FixedEmbedder)).await;
    let texts = rig
        .live(1)
        .await
        .into_iter()
        .map(|summary| summary.text.as_str().to_string())
        .collect();
    (texts, events.at(tracing::Level::WARN))
}

#[tokio::test]
async fn memories_with_stored_vectors_give_the_same_word_summaries_and_no_warning() {
    // Arrange
    let (without_vectors, _) = word_summary_texts(false).await;

    // Act
    let (with_vectors, warnings) = word_summary_texts(true).await;

    // Assert
    assert_eq!(with_vectors.len(), 2);
    assert_eq!(with_vectors, without_vectors);
    assert_eq!(warnings, 0);
}

#[tokio::test]
async fn each_word_summary_cites_the_events_of_its_members() {
    // Arrange
    let rig = Rig::new().await;
    rig.add_topics().await;
    let inputs = rig
        .store
        .summary_inputs("", InputVectors::Load)
        .await
        .unwrap();

    // Act
    rig.run_words(Arc::new(FixedEmbedder)).await;

    // Assert
    for summary in rig.live(1).await {
        let children = rig.store.summary_children(&summary.id).await.unwrap();
        let mut expected: Vec<String> = inputs
            .iter()
            .filter(|input| children.iter().any(|c| c.id == input.id.as_str()))
            .flat_map(|input| input.origin_events.iter().map(|e| e.event_id.clone()))
            .collect();
        expected.sort();
        expected.dedup();
        let cited: Vec<String> = rig
            .store
            .summary_sources(&summary.id)
            .await
            .unwrap()
            .into_iter()
            .map(|e| e.event_id)
            .collect();
        assert_eq!(cited, expected);
    }
}

#[tokio::test]
async fn the_same_memories_twice_give_the_same_texts_and_each_child_hash_follows_its_members() {
    // Arrange
    let mut runs = Vec::new();
    let mut hashes_follow_members = true;
    for _ in 0..2 {
        let rig = Rig::new().await;
        rig.add_topics().await;

        // Act
        rig.run_words(Arc::new(FixedEmbedder)).await;

        let mut texts = BTreeSet::new();
        for summary in rig.live(1).await {
            let mut members: Vec<String> = rig
                .store
                .summary_children(&summary.id)
                .await
                .unwrap()
                .into_iter()
                .map(|child| child.id)
                .collect();
            members.sort();
            hashes_follow_members &= summary.child_hash == child_hash(1, "", &members);
            texts.insert(summary.text.as_str().to_string());
        }
        runs.push(texts);
    }

    // Assert
    assert_eq!(runs[0].len(), 2);
    assert_eq!(runs[0], runs[1]);
    assert!(hashes_follow_members);
}

#[tokio::test]
async fn summaries_of_the_vector_writer_are_regenerated_by_a_words_run() {
    // Arrange
    let rig = Rig::new().await;
    let mut ids = Vec::new();
    for (n, text) in DEPLOY.iter().enumerate() {
        let node = NewNode::now("fact", format!("Note {n}"), *text)
            .with_embedding(axis(0))
            .with_valid_from(Millis(1000 + n as i64));
        ids.push(rig.store.insert(node).await.unwrap());
    }
    let old = rig.seed_summary(&ids).await;

    // Act
    let report = rig.run_words(Arc::new(FixedEmbedder)).await;

    // Assert
    assert_eq!(report.written, 1);
    let live = rig.live(1).await;
    assert_eq!(live.len(), 1);
    assert_ne!(live[0].id, old);
    assert_eq!(live[0].prompt_version, extractive::WORDS_WRITER_VERSION);
}

#[tokio::test]
async fn a_words_run_embeds_nothing_and_stores_no_summary_embedding() {
    // Arrange
    let rig = Rig::new().await;
    rig.add_topics().await;
    let calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));

    // Act
    rig.run_words(Arc::new(CountingEmbedder(calls.clone())))
        .await;

    // Assert
    assert_eq!(calls.load(std::sync::atomic::Ordering::SeqCst), 0);
    assert!(rig
        .store
        .summary_embeddings("", 1)
        .await
        .unwrap()
        .is_empty());
    assert_eq!(rig.live(1).await.len(), 2);
}

#[tokio::test]
async fn a_second_words_run_over_unchanged_memories_keeps_the_summaries() {
    // Arrange
    let rig = Rig::new().await;
    rig.add_topics().await;
    rig.run_words(Arc::new(FixedEmbedder)).await;
    let before = rig.live_ids().await;

    // Act
    let report = rig.run_words(Arc::new(FixedEmbedder)).await;

    // Assert
    assert_eq!(report.written, 0);
    assert_eq!(rig.live_ids().await, before);
}

#[tokio::test]
async fn the_level_above_is_built_from_summary_text_under_words() {
    // Arrange
    let rig = Rig::new().await;
    for (n, topic) in LEVEL_TWO_TOPICS.iter().enumerate() {
        for m in 0..GROUP_SIZE {
            let filler: Vec<String> = (0..8).map(|i| format!("zq{n}x{m}x{i}")).collect();
            let text = format!("{SHARED_WORDS} {topic}. {}.", filler.join(" "));
            rig.add_text(&text, n * GROUP_SIZE + m).await;
        }
    }

    // Act
    let report = rig.run_words(Arc::new(FixedEmbedder)).await;

    // Assert
    assert_eq!(rig.live(1).await.len(), 3);
    assert_eq!(rig.live(2).await.len(), 1, "{report:?}");
    assert!(rig
        .store
        .summary_embeddings("", 2)
        .await
        .unwrap()
        .is_empty());
}

#[test]
fn input_vectors_follow_the_basis() {
    // Arrange
    let cases = [
        (SummaryBasis::Words, InputVectors::Skip),
        (SummaryBasis::Vectors, InputVectors::Load),
    ];

    for (basis, expected) in cases {
        // Act
        let chosen = input_vectors_for(basis);

        // Assert
        assert_eq!(chosen, expected);
    }
}

fn panicking_cluster(_node_count: usize, _edges: &[Edge]) -> Vec<usize> {
    panic!("clustering blew up")
}

#[tokio::test]
async fn a_panic_while_planning_a_level_comes_back_as_an_error() {
    // Arrange
    let points: Vec<Point> = (0..GROUP_SIZE)
        .map(|index| Point {
            id: format!("node-{index}"),
            features: Features::Dense(axis(0)),
            time: Millis(0),
        })
        .collect();
    let params = TreeParams {
        knn: GROUP_SIZE,
        min_similarity: 0.5,
        time_window: Millis(i64::MAX),
        min_cluster_size: 2,
        max_cluster_size: GROUP_SIZE,
        max_depth: 1,
        recluster_change_ratio: 0.5,
        recluster_interval: Millis(i64::MAX),
        min_attach_similarity: 0.5,
        max_unattached: 1,
        basis: SummaryBasis::Vectors,
        word_min_similarity: 0.5,
        word_min_attach_similarity: 0.5,
    };

    // Act
    let result = plan_off_thread(
        "scope".to_string(),
        1,
        points,
        Vec::new(),
        None,
        params,
        panicking_cluster,
    )
    .await;

    // Assert
    let error = result.expect_err("a panic is an error");
    assert!(
        error.to_string().contains("planning task failed"),
        "{error}"
    );
    assert!(
        format!("{error:#}").contains("clustering blew up"),
        "the full chain keeps the panic text: {error:#}"
    );
}
