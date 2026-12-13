// SPDX-License-Identifier: Apache-2.0
//! The probe set of one run, built from the live store before the run changes
//! anything. A probe asks for a node by its own content, so a correct answer
//! needs no hand-labelled data. The set is kept with its baseline scores beside
//! the manifest, so a run resumed after a crash still compares against the store
//! as it was before the run, not as the crash left it.

use std::collections::HashSet;
use std::path::{Path, PathBuf};

use liam_log::wal::{write_atomically, OsFileOps};
use liam_store::{DefaultGraph, Millis, NodeId};
use rand_chacha::rand_core::RngCore;
use serde::{Deserialize, Serialize};

use super::probes::{Probe, ProbeReport};

/// Appended to the database path to name the probe set file.
const PROBE_SET_SUFFIX: &str = ".consolidation.probes.json";

/// Layout version of the file, written as `version`. Any other is refused.
const FORMAT_VERSION: u32 = 1;

/// The probes of a run and how the store scored on them before the run.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ProbeSet {
    pub probes: Vec<Probe>,
    pub baseline: ProbeReport,
}

#[derive(Serialize, Deserialize)]
struct Sidecar {
    version: u32,
    #[serde(flatten)]
    set: ProbeSet,
}

/// Where the probe set for the database at `database_path` lives.
pub fn probe_set_path_for(database_path: &Path) -> PathBuf {
    let mut path = database_path.as_os_str().to_owned();
    path.push(PROBE_SET_SUFFIX);
    PathBuf::from(path)
}

/// Picks at most `count` live recorded nodes with content, in an order set by `rng` alone,
/// and makes a probe of each. Candidates are ordered by content before the draw
/// so that stores holding the same content pick the same probes whatever ids
/// their nodes were given. A page or a summary is never picked: a strict query
/// cannot find one, and the run's own page rebuild supersedes a page, which a
/// probe would report as a loss.
///
/// # Errors
///
/// Fails when the store cannot list or read its nodes.
pub async fn pick_probes(
    store: &DefaultGraph,
    rng: &mut impl RngCore,
    as_of: Millis,
    count: usize,
) -> liam_store::Result<Vec<Probe>> {
    let mut ids = store.probe_candidate_ids(as_of).await?;

    let drawn = count.min(ids.len());
    for i in 0..drawn {
        let j = i + (rng.next_u64() % (ids.len() - i) as u64) as usize;
        ids.swap(i, j);
    }
    ids.truncate(drawn);
    let mut candidates = Vec::with_capacity(drawn);
    for id in ids {
        // A concurrent write can close a drawn node before it is read, so the
        // pick may come up short of `count`.
        if let Some(node) = store.get(&id, as_of).await? {
            candidates.push((node.retrieved.as_text().to_string(), node.id));
        }
    }
    Ok(candidates
        .into_iter()
        .map(|(content, id)| Probe {
            name: format!("node:{}", id.as_str()),
            query: content,
            relevant: vec![id],
            embedding: None,
        })
        .collect())
}

/// What is left of a probe set once the run's own sweep is accounted for.
#[derive(Debug)]
pub struct Surviving {
    pub set: ProbeSet,
    /// Probes whose nodes vanished and the run's sweep does not explain.
    pub lost: Vec<String>,
}

impl ProbeSet {
    /// Every node some probe expects to find.
    pub fn relevant_nodes(&self) -> Vec<NodeId> {
        let mut nodes: Vec<NodeId> = Vec::new();
        for id in self.probes.iter().flat_map(|probe| &probe.relevant) {
            if !nodes.contains(id) {
                nodes.push(id.clone());
            }
        }
        nodes
    }

    /// Drops the nodes in `ids` from what the probes expect, and a probe left
    /// expecting nothing, with its baseline score, so a node a delete removed
    /// is not counted as a loss. Returns how many probes were dropped.
    pub fn remove_expected_ids(&mut self, ids: &HashSet<String>) -> usize {
        for probe in &mut self.probes {
            probe.relevant.retain(|id| !ids.contains(id.as_str()));
        }
        let before = self.probes.len();
        self.probes.retain(|probe| !probe.relevant.is_empty());
        let kept: HashSet<&str> = self.probes.iter().map(|p| p.name.as_str()).collect();
        self.baseline
            .scores
            .retain(|name, _| kept.contains(name.as_str()));
        before - self.probes.len()
    }

    /// Splits the set by whether each probe can still be answered. A probe
    /// with a live node stays. A probe whose nodes are all in `swept`, the ones
    /// the run's own sweep removed, is dropped with its baseline score. A probe
    /// that lost a node any other way is reported in `lost`, since nothing the
    /// run did on purpose explains it.
    ///
    /// # Errors
    ///
    /// Fails when the store cannot read a node.
    pub async fn without_swept(
        mut self,
        store: &DefaultGraph,
        swept: &HashSet<NodeId>,
        as_of: Millis,
    ) -> liam_store::Result<Surviving> {
        let (mut kept, mut lost) = (Vec::new(), Vec::new());
        for probe in self.probes {
            let mut live = false;
            for id in &probe.relevant {
                live |= store.get(id, as_of).await?.is_some();
            }
            if live {
                kept.push(probe);
            } else if probe.relevant.iter().any(|id| !swept.contains(id)) {
                lost.push(probe.name);
            }
        }
        self.baseline
            .scores
            .retain(|name, _| kept.iter().any(|probe| &probe.name == name));
        self.probes = kept;
        Ok(Surviving { set: self, lost })
    }

    /// Writes the set to `path`, replacing any earlier one.
    pub fn save(&self, path: &Path) -> anyhow::Result<()> {
        let sidecar = Sidecar {
            version: FORMAT_VERSION,
            set: self.clone(),
        };
        let bytes = serde_json::to_vec_pretty(&sidecar)?;
        write_atomically(path, &bytes, &mut OsFileOps).map_err(|source| {
            anyhow::anyhow!(
                "could not save the consolidation probe set at {}: {source}",
                path.display()
            )
        })
    }

    /// Reads the set at `path`. A missing or unreadable file is an error: a run
    /// past its baseline step has nothing to compare against without it.
    pub fn load(path: &Path) -> anyhow::Result<Self> {
        let text = std::fs::read_to_string(path).map_err(|source| {
            anyhow::anyhow!(
                "the consolidation probe set {} could not be read: {source}",
                path.display()
            )
        })?;
        let sidecar: Sidecar = serde_json::from_str(&text).map_err(|source| {
            anyhow::anyhow!(
                "the consolidation probe set {} could not be parsed: {source}",
                path.display()
            )
        })?;
        anyhow::ensure!(
            sidecar.version == FORMAT_VERSION,
            "the consolidation probe set {} has version {}, but this build reads version \
             {FORMAT_VERSION}",
            path.display(),
            sidecar.version
        );
        Ok(sidecar.set)
    }
}

/// `ProbeSet::remove_expected_ids` on the set saved at `path`. A run that is
/// not in progress has no set saved, which leaves nothing to forget.
///
/// # Errors
///
/// Fails when a saved set cannot be read or written back.
pub fn forget_expected_ids(path: &Path, ids: &HashSet<String>) -> anyhow::Result<usize> {
    if !path.exists() {
        return Ok(0);
    }
    let mut set = ProbeSet::load(path)?;
    let dropped = set.remove_expected_ids(ids);
    set.save(path)?;
    Ok(dropped)
}

#[cfg(test)]
mod file_tests;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::consolidation::probes::ProbeScore;
    use liam_store::{FixedClock, GraphConfig, NewNode, BEGINNING, FOREVER};
    use rand_chacha::rand_core::SeedableRng;
    use rand_chacha::ChaCha8Rng;
    use std::sync::Arc;

    const DIMS: usize = 4;
    /// Just before the end of time, so every live row is visible.
    const AS_OF: Millis = Millis(FOREVER.0 - 1);
    const NODES: usize = 12;
    const PICKED: usize = 5;
    const SEED: u64 = 7;
    const OTHER_SEED: u64 = 8;

    async fn store_with(dir: &tempfile::TempDir, name: &str, contents: &[String]) -> DefaultGraph {
        let path = dir.path().join(name);
        let store = DefaultGraph::open(path.to_str().unwrap(), GraphConfig::new(DIMS))
            .await
            .unwrap();
        for content in contents {
            store
                .insert(NewNode::now("fact", content, content))
                .await
                .unwrap();
        }
        store
    }

    fn contents(n: usize) -> Vec<String> {
        (0..n).map(|i| format!("topic{i} detail{i}")).collect()
    }

    async fn queries(store: &DefaultGraph, seed: u64, count: usize) -> Vec<String> {
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        pick_probes(store, &mut rng, AS_OF, count)
            .await
            .unwrap()
            .into_iter()
            .map(|probe| probe.query)
            .collect()
    }

    #[tokio::test]
    async fn the_same_seed_picks_the_same_content_whatever_the_ids_and_insert_order() {
        // Arrange
        let dir = tempfile::tempdir().unwrap();
        let forward = store_with(&dir, "forward.db", &contents(NODES)).await;
        let mut reversed = contents(NODES);
        reversed.reverse();
        let backward = store_with(&dir, "backward.db", &reversed).await;

        // Act
        let first = queries(&forward, SEED, PICKED).await;
        let second = queries(&backward, SEED, PICKED).await;

        // Assert
        assert_eq!(first.len(), PICKED);
        assert_eq!(first, second);
    }

    #[tokio::test]
    async fn an_entity_page_is_never_picked_as_a_probe() {
        // Arrange: a store holding recorded notes and one written page
        let dir = tempfile::tempdir().unwrap();
        let store = store_with(&dir, "pages.db", &contents(3)).await;
        let mut page = NewNode::entity("person", "Kim");
        page.content = "Kim (person)\n1970-01-01: Kim likes tea.".to_string();
        store.upsert_by(page).await.unwrap();

        // Act: ask for more probes than there are recorded notes
        let picked = queries(&store, SEED, NODES).await;

        // Assert
        assert_eq!(picked.len(), 3, "{picked:?}");
        assert!(
            picked.iter().all(|query| !query.contains("Kim")),
            "{picked:?}"
        );
    }

    #[tokio::test]
    async fn another_seed_picks_other_content() {
        // Arrange
        let dir = tempfile::tempdir().unwrap();
        let store = store_with(&dir, "seeds.db", &contents(NODES)).await;

        // Act
        let first = queries(&store, SEED, PICKED).await;
        let second = queries(&store, OTHER_SEED, PICKED).await;

        // Assert
        assert_ne!(first, second);
    }

    #[tokio::test]
    async fn a_store_smaller_than_the_count_gives_one_probe_per_node() {
        // Arrange
        let dir = tempfile::tempdir().unwrap();
        let store = store_with(&dir, "small.db", &contents(2)).await;

        // Act
        let picked = queries(&store, SEED, PICKED).await;

        // Assert
        assert_eq!(picked.len(), 2);
    }

    #[tokio::test]
    async fn an_empty_store_gives_no_probes() {
        // Arrange
        let dir = tempfile::tempdir().unwrap();
        let store = store_with(&dir, "empty.db", &[]).await;

        // Act
        let picked = queries(&store, SEED, PICKED).await;

        // Assert
        assert!(picked.is_empty());
    }

    #[tokio::test]
    async fn each_probe_asks_for_its_own_node() {
        // Arrange
        let dir = tempfile::tempdir().unwrap();
        let store = store_with(&dir, "own.db", &contents(NODES)).await;
        let mut rng = ChaCha8Rng::seed_from_u64(SEED);

        // Act
        let probes = pick_probes(&store, &mut rng, AS_OF, PICKED).await.unwrap();

        // Assert
        for probe in &probes {
            let node = store.get(&probe.relevant[0], AS_OF).await.unwrap().unwrap();
            assert_eq!(node.retrieved.as_text(), probe.query);
            assert_eq!(probe.relevant.len(), 1);
        }
    }

    /// The pick before probe candidates came from ids alone: every change read
    /// and every node loaded, kept as the reference the new pick must match.
    async fn reference_pick(
        store: &DefaultGraph,
        rng: &mut impl RngCore,
        as_of: Millis,
        count: usize,
    ) -> Vec<Probe> {
        let ids: HashSet<NodeId> = store
            .changes_since(BEGINNING)
            .await
            .unwrap()
            .into_iter()
            .filter(|change| !change.closed)
            .map(|change| change.id)
            .collect();
        let mut candidates = Vec::new();
        for id in &ids {
            if let Some(node) = store.get(id, as_of).await.unwrap() {
                let text = node.retrieved.as_text();
                if !text.is_empty() && !node.retrieved.is_inferred() {
                    candidates.push((text.to_string(), node.id));
                }
            }
        }
        candidates.sort_by(|(a, a_id), (b, b_id)| {
            a.cmp(b).then_with(|| a_id.as_str().cmp(b_id.as_str()))
        });
        let drawn = count.min(candidates.len());
        for i in 0..drawn {
            let j = i + (rng.next_u64() % (candidates.len() - i) as u64) as usize;
            candidates.swap(i, j);
        }
        candidates.truncate(drawn);
        candidates
            .into_iter()
            .map(|(content, id)| Probe {
                name: format!("node:{}", id.as_str()),
                query: content,
                relevant: vec![id],
                embedding: None,
            })
            .collect()
    }

    const SEEDS: u64 = 20;
    const WRITTEN_AT: Millis = Millis(100);
    const BETWEEN: Millis = Millis(150);
    const CLOSED_AT: Millis = Millis(200);
    const OVERSIZED: usize = 20;
    const RECORDED_ONLY: usize = 7;

    /// Recorded, duplicate, empty, multi-byte, case-differing, page, closed and
    /// superseded nodes, the last closed at a finite time after `BETWEEN`.
    async fn mixed_store(dir: &tempfile::TempDir) -> DefaultGraph {
        let clock = Arc::new(FixedClock::new(WRITTEN_AT));
        let path = dir.path().join("mixed.db");
        let store = DefaultGraph::open_with_clock(
            path.to_str().unwrap(),
            GraphConfig::new(DIMS),
            clock.clone(),
        )
        .await
        .unwrap();
        for content in ["a", "B", "caf\u{e9} \u{2615}", "dup", "dup", "", "keep"] {
            store
                .insert(NewNode::now("fact", content, content))
                .await
                .unwrap();
        }
        let mut page = NewNode::entity("person", "Kim");
        page.content = "Kim (person)".to_string();
        store.upsert_by(page).await.unwrap();
        let superseded = store
            .insert(NewNode::now("fact", "old", "old"))
            .await
            .unwrap();
        let removed = store
            .insert(NewNode::now("fact", "gone", "gone"))
            .await
            .unwrap();
        clock.set(CLOSED_AT);
        store
            .supersede(&superseded, NewNode::now("fact", "new", "new"))
            .await
            .unwrap();
        store
            .supersede(&removed, NewNode::now("fact", "next", "next"))
            .await
            .unwrap();
        store
    }

    #[tokio::test]
    async fn the_pick_equals_the_reference_over_every_seed_and_time() {
        // Arrange
        let dir = tempfile::tempdir().unwrap();
        let store = mixed_store(&dir).await;

        for as_of in [AS_OF, BETWEEN] {
            for count in [PICKED, OVERSIZED] {
                for seed in 0..SEEDS {
                    let mut expected_rng = ChaCha8Rng::seed_from_u64(seed);
                    let mut actual_rng = ChaCha8Rng::seed_from_u64(seed);

                    // Act
                    let expected = reference_pick(&store, &mut expected_rng, as_of, count).await;
                    let actual = pick_probes(&store, &mut actual_rng, as_of, count)
                        .await
                        .unwrap();

                    // Assert
                    assert_eq!(
                        actual, expected,
                        "as_of {as_of:?} count {count} seed {seed}"
                    );
                    assert_eq!(expected_rng.next_u64(), actual_rng.next_u64());
                }
            }
        }
    }

    #[tokio::test]
    async fn a_node_closed_after_the_time_asked_is_not_a_candidate() {
        // Arrange
        let dir = tempfile::tempdir().unwrap();
        let store = mixed_store(&dir).await;

        // Act
        let ids = store.probe_candidate_ids(BETWEEN).await.unwrap();

        // Assert
        for id in &ids {
            let node = store.get(id, BETWEEN).await.unwrap().unwrap();
            assert!(!["old", "gone"].contains(&node.retrieved.as_text()));
        }
        assert!(!ids.is_empty());
    }

    #[tokio::test]
    async fn fewer_candidates_than_the_count_gives_all_of_them_as_the_reference_does() {
        // Arrange
        let dir = tempfile::tempdir().unwrap();
        let store = store_with(&dir, "seven.db", &contents(RECORDED_ONLY)).await;
        let mut expected_rng = ChaCha8Rng::seed_from_u64(SEED);
        let mut actual_rng = ChaCha8Rng::seed_from_u64(SEED);

        // Act
        let expected = reference_pick(&store, &mut expected_rng, AS_OF, OVERSIZED).await;
        let actual = pick_probes(&store, &mut actual_rng, AS_OF, OVERSIZED)
            .await
            .unwrap();

        // Assert
        assert_eq!(actual.len(), RECORDED_ONLY);
        assert_eq!(actual, expected);
    }

    #[tokio::test]
    async fn no_candidates_gives_an_empty_pick() {
        // Arrange
        let dir = tempfile::tempdir().unwrap();
        let store = store_with(&dir, "none.db", &[]).await;

        // Act
        let ids = store.probe_candidate_ids(AS_OF).await.unwrap();

        // Assert
        assert!(ids.is_empty());
    }

    #[test]
    fn a_saved_set_loads_back_equal() {
        // Arrange
        let dir = tempfile::tempdir().unwrap();
        let path = probe_set_path_for(&dir.path().join("liam.db"));
        let mut baseline = ProbeReport::default();
        baseline.scores.insert(
            "node:a".into(),
            ProbeScore {
                recall: 1.0,
                ndcg: 0.5,
            },
        );
        let set = ProbeSet {
            probes: vec![Probe {
                name: "node:a".into(),
                query: "alpha".into(),
                relevant: vec![NodeId::from_raw("a")],
                embedding: None,
            }],
            baseline,
        };

        // Act
        set.save(&path).unwrap();
        let loaded = ProbeSet::load(&path).unwrap();

        // Assert
        assert_eq!(loaded, set);
    }

    #[test]
    fn loading_a_missing_set_is_an_error() {
        // Arrange
        let dir = tempfile::tempdir().unwrap();
        let path = probe_set_path_for(&dir.path().join("liam.db"));

        // Act
        let result = ProbeSet::load(&path);

        // Assert
        assert!(result.is_err());
    }

    fn two_probe_set() -> ProbeSet {
        let probe = |name: &str, ids: &[&str]| Probe {
            name: name.into(),
            query: name.into(),
            relevant: ids.iter().map(|id| NodeId::from_raw(*id)).collect(),
            embedding: None,
        };
        let score = ProbeScore {
            recall: 1.0,
            ndcg: 1.0,
        };
        let mut baseline = ProbeReport::default();
        for name in ["a", "b"] {
            baseline.scores.insert(name.into(), score);
        }
        ProbeSet {
            probes: vec![probe("a", &["n1"]), probe("b", &["n2", "n3"])],
            baseline,
        }
    }

    fn ids(values: &[&str]) -> HashSet<String> {
        values.iter().map(|value| (*value).to_owned()).collect()
    }

    #[test]
    fn a_probe_left_expecting_nothing_is_dropped_with_its_baseline() {
        // Arrange
        let mut set = two_probe_set();

        // Act
        let dropped = set.remove_expected_ids(&ids(&["n1"]));

        // Assert
        assert_eq!(dropped, 1);
        assert_eq!(set.probes.len(), 1);
        assert_eq!(set.probes[0].name, "b");
        assert_eq!(set.baseline.scores.keys().collect::<Vec<_>>(), ["b"]);
    }

    #[test]
    fn a_probe_that_still_expects_a_node_keeps_it_and_its_baseline() {
        // Arrange
        let mut set = two_probe_set();

        // Act
        let dropped = set.remove_expected_ids(&ids(&["n2"]));

        // Assert
        assert_eq!(dropped, 0);
        assert_eq!(set.probes[1].relevant, [NodeId::from_raw("n3")]);
        assert_eq!(set.baseline.scores.len(), 2);
    }

    #[test]
    fn forgetting_ids_rewrites_the_saved_set() {
        // Arrange
        let dir = tempfile::tempdir().unwrap();
        let path = probe_set_path_for(&dir.path().join("liam.db"));
        two_probe_set().save(&path).unwrap();

        // Act
        let dropped = forget_expected_ids(&path, &ids(&["n1"])).unwrap();

        // Assert
        assert_eq!(dropped, 1);
        assert_eq!(ProbeSet::load(&path).unwrap().probes.len(), 1);
    }

    #[test]
    fn forgetting_ids_with_no_saved_set_does_nothing() {
        // Arrange
        let dir = tempfile::tempdir().unwrap();
        let path = probe_set_path_for(&dir.path().join("liam.db"));

        // Act
        let dropped = forget_expected_ids(&path, &ids(&["n1"])).unwrap();

        // Assert
        assert_eq!(dropped, 0);
        assert!(!path.exists());
    }

    #[tokio::test]
    async fn only_probes_whose_nodes_the_run_swept_are_dropped_with_their_baseline() {
        // Arrange: one node kept, one swept by the run, one removed by someone else
        let dir = tempfile::tempdir().unwrap();
        let store = DefaultGraph::open(
            dir.path().join("p.db").to_str().unwrap(),
            liam_store::GraphConfig::new(DIMS),
        )
        .await
        .unwrap();
        let insert = |kind: &'static str, text: &'static str| {
            store.insert(liam_store::NewNode::now(kind, text, text))
        };
        let kept = insert("keep", "alpha").await.unwrap();
        let swept = insert("fact", "beta").await.unwrap();
        let vanished = insert("other", "gamma").await.unwrap();
        tokio::time::sleep(std::time::Duration::from_millis(5)).await;
        let policy = |kind| liam_store::RetentionPolicy::keep(kind, Millis(1)).without_reclaim();
        store.gc(&policy("fact")).await.unwrap();
        store.gc(&policy("other")).await.unwrap();
        let probe = |name: &str, id: &NodeId| Probe {
            name: name.into(),
            query: name.into(),
            relevant: vec![id.clone()],
            embedding: None,
        };
        let score = ProbeScore {
            recall: 1.0,
            ndcg: 1.0,
        };
        let set = ProbeSet {
            probes: vec![
                probe("kept", &kept),
                probe("swept", &swept),
                probe("vanished", &vanished),
            ],
            baseline: ProbeReport {
                scores: ["kept", "swept", "vanished"]
                    .map(|name| (name.to_owned(), score))
                    .into(),
            },
        };

        // Act
        let result = set
            .without_swept(&store, &HashSet::from([swept]), AS_OF)
            .await
            .unwrap();

        // Assert
        let names: Vec<_> = result.set.probes.iter().map(|p| p.name.as_str()).collect();
        assert_eq!(names, ["kept"]);
        assert_eq!(
            result.set.baseline.scores.keys().collect::<Vec<_>>(),
            ["kept"]
        );
        assert_eq!(result.lost, ["vanished"]);
    }
}
