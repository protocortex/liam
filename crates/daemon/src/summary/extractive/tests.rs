// SPDX-License-Identifier: Apache-2.0
//! The writer's choice of sentence: one sentence, none, and a tie.

use tokio::time::{Duration, Instant};

use async_trait::async_trait;
use liam_store::EmbedError;

use super::*;

const DIMS: usize = 4;

fn axis(index: usize) -> Vec<f32> {
    let mut vector = vec![0.0; DIMS];
    vector[index] = 1.0;
    vector
}

/// Embeds a sentence by the axis its first word names.
struct WordAxisEmbedder;

#[async_trait]
impl ContentEmbedder for WordAxisEmbedder {
    async fn embed(&self, text: &str) -> Result<Vec<f32>, EmbedError> {
        let axis_of = match text.split_whitespace().next() {
            Some("zero") => 0,
            Some("one") => 1,
            _ => 2,
        };
        Ok(axis(axis_of))
    }
}

/// The text `write` chooses, or `None` when it chooses none.
async fn text_of(members: &[Member<'_>]) -> Option<String> {
    match write(&WordAxisEmbedder, members, far_deadline())
        .await
        .unwrap()
    {
        Written::Sentence(chosen) => Some(chosen.text),
        Written::NoSentence => None,
        Written::DeadlineReached => panic!("the deadline is far away"),
    }
}

fn far_deadline() -> Instant {
    Instant::now() + Duration::from_secs(3600)
}

fn candidate(member_id: &str, position: usize, text: &str, vector: Vec<f32>) -> Candidate {
    Candidate {
        member_id: member_id.to_string(),
        position,
        text: text.to_string(),
        vector,
    }
}

#[tokio::test]
async fn a_one_sentence_cluster_is_summarised_by_that_sentence() {
    // Arrange
    let vector = axis(0);
    let members = [Member {
        id: "a",
        vector: &vector,
        text: "zero is all there is.",
    }];

    // Act
    let summary = text_of(&members).await;

    // Assert
    assert_eq!(summary.as_deref(), Some("zero is all there is."));
}

#[tokio::test]
async fn an_empty_cluster_has_no_summary() {
    // Arrange
    let members: [Member<'_>; 0] = [];

    // Act
    let summary = text_of(&members).await;

    // Assert
    assert_eq!(summary, None);
}

#[tokio::test]
async fn a_cluster_with_no_sentence_has_no_summary() {
    // Arrange
    let vector = axis(0);
    let members = [Member {
        id: "a",
        vector: &vector,
        text: "  \n ",
    }];

    // Act
    let summary = text_of(&members).await;

    // Assert
    assert_eq!(summary, None);
}

#[tokio::test]
async fn the_sentence_nearest_the_centroid_wins() {
    // Arrange
    let near = axis(0);
    let also_near = axis(0);
    let far = axis(1);
    let members = [
        Member {
            id: "a",
            vector: &near,
            text: "one is far away. zero is at the centre.",
        },
        Member {
            id: "b",
            vector: &also_near,
            text: "zero agrees.",
        },
        Member {
            id: "c",
            vector: &far,
            text: "one differs.",
        },
    ];

    // Act
    let summary = text_of(&members).await;

    // Assert
    assert_eq!(summary.as_deref(), Some("zero is at the centre."));
}

#[test]
fn a_centroid_tie_goes_to_the_lowest_memory_id_whatever_the_order() {
    // Arrange
    let centre = axis(0);
    let candidates = [
        candidate("m-2", 0, "from two", axis(0)),
        candidate("m-1", 0, "from one", axis(0)),
        candidate("m-3", 0, "from three", axis(0)),
    ];

    // Act
    let chosen = nearest(&centre, &candidates).unwrap();

    // Assert
    assert_eq!(chosen.text, "from one");
}

#[test]
fn a_tie_inside_one_memory_goes_to_its_earlier_sentence() {
    // Arrange
    let centre = axis(0);
    let candidates = [
        candidate("m-1", 1, "second", axis(0)),
        candidate("m-1", 0, "first", axis(0)),
    ];

    // Act
    let chosen = nearest(&centre, &candidates).unwrap();

    // Assert
    assert_eq!(chosen.text, "first");
}

#[test]
fn sentences_split_on_stops_followed_by_space_and_on_line_breaks_not_inside_numbers() {
    // Arrange
    let text = "Version 3.5 ships. Does it work? Yes!\nA line without a stop";

    // Act
    let found = sentences(text);

    // Assert
    assert_eq!(
        found,
        [
            "Version 3.5 ships.",
            "Does it work?",
            "Yes!",
            "A line without a stop"
        ]
    );
}

#[test]
fn a_sentence_whose_similarity_is_not_a_number_never_wins() {
    // Arrange
    let centre = axis(0);
    let candidates = [
        candidate("m-1", 0, "broken", vec![f32::NAN; DIMS]),
        candidate("m-2", 0, "sound", axis(1)),
    ];

    // Act
    let chosen = nearest(&centre, &candidates).unwrap();

    // Assert
    assert_eq!(chosen.text, "sound");
}

#[tokio::test]
async fn the_chosen_sentence_carries_its_own_vector() {
    // Arrange
    let vector = axis(0);
    let members = [Member {
        id: "a",
        vector: &vector,
        text: "zero is all there is.",
    }];

    // Act
    let written = write(&WordAxisEmbedder, &members, far_deadline())
        .await
        .unwrap();

    // Assert
    assert_eq!(
        written,
        Written::Sentence(Chosen {
            text: "zero is all there is.".to_string(),
            vector: axis(0),
        })
    );
}

#[tokio::test]
async fn a_deadline_that_has_passed_stops_the_cluster_before_it_embeds() {
    // Arrange
    let vector = axis(0);
    let members = [Member {
        id: "a",
        vector: &vector,
        text: "zero is one. zero is two.",
    }];

    // Act
    let written = write(&WordAxisEmbedder, &members, Instant::now())
        .await
        .unwrap();

    // Assert
    assert_eq!(written, Written::DeadlineReached);
}
