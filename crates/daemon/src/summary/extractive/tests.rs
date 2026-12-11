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
        features: Features::Dense(vector),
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
    let centre = Features::Dense(axis(0));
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
    let centre = Features::Dense(axis(0));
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
    let centre = Features::Dense(axis(0));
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
            vector: Some(axis(0)),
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

fn word_member<'a>(id: &'a str, text: &'a str) -> WordMember<'a> {
    WordMember { id, text }
}

fn word_candidate(member_id: &str, position: usize, text: &str) -> Candidate {
    let words = WordVectors::fit(&[text]);
    Candidate {
        member_id: member_id.to_string(),
        position,
        text: text.to_string(),
        features: Features::Words(words.vector(text)),
    }
}

#[test]
fn the_words_writer_quotes_the_sentence_nearest_the_tfidf_centroid() {
    // Arrange
    let members = [
        word_member(
            "a",
            "The deploy pipeline builds the release image. Lunch is at noon.",
        ),
        word_member("b", "The deploy pipeline pushes the release image."),
        word_member("c", "The release image goes through the deploy pipeline."),
    ];

    // Act
    let text = write_words(&members);

    // Assert
    let text = text.unwrap();
    assert!(text.contains("release image"), "{text}");
    assert_ne!(text, "Lunch is at noon.");
}

#[test]
fn the_words_writer_gives_the_same_text_for_the_same_members_in_any_order() {
    // Arrange
    let forward = [
        word_member("a", "Deploys run nightly. The pipeline builds the image."),
        word_member("b", "The pipeline builds the image for staging."),
        word_member("c", "Staging gets the image from the pipeline."),
    ];
    let backward = [forward[2].clone(), forward[1].clone(), forward[0].clone()];

    // Act
    let first = write_words(&forward);
    let second = write_words(&backward);

    // Assert
    assert!(first.is_some());
    assert_eq!(first, second);
}

#[test]
fn the_words_writer_has_no_summary_for_members_without_a_sentence() {
    // Arrange
    let members = [word_member("a", "  \n "), word_member("b", "")];

    // Act
    let text = write_words(&members);

    // Assert
    assert_eq!(text, None);
}

#[test]
fn a_word_centroid_tie_goes_to_the_lowest_memory_id_then_the_earlier_sentence() {
    // Arrange
    let centre = word_candidate("m-0", 0, "alpha beta").features;
    let candidates = [
        word_candidate("m-2", 0, "alpha beta"),
        word_candidate("m-1", 1, "alpha beta"),
        word_candidate("m-1", 0, "alpha beta"),
    ];

    // Act
    let chosen = nearest(&centre, &candidates).unwrap();

    // Assert
    assert_eq!((chosen.member_id.as_str(), chosen.position), ("m-1", 0));
}
