// SPDX-License-Identifier: Apache-2.0
//! Word similarity: case and accent folding, order independence and the
//! empty cases.

use super::*;

fn score(texts: &[&str], a: &str, b: &str) -> f32 {
    let words = WordVectors::fit(texts);
    cosine(&words.vector(a), &words.vector(b))
}

#[test]
fn the_same_words_in_other_case_and_punctuation_score_one() {
    // Arrange
    let (a, b) = ("Caf\u{e9} opened", "caf\u{c9} OPENED!");

    // Act
    let similarity = score(&[a, b], a, b);

    // Assert
    assert_eq!(similarity, 1.0);
}

#[test]
fn texts_with_no_shared_word_score_zero() {
    // Arrange
    let (a, b) = ("alpha beta", "gamma delta");

    // Act
    let similarity = score(&[a, b], a, b);

    // Assert
    assert_eq!(similarity, 0.0);
}

#[test]
fn the_same_texts_in_any_order_give_the_same_vectors_and_scores() {
    // Arrange
    let texts = ["red fox jumps", "red dog sleeps", "blue fox sleeps"];
    let reversed = [texts[2], texts[1], texts[0]];

    // Act
    let (forward, backward) = (WordVectors::fit(&texts), WordVectors::fit(&reversed));

    // Assert
    for text in texts {
        assert_eq!(forward.vector(text), backward.vector(text));
    }
    assert_eq!(
        cosine(&forward.vector(texts[0]), &forward.vector(texts[1])),
        cosine(&backward.vector(texts[0]), &backward.vector(texts[1])),
    );
}

#[test]
fn only_punctuation_scores_zero_without_a_panic() {
    // Arrange
    let texts = ["?!...", "--"];

    // Act
    let similarity = score(&texts, texts[0], texts[1]);

    // Assert
    assert_eq!(similarity, 0.0);
}

#[test]
fn a_term_shorter_than_the_minimum_is_dropped() {
    // Act
    let found = terms("a I go, ok");

    // Assert
    assert_eq!(found, ["go", "ok"]);
}

#[test]
fn a_word_in_every_text_weighs_less_than_one_in_a_single_text() {
    // Arrange
    let words = WordVectors::fit(&["common rare", "common other"]);

    // Act
    let vector = words.vector("common rare");

    // Assert
    assert!(vector["common"] < vector["rare"]);
}

#[test]
fn the_centroid_is_the_mean_of_the_vectors() {
    // Arrange
    let a = SparseVector::from([("x".to_string(), 2.0)]);
    let b = SparseVector::from([("x".to_string(), 4.0), ("y".to_string(), 2.0)]);

    // Act
    let mean = centroid(&[a, b]);

    // Assert
    assert_eq!(
        mean,
        SparseVector::from([("x".to_string(), 3.0), ("y".to_string(), 1.0)])
    );
    assert!(centroid(&[]).is_empty());
}
