// SPDX-License-Identifier: Apache-2.0
//! Word similarity without a model: TF-IDF vectors over the words of a set of
//! texts, so two texts can be compared where no embedder is available.

use std::collections::BTreeMap;

/// Shortest word that counts as a term.
pub const MIN_TERM_CHARS: usize = 2;

/// A text as weights by term, in term order so the same text always gives the
/// same vector.
pub type SparseVector = BTreeMap<String, f32>;

/// The lowercased words of `text`, split on anything that is not a letter or
/// a digit.
pub fn terms(text: &str) -> Vec<String> {
    text.to_lowercase()
        .split(|c: char| !c.is_alphanumeric())
        .filter(|word| word.chars().count() >= MIN_TERM_CHARS)
        .map(str::to_string)
        .collect()
}

/// Term weights fitted on a set of texts.
pub struct WordVectors {
    idf: BTreeMap<String, f32>,
    unseen_idf: f32,
}

/// Smoothed inverse document frequency: a term in every text still weighs
/// above zero, and a term in no text weighs the most.
fn smoothed_idf(texts: usize, texts_with_term: usize) -> f32 {
    ((1.0 + texts as f32) / (1.0 + texts_with_term as f32)).ln() + 1.0
}

impl WordVectors {
    /// Fits on `texts`. The same texts in any order give the same weights.
    pub fn fit<S: AsRef<str>>(texts: &[S]) -> Self {
        let mut document_counts: BTreeMap<String, usize> = BTreeMap::new();
        for text in texts {
            let mut seen = terms(text.as_ref());
            seen.sort_unstable();
            seen.dedup();
            for term in seen {
                *document_counts.entry(term).or_default() += 1;
            }
        }
        let idf = document_counts
            .into_iter()
            .map(|(term, count)| (term, smoothed_idf(texts.len(), count)))
            .collect();
        Self {
            idf,
            unseen_idf: smoothed_idf(texts.len(), 0),
        }
    }

    /// The TF-IDF vector of `text`.
    pub fn vector(&self, text: &str) -> SparseVector {
        let mut vector = SparseVector::new();
        for term in terms(text) {
            let weight = self.idf.get(&term).unwrap_or(&self.unseen_idf);
            *vector.entry(term).or_default() += weight;
        }
        vector
    }
}

fn norm(vector: &SparseVector) -> f32 {
    vector.values().map(|w| w * w).sum::<f32>().sqrt()
}

/// The cosine similarity of `a` and `b`, 0 when either has no length.
pub fn cosine(a: &SparseVector, b: &SparseVector) -> f32 {
    let dot: f32 = a
        .iter()
        .filter_map(|(term, weight)| b.get(term).map(|other| weight * other))
        .sum();
    let (norm_a, norm_b) = (norm(a), norm(b));
    if norm_a == 0.0 || norm_b == 0.0 {
        return 0.0;
    }
    (dot / (norm_a * norm_b)).min(1.0)
}

/// The mean of `vectors`, empty for no vector.
pub fn centroid(vectors: &[SparseVector]) -> SparseVector {
    let mut sum = SparseVector::new();
    for vector in vectors {
        for (term, weight) in vector {
            *sum.entry(term.clone()).or_default() += weight;
        }
    }
    for weight in sum.values_mut() {
        *weight /= vectors.len() as f32;
    }
    sum
}

#[cfg(test)]
mod tests;
