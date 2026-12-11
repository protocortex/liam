// SPDX-License-Identifier: Apache-2.0
//! The summary writer: a cluster's summary is the one sentence of its members
//! whose embedding lies nearest the centroid of the members' own embeddings.
//! The text is quoted from the memories, so a summary never says more than
//! they do. Under the model-free profile the sentence nearest the centroid of
//! the members' TF-IDF word weights is chosen instead, and no summary embedding
//! is stored.

use tokio::time::Instant;

use liam_daemon::lexical::WordVectors;
use liam_store::ContentEmbedder;

use super::tree::Features;

/// Stored with each summary as the writer that produced it.
pub const WRITER_ID: &str = "extractive-nearest-centroid";
/// Stored with each summary as the version of the writer's rules.
pub const WRITER_VERSION: &str = "extractive-v1";
/// The writer that picks by word weights where no embedder is available.
pub const WORDS_WRITER_ID: &str = "extractive-nearest-tfidf-centroid";
pub const WORDS_WRITER_VERSION: &str = "extractive-words-v1";

/// A member of a cluster: a memory, or the summary of a lower level.
pub struct Member<'a> {
    pub id: &'a str,
    /// The embedding the store holds for the member.
    pub vector: &'a [f32],
    pub text: &'a str,
}

/// One sentence of a member, with its own embedding.
#[derive(Debug, Clone, PartialEq)]
pub struct Candidate {
    pub member_id: String,
    /// Place of the sentence in its member, which settles a tie inside one member.
    pub position: usize,
    pub text: String,
    pub features: Features,
}

/// The sentences of `text`. A sentence ends at `.`, `!` or `?` followed by
/// white space or the end of the text, or at a line break.
pub fn sentences(text: &str) -> Vec<String> {
    let mut found = Vec::new();
    let mut current = String::new();
    let mut chars = text.chars().peekable();
    while let Some(c) = chars.next() {
        if c == '\n' {
            push_trimmed(&mut found, &mut current);
            continue;
        }
        current.push(c);
        let ends = matches!(c, '.' | '!' | '?') && chars.peek().is_none_or(|n| n.is_whitespace());
        if ends {
            push_trimmed(&mut found, &mut current);
        }
    }
    push_trimmed(&mut found, &mut current);
    found
}

fn push_trimmed(found: &mut Vec<String>, current: &mut String) {
    let trimmed = current.trim();
    if !trimmed.is_empty() {
        found.push(trimmed.to_string());
    }
    current.clear();
}

/// A candidate's similarity to the centre, with a value that is not a number
/// ranked last.
fn ranked(centre: &Features, candidate: &Candidate) -> f32 {
    let similarity = centre.similarity(&candidate.features);
    if similarity.is_finite() {
        similarity
    } else {
        f32::NEG_INFINITY
    }
}

/// The candidate nearest `centroid`. Equal distances go to the lowest member
/// id, then the earliest sentence.
pub fn nearest<'a>(centroid: &Features, candidates: &'a [Candidate]) -> Option<&'a Candidate> {
    candidates
        .iter()
        .map(|candidate| (ranked(centroid, candidate), candidate))
        .min_by(|(left, a), (right, b)| {
            right
                .total_cmp(left)
                .then_with(|| a.member_id.cmp(&b.member_id))
                .then_with(|| a.position.cmp(&b.position))
        })
        .map(|(_, candidate)| candidate)
}

/// The sentence a summary quotes, with its embedding when it was chosen by one.
#[derive(Debug, Clone, PartialEq)]
pub struct Chosen {
    pub text: String,
    pub vector: Option<Vec<f32>>,
}

/// How writing one cluster's summary ended.
#[derive(Debug, PartialEq)]
pub enum Written {
    Sentence(Chosen),
    /// The cluster holds no sentence.
    NoSentence,
    /// The run's deadline passed before every sentence was embedded.
    DeadlineReached,
}

/// The sentence of `members` nearest their centroid. The deadline is checked
/// before each sentence is embedded, since a large cluster embeds many.
///
/// # Errors
///
/// Fails when a sentence cannot be embedded.
pub async fn write(
    embedder: &dyn ContentEmbedder,
    members: &[Member<'_>],
    deadline: Instant,
) -> anyhow::Result<Written> {
    let dense: Vec<Features> = members
        .iter()
        .map(|member| Features::Dense(member.vector.to_vec()))
        .collect();
    let Some(centre) = Features::centroid(&dense) else {
        return Ok(Written::NoSentence);
    };
    let mut candidates = Vec::new();
    for member in members {
        for (position, text) in sentences(member.text).into_iter().enumerate() {
            if Instant::now() >= deadline {
                return Ok(Written::DeadlineReached);
            }
            let vector = embedder.embed(&text).await.map_err(|error| {
                anyhow::anyhow!("could not embed a sentence of {}: {error}", member.id)
            })?;
            candidates.push(Candidate {
                member_id: member.id.to_string(),
                position,
                text,
                features: Features::Dense(vector),
            });
        }
    }
    let chosen = nearest(&centre, &candidates).map(|candidate| Chosen {
        text: candidate.text.clone(),
        vector: match &candidate.features {
            Features::Dense(vector) => Some(vector.clone()),
            Features::Words(_) => None,
        },
    });
    Ok(chosen.map_or(Written::NoSentence, Written::Sentence))
}

/// A member of a cluster as the words writer reads it.
#[derive(Clone)]
pub struct WordMember<'a> {
    pub id: &'a str,
    pub text: &'a str,
}

/// The sentence of `members` nearest the TF-IDF centroid of their sentences,
/// or `None` when they hold no sentence. The weights are fitted on the
/// cluster's own sentences, so the same members always give the same text.
pub fn write_words(members: &[WordMember<'_>]) -> Option<String> {
    let sentences_of: Vec<(&str, Vec<String>)> = members
        .iter()
        .map(|member| (member.id, sentences(member.text)))
        .collect();
    let all: Vec<&String> = sentences_of
        .iter()
        .flat_map(|(_, sentences)| sentences)
        .collect();
    let words = WordVectors::fit(&all);
    let candidates: Vec<Candidate> = sentences_of
        .iter()
        .flat_map(|(id, sentences)| {
            let words = &words;
            sentences
                .iter()
                .enumerate()
                .map(move |(position, text)| Candidate {
                    member_id: (*id).to_string(),
                    position,
                    text: text.clone(),
                    features: Features::Words(words.vector(text)),
                })
        })
        .collect();
    // Summed in text order: float addition is not associative, and member ids
    // must not be able to move a near tie.
    let mut by_text: Vec<&Candidate> = candidates.iter().collect();
    by_text.sort_by(|a, b| a.text.cmp(&b.text));
    let centre = Features::centroid(by_text.into_iter().map(|candidate| &candidate.features))?;
    nearest(&centre, &candidates).map(|candidate| candidate.text.clone())
}

#[cfg(test)]
mod tests;
