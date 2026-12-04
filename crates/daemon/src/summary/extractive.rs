// SPDX-License-Identifier: Apache-2.0
//! The summary writer: a cluster's summary is the one sentence of its members
//! whose embedding lies nearest the centroid of the members' own embeddings.
//! The text is quoted from the memories, so a summary never says more than
//! they do.

use tokio::time::Instant;

use liam_store::ContentEmbedder;

/// Stored with each summary as the writer that produced it.
pub const WRITER_ID: &str = "extractive-nearest-centroid";
/// Stored with each summary as the version of the writer's rules.
pub const WRITER_VERSION: &str = "extractive-v1";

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
    pub vector: Vec<f32>,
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

/// The mean of `vectors`, or `None` when there are none.
pub fn centroid<'a>(vectors: impl IntoIterator<Item = &'a [f32]>) -> Option<Vec<f32>> {
    let mut sum: Vec<f32> = Vec::new();
    let mut count = 0_usize;
    for vector in vectors {
        if sum.is_empty() {
            sum = vec![0.0; vector.len()];
        }
        for (total, value) in sum.iter_mut().zip(vector) {
            *total += value;
        }
        count += 1;
    }
    (count > 0).then(|| sum.into_iter().map(|total| total / count as f32).collect())
}

/// Cosine similarity, with a value that is not a number ranked last.
fn cosine(a: &[f32], b: &[f32]) -> f32 {
    let dot: f32 = a.iter().zip(b).map(|(x, y)| x * y).sum();
    let norm = |v: &[f32]| v.iter().map(|x| x * x).sum::<f32>().sqrt();
    let denominator = norm(a) * norm(b);
    let similarity = if denominator == 0.0 {
        0.0
    } else {
        dot / denominator
    };
    if similarity.is_finite() {
        similarity
    } else {
        f32::NEG_INFINITY
    }
}

/// The candidate nearest `centroid`. Equal distances go to the lowest member
/// id, then the earliest sentence.
pub fn nearest<'a>(centroid: &[f32], candidates: &'a [Candidate]) -> Option<&'a Candidate> {
    candidates
        .iter()
        .map(|candidate| (cosine(centroid, &candidate.vector), candidate))
        .min_by(|(left, a), (right, b)| {
            right
                .total_cmp(left)
                .then_with(|| a.member_id.cmp(&b.member_id))
                .then_with(|| a.position.cmp(&b.position))
        })
        .map(|(_, candidate)| candidate)
}

/// The sentence a summary quotes, with its embedding.
#[derive(Debug, Clone, PartialEq)]
pub struct Chosen {
    pub text: String,
    pub vector: Vec<f32>,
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
    let Some(centre) = centroid(members.iter().map(|member| member.vector)) else {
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
                vector,
            });
        }
    }
    Ok(
        nearest(&centre, &candidates).map_or(Written::NoSentence, |candidate| {
            Written::Sentence(Chosen {
                text: candidate.text.clone(),
                vector: candidate.vector.clone(),
            })
        }),
    )
}

#[cfg(test)]
mod tests;
