// SPDX-License-Identifier: Apache-2.0
//! Paired bootstrap of the mean change between two runs over the same questions.

use rand_chacha::rand_core::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;

const DRAWS: usize = 10_000;
/// The 2.5th and 97.5th percentiles, in thousandths.
const LOW_PER_MILLE: usize = 25;
const HIGH_PER_MILLE: usize = 975;
const PER_MILLE: usize = 1000;

/// The observed mean change and the 95% percentile interval around it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(in crate::retrieval_eval) struct Interval {
    pub mean: f64,
    pub low: f64,
    pub high: f64,
}

/// `None` when there is no question to compare. Panics if the slices differ in length.
pub(super) fn paired_bootstrap(before: &[f64], after: &[f64], seed: u64) -> Option<Interval> {
    assert_eq!(
        before.len(),
        after.len(),
        "both runs must score the same questions"
    );
    if before.is_empty() {
        return None;
    }
    let changes: Vec<f64> = before.iter().zip(after).map(|(b, a)| a - b).collect();
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mut means: Vec<f64> = (0..DRAWS)
        .map(|_| resampled_mean(&changes, &mut rng))
        .collect();
    means.sort_unstable_by(f64::total_cmp);
    Some(Interval {
        mean: mean(&changes),
        low: percentile(&means, LOW_PER_MILLE),
        high: percentile(&means, HIGH_PER_MILLE),
    })
}

fn mean(values: &[f64]) -> f64 {
    values.iter().sum::<f64>() / values.len() as f64
}

fn resampled_mean(changes: &[f64], rng: &mut ChaCha8Rng) -> f64 {
    let n = changes.len();
    let total: f64 = (0..n)
        .map(|_| changes[(rng.next_u64() % n as u64) as usize])
        .sum();
    total / n as f64
}

/// Nearest-rank percentile of an ascending, non-empty slice.
fn percentile(sorted: &[f64], per_mille: usize) -> f64 {
    let rank = ((sorted.len() - 1) * per_mille + PER_MILLE / 2) / PER_MILLE;
    sorted[rank]
}

#[cfg(test)]
mod tests {
    use super::*;

    const SEED: u64 = 11;

    #[test]
    fn equal_scores_give_a_zero_interval() {
        // Arrange
        let scores = [0.2, 0.5, 0.9, 0.0];

        // Act
        let interval = paired_bootstrap(&scores, &scores, SEED).unwrap();

        // Assert
        assert_eq!(
            interval,
            Interval {
                mean: 0.0,
                low: 0.0,
                high: 0.0
            }
        );
    }

    #[test]
    fn a_constant_change_gives_that_change_on_all_three() {
        // Arrange
        const CHANGE: f64 = 0.1;
        const TOLERANCE: f64 = 1e-9;
        let before: Vec<f64> = (0..50).map(|i| f64::from(i) / 100.0).collect();
        let after: Vec<f64> = before.iter().map(|b| b + CHANGE).collect();

        // Act
        let interval = paired_bootstrap(&before, &after, SEED).unwrap();

        // Assert
        assert!((interval.mean - CHANGE).abs() < TOLERANCE, "{interval:?}");
        assert!((interval.low - CHANGE).abs() < TOLERANCE, "{interval:?}");
        assert!((interval.high - CHANGE).abs() < TOLERANCE, "{interval:?}");
    }

    #[test]
    fn changes_of_mixed_sign_with_mean_zero_give_an_interval_around_zero() {
        // Arrange
        let before = [0.5; 6];
        let after = [0.7, 0.3, 0.6, 0.4, 0.9, 0.1];

        // Act
        let interval = paired_bootstrap(&before, &after, SEED).unwrap();

        // Assert
        assert!(interval.mean.abs() < 1e-9, "{interval:?}");
        assert!(interval.low < 0.0 && 0.0 < interval.high, "{interval:?}");
    }

    #[test]
    fn a_steady_gain_over_470_noisy_questions_has_a_lower_bound_above_zero() {
        // Arrange
        const QUESTIONS: usize = 470;
        const GAIN: f64 = 0.05;
        let before = vec![0.5; QUESTIONS];
        // The noise cycles through -0.2..=0.2 and sums to zero over 470 questions.
        let after: Vec<f64> = (0..QUESTIONS)
            .map(|i| 0.5 + GAIN + ((i % 5) as f64 - 2.0) * 0.1)
            .collect();

        // Act
        let interval = paired_bootstrap(&before, &after, SEED).unwrap();

        // Assert
        assert!((interval.mean - GAIN).abs() < 1e-9, "{interval:?}");
        assert!(interval.low > 0.0, "{interval:?}");
        assert!(interval.low < interval.mean && interval.mean < interval.high);
    }

    #[test]
    fn the_same_seed_gives_the_same_interval() {
        // Arrange
        // Many distinct changes, so that a different seed would move the bounds.
        let before = vec![0.5; 40];
        let after: Vec<f64> = (0..40).map(|i| f64::from(i * i % 37) / 37.0).collect();

        // Act
        let first = paired_bootstrap(&before, &after, SEED).unwrap();
        let second = paired_bootstrap(&before, &after, SEED).unwrap();

        // Assert
        assert_eq!(first, second);
    }

    #[test]
    fn no_questions_give_no_interval() {
        // Act
        let interval = paired_bootstrap(&[], &[], SEED);

        // Assert
        assert_eq!(interval, None);
    }
}
