// SPDX-License-Identifier: Apache-2.0
//! Whether a fixture test checks the committed data or regenerates it. Pure and
//! std only, so a unit-test module in another target can include it by path.

/// The environment variable that asks a fixture test to regenerate.
pub const REGENERATE_VAR: &str = "LIAM_REGENERATE_FIXTURES";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Decision {
    Check,
    Regenerate,
    Refuse,
}

/// Reads the values of `LIAM_REGENERATE_FIXTURES` and `CI`, not the process
/// environment, so a test never has to set a variable.
pub fn regen_decision(regen: Option<&str>, ci: Option<&str>) -> Decision {
    match (regen, ci) {
        (Some("1"), Some(_)) => Decision::Refuse,
        (Some("1"), None) => Decision::Regenerate,
        _ => Decision::Check,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_unset_variable_checks_whatever_ci_says() {
        // Arrange
        let ci_values = [None, Some(""), Some("true")];

        for ci in ci_values {
            // Act
            let decision = regen_decision(None, ci);

            // Assert
            assert_eq!(decision, Decision::Check, "ci = {ci:?}");
        }
    }

    #[test]
    fn a_value_other_than_one_checks() {
        // Arrange
        let regen = Some("0");

        // Act
        let decision = regen_decision(regen, None);

        // Assert
        assert_eq!(decision, Decision::Check);
    }

    #[test]
    fn one_without_ci_regenerates() {
        // Arrange
        let regen = Some("1");

        // Act
        let decision = regen_decision(regen, None);

        // Assert
        assert_eq!(decision, Decision::Regenerate);
    }

    #[test]
    fn one_with_ci_set_refuses() {
        // Arrange
        let regen = Some("1");

        // Act
        let decision = regen_decision(regen, Some("true"));

        // Assert
        assert_eq!(decision, Decision::Refuse);
    }
}
