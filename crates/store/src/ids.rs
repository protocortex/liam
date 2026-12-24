// SPDX-License-Identifier: Apache-2.0
//! Opaque identifiers and millisecond time.

use serde::{Deserialize, Serialize};

const MILLIS_PER_DAY: i64 = 86_400_000;

/// Milliseconds since the Unix epoch.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub struct Millis(pub i64);

/// Sentinel end of an open interval (2100-01-01 UTC).
pub const FOREVER: Millis = Millis(4_102_444_800_000);

/// Sentinel start of an interval with no known beginning, for a statement that
/// gives an end but no start ("lived in Perth until 2020").
pub const BEGINNING: Millis = Millis(i64::MIN);

impl Millis {
    pub fn now() -> Self {
        let ms = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_millis() as i64)
            .unwrap_or(0);
        Millis(ms)
    }

    /// A duration of `days` expressed in milliseconds, for retention windows.
    /// Saturates instead of wrapping, so a huge window never becomes a small one.
    pub fn days(days: i64) -> Self {
        Millis(days.saturating_mul(MILLIS_PER_DAY))
    }

    /// The UTC day this instant falls in, as days since the epoch.
    pub fn day_number(self) -> i64 {
        self.0.div_euclid(MILLIS_PER_DAY)
    }

    /// The first instant of UTC day `day`, counted from the epoch.
    pub fn start_of_day(day: i64) -> Self {
        Self::days(day)
    }
}

macro_rules! branded_id {
    ($name:ident) => {
        #[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
        pub struct $name(String);

        impl $name {
            pub fn new() -> Self {
                Self(ulid::Ulid::generate().to_string())
            }
            pub fn from_raw(raw: impl Into<String>) -> Self {
                Self(raw.into())
            }
            pub fn as_str(&self) -> &str {
                &self.0
            }
        }

        impl Default for $name {
            fn default() -> Self {
                Self::new()
            }
        }
    };
}

branded_id!(NodeId);
branded_id!(EdgeId);
branded_id!(FactId);

/// Characters of a node id that `recall` renders and `relate` resolves back.
///
/// 13, not git's 7, because a ULID is not uniform random at the front: its
/// first 10 characters are a 48-bit millisecond timestamp, so prefixes cluster
/// by write time instead of spreading. Measured, 7 characters are shared by
/// every node written within 32.8 seconds and 10 by every node written within
/// the same millisecond. 13 keeps all 10 timestamp characters and adds 3 from
/// the random half, which drops the collision rate for 8 writes landing in one
/// millisecond from 100% at 10 characters to 0.08%, for one extra token.
/// ADR-0001 Amendment 3 carries the full measurement.
pub const HANDLE_LEN: usize = 13;

impl NodeId {
    /// The client-facing handle for this id.
    ///
    /// Counts characters rather than slicing bytes: `from_raw` validates
    /// nothing, so a non-ASCII id must not panic here.
    pub fn handle(&self) -> &str {
        match self.0.char_indices().nth(HANDLE_LEN) {
            Some((byte, _)) => &self.0[..byte],
            None => &self.0,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_huge_day_count_saturates_instead_of_wrapping_negative() {
        // Arrange
        let days = i64::MAX;

        // Act
        let window = Millis::days(days);

        // Assert
        assert_eq!(window, Millis(i64::MAX));
    }
}
