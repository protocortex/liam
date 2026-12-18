# ADR-0025 Quality Report

## Gate checklist

- fact-check: PASS (round 2, inline). All referenced paths and citations exist.
- adversarial: WARN (round 2). Round 1 gaps are closed. The six round 2 findings are applied to the ADR and blueprint after the snapshot.
- test-review: WARN (round 2). Open points are applied to the blueprint after the snapshot.

## Applied after the last review

- Both axes of `as_of` and `known_at` use the rule `instant < floor`.
- Stage 1 drops the vector and ANN entry only. Text and FTS entries stay.
- A store table records compacted ids. Replay writes it. A tombstone prunes it.
- Expiry is rejected while encryption is on.
- `closed_compact_after_days = 0` is rejected.

## Open items

- WU-0 measures stage 1 saving. A small saving drops WU-2 and amends the ADR.
- ADR 0009 is an untracked owner draft and needs an amendment.
