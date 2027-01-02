# ADR-0026 Quality Report

- **Date:** 2026-12-30
- **Checked:** the decision record and its blueprint, against `origin/main` at the v0.2.2 roadmap update.

## Quality Gate Result

| Phase | Verdict | Rounds |
|---|---|---|
| Fact-check | PASS | 8 |
| Adversarial review | PASS | 8 (FAIL in 1, 2 and 6) |
| Test review | WARN, no blocking finding | 8 (FAIL in 1 to 7) |

The fact-check ran inline with shell commands. Two read-only agents did the reviews. The last round of all three covers the same text.

## Blocking findings, all fixed

1. The new record variant broke three exhaustive matches that WU-1 did not list.
2. After a rollback, the previous version would have run a delete for a named project in `default`.
3. A rollback would have removed such a delete request with no copy of it.
4. The default Keychain account and the default file locations had no test.
5. Several verification commands ran none of the tests they were meant to run, and one new test file was not declared.
6. No test proved that a tool has no project argument, that the docs carry the required warnings, or that a record keeps its project through compaction and the archive.
7. The lineage key was not named in the identity tests. Its default form was already pinned in `crates/store/src/graph/tiers/lineage.rs`.

## Open points for the implementation

None of these blocks the plan. Each work unit takes its own points before its pull request.

- **WU-1, WU-4:** assert that an edge has the project of its source node.
- **WU-3:** open the v0.2.0 store through `committed_copy()`, and name the database from before the change that the migration test uses.
- **WU-6:** assert that each duplicate group holds ids of one project and that both memories stay live.
- **WU-7:** `covers_plain` (`crates/daemon/src/delete_job/target.rs:50`) splits off the project and compares it. A plain record of Alice in `a` refuses a delete in `a`, and does not refuse one in `b`.
- **WU-7:** `undone_deletes` leaves out the jobs that `reopen_deletes` drops. A change of the trait also touches `upgrade.rs`, `upgrade/tests.rs` and `deletion.rs`.
- **WU-7:** test a log whose version 9 records are all of project `b`, with a pending delete in `a`. The job reopens.
- **WU-7, WU-9, WU-11:** assert file mode 0600.
- **WU-14:** the docs say that `dropped-delete-jobs.json` keeps the names in the requests until the user deletes the saved folder, and that a binary swap by hand needs the snapshot.

## Declined

- A test of the roadmap wording. It is a one-time text edit that the owner reviews.
- Refusing `default` as a project name. Every client without a token uses that project.
