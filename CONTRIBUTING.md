# Contributing to liam

This project follows the standard protocortex contribution rules. Start here:

- **[.github/CONTRIBUTING-RULES.md](.github/CONTRIBUTING-RULES.md)**: DCO, CLA, commit conventions, PR process, and the code style baseline (SPDX headers, dependency policy, commit signing). These rules are shared across all protocortex repos.
- **[README](README.md)**: project description and a quickstart. Build and test commands are in [Build and test](docs/development/build-and-test.md).
- **[SECURITY.md](SECURITY.md)**: vulnerability disclosure process.

## Project-Specific Notes

No project-specific notes beyond the baseline rules. See [Build and test](docs/development/build-and-test.md) for build and test commands.

## Project-Specific Code Style

No project-specific code style rules beyond the baseline. See [.github/CONTRIBUTING-RULES.md](.github/CONTRIBUTING-RULES.md#code-style-baseline) for SPDX header, dependency policy, and commit signing requirements.

## Project-Specific Tests

See [Build and test](docs/development/build-and-test.md) for test commands and coverage expectations.

## Git hooks

This repo ships a `pre-push` hook in `hooks/`. It runs `cargo fmt --all --check` and `cargo deny check`,
and it blocks the push if either fails. It needs `cargo-deny` on your PATH:

```
cargo install cargo-deny --locked
```

Install the hook once after cloning. The symlink keeps your git config unchanged:

```
ln -sf ../../hooks/pre-push .git/hooks/pre-push
```

Do not set `core.hooksPath` for this. It replaces git's whole hook directory, so any personal hooks in
the global directory stop firing for this repo.
