# ADR-0021: LIAM is model-free by default

- **Status:** Proposed. If accepted, supersedes in part [ADR-0016](0016-arctic-is-the-only-embedder.md), [ADR-0019](0019-remove-the-local-generation-model.md) and [ADR-0020](0020-arctic-is-the-only-model.md), as set out in Decision 6. Their status stays as it is until the owner accepts this ADR.
- **Date created:** 2026-12-10
- **Date modified:** 2026-12-10

**Choices for review**

1. New installs default to `embedder.provider = "none"`. Rejected: keep arctic as the required default.
2. Existing configs keep their provider on upgrade. Rejected: switch every install to model-free.
3. Arctic-embed-m-v2.0 stays the only optional embedder. Rejected: add other embedders back.
4. Three runtime profiles: `model-free`, `hybrid`, `adaptive`. Rejected: one on/off switch.
5. ONNX Runtime and fastembed become an optional build feature, and the release build keeps it on. Rejected: a second, model-free release artifact.
6. Embedding stays in process for now. Rejected: move all embedding to the optional sidecar now.
7. Recommended: the profile key is `embedder.profile = "model-free" | "hybrid" | "adaptive"`, tied to `provider`. Rejected: profiles inferred from `provider` alone. Cost: two keys must agree, so the loader needs a conflict check.
8. Recommended: the code default and the shipped file both change to `none`, and `liam upgrade` first writes `provider = "local"` into an existing config with no provider line. Rejected: change only the shipped file. Cost: `liam upgrade` must edit user config files.
9. Recommended: say that the release build keeps ONNX on, and that the build-portability gain applies only to the no-feature build. Rejected: dismiss a second, model-free release artifact. Cost of that artifact: one more build job and one more tap formula variant.

## Context

The owner's roadmap (`docs/specs/2026-12-09-layered-intelligence-and-memory-roadmap.md` section 3.1, priority P0) says the daemon needs a model, although the storage core does not need a model.

- **The build needs a model runtime.** `liam-daemon` depends on `liam-model` without a feature gate (`crates/daemon/Cargo.toml:26`). `liam-model` depends on `fastembed` (`crates/model/Cargo.toml:15`), which brings ONNX Runtime.
- **The default config loads the model.** The shipped config sets `provider = "local"` (`crates/daemon/src/default_config.toml:150`). The daemon builds an embedder slot at start and either loads arctic or starts a background download (`crates/daemon/src/main.rs:299-312`, `crates/daemon/src/models.rs:221-235`).
- **No way to say "no embedder".** `build_embedder_for` accepts only `"local"` and `"mock"` and fails on anything else (`crates/daemon/src/models.rs:185-194`). The mock embedder makes synthetic vectors and is not for production.
- **Other features lean on vectors.** Entity pages, semantic dedup, summaries and tiering use embeddings, as the roadmap says (`docs/specs/2026-12-09-layered-intelligence-and-memory-roadmap.md` section 3.1). Entity pages carry no model-written text, but the builder drops near-duplicate mentions by comparing their stored vectors (`crates/daemon/src/entity_page.rs:45-50`, `crates/daemon/src/entity_page.rs:69-71`).

[ADR-0016](0016-arctic-is-the-only-embedder.md) removed the other embedders. [ADR-0019](0019-remove-the-local-generation-model.md) and [ADR-0020](0020-arctic-is-the-only-model.md) removed the generative models. That left one model, but a required one. The owner now wants a user to install, start, write, search, consolidate and recover without a model download, and to opt in to semantic search when they want it. This also makes later cross-platform builds simpler, because ONNX Runtime is the heavy native part.

## Considered Alternatives

### Keep arctic as the required default (effort: none)

- Trade-offs: no change and no risk to current users. Every install still pays for ONNX Runtime, a 311 MB download (see ADR-0016) and idle model memory, even for keyword and graph use. Cross-platform builds keep the ONNX burden. Rejected.

### Add other embedders back (effort: L)

- Trade-offs: better Arabic and Chinese quality for a few users. It brings back the loaders, multi-GB tests and heavy dependencies that [ADR-0016](0016-arctic-is-the-only-embedder.md) removed, and it does not make LIAM model-free. Rejected for the reasons in ADR-0016.

### Move all embedding to the optional sidecar now (effort: L)

- Trade-offs: the core never links ONNX Runtime. It needs the sidecar contract and a client crate first, and neither exists. It would also break users who run arctic in process today. Rejected for now. The roadmap keeps the sidecar for generative inference and training (`docs/specs/2026-12-09-layered-intelligence-and-memory-roadmap.md` section 4), and a new ADR can revisit this.

### Default to model-free, keep arctic as an optional in-process embedder (effort: M, chosen)

- Trade-offs: new users get a light install. Semantic search needs one opt-in step. Daemon code must handle an absent embedder everywhere it now assumes one.

## Decision

1. **New installs default to `embedder.provider = "none"`.** Both the code default (`crates/daemon/src/config.rs:971` asserts `"local"` today) and the shipped `crates/daemon/src/default_config.toml:150` change to `none` (recommended, for the owner to accept or change). Rejected: change only the shipped file, because a config with no provider line would then silently differ between code and file. Cost: `liam upgrade` must edit user configs, as decision 2 says. With `none`, LIAM loads no ONNX Runtime, reads no model weights and downloads nothing. Writes need no embedding. Search uses the deterministic strategies.
2. **Existing configs keep their provider on upgrade.** A config that already sets `provider = "local"` keeps it. Before the default flips, `liam upgrade` writes an explicit `provider = "local"` into an existing config that has no provider line, so no current user changes behaviour. The upgrade step ships in the same release as the flip (#484). Vectors already stored stay readable while the daemon runs model-free.
3. **Arctic-embed-m-v2.0 stays the only optional embedder.** The pinned revision, size and sha256 checks from ADR-0016 stay. `embedder.model` and the fingerprint check do not change for `local`.
4. **Three runtime profiles.**
   - `model-free`: no ONNX Runtime and no model weights. This is `provider = "none"`.
   - `hybrid`: deterministic search plus optional semantic retrieval. The model loads at start.
   - `adaptive`: the model loads on first use and unloads when idle.
   - The profile key is `embedder.profile = "model-free" | "hybrid" | "adaptive"` (recommended, for the owner to accept or change). `model-free` implies `provider = "none"`. `hybrid` and `adaptive` imply `provider = "local"`. Rejected: infer the profile from `provider` alone, because `hybrid` and `adaptive` would then be indistinguishable. Cost: two keys must agree, so the loader needs a conflict check.
   - `adaptive` is new work under #476. [ADR-0015](0015-load-the-llm-on-first-use-and-unload-it-when-idle.md) built lazy load and idle unload for the generation model, which [ADR-0019](0019-remove-the-local-generation-model.md) removed, so nothing for the embedder exists to reuse.
5. **ONNX Runtime and fastembed become an optional build feature.** The release build keeps the feature on, so a user can opt in without reinstalling. A build without the feature supports only `none`, and a config that asks for `local` stops at load with a message that names the missing feature.
6. **What this supersedes in part, once accepted.**
   - [ADR-0016](0016-arctic-is-the-only-embedder.md): the premise that an embedder is present. Decision 1 stays, so arctic remains the only embedder. Decision 4 changes: the daemon does not refuse a store built with arctic when the daemon runs with `none`, and the fingerprint check applies only when an embedder is configured.
   - [ADR-0019](0019-remove-the-local-generation-model.md): Decision 6 and the consequence "the daemon holds one model". The `liam fetch-models` command is gone (`crates/daemon/src/bin/liam.rs:1419-1427`), and the daemon fetches the embedder in the background only when `embedder.provider` is `local` (`crates/daemon/src/main.rs:299-312`). The daemon holds zero models under `none`.
   - [ADR-0020](0020-arctic-is-the-only-model.md): Decision 1, "The daemon runs the embedder and nothing else". It now runs the embedder only when the provider is `local`. Decision 3 (extractive summaries) and decision 2 (rules-only extraction) stay and become the only path under `none`.
   - Nothing else in those three ADRs changes. Their status and notes stay as they are until the owner accepts this ADR.
7. **Implementation is M1, issues #476 to #484 (`docs/specs/2026-12-09-layered-intelligence-and-memory-roadmap.md` section 5, Milestone 1).** #476 adds the provider and profiles, #477 the build feature, #478 writes without embeddings, #479 start without a download, #480 deterministic entity pages and summaries, #481 exact dedup, #482 consolidation, rebuild and recovery, #483 feedback without tiering, and #484 the new-install default. Release 0.2 is the target in the roadmap (`docs/specs/2026-12-09-layered-intelligence-and-memory-roadmap.md` section 9).

## Consequences

- **A light default.** A new install has no model download and no ONNX Runtime at run time.
- **Semantic search needs an opt-in.** A new user sees keyword and graph results until they set `provider = "local"`. Recall quality for fuzzy paraphrase drops in the default.
- **A feature flag in the build.** CI must build and test both with and without the feature. The release build keeps ONNX on, so the build-portability gain applies only to the no-feature build. The release artifact stays one file with the feature on, so its size does not shrink.
- **A second release artifact is possible, at a cost.** A model-free release build would give users a small binary with no ONNX Runtime. It costs one more build job and one more tap formula variant. This ADR does not recommend it now, and the owner can add it later.
- **Mixed behaviour in one store.** A store with vectors can run model-free, and new writes then have no vector. Moving back to `local` needs a way to fill the gap. M1 (#478, #482) decides how.
- **Docs and tests change.** Defaults in the docs, the config reference and the install guide change.
- **A way back.** A new ADR can restore arctic as the default, or move embedding to the sidecar.

## Deferred to M1

This ADR did not check these claims. The named issue owns each one.

- Dedup depends on embeddings beyond entity pages (#481).
- Summaries depend on embeddings (#480).
- Tiering depends on embeddings (#483).
- How the loader tells a missing `provider` line from the default, and how `liam upgrade` writes the explicit line (#484).
