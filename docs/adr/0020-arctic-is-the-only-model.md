# ADR-0020: arctic is the only model

- **Status:** Accepted. Supersedes in part [ADR-0019](0019-remove-the-local-generation-model.md) where it keeps the extraction sidecar and hosted summaries, [ADR-0015](0015-load-the-llm-on-first-use-and-unload-it-when-idle.md) where it covers model use by extraction, and ADR-0007 (bitemporal facts and sidecar extraction, not yet in `docs/adr/`) where it describes sidecar extraction with a model.
- **Note, 2026-12-11:** superseded in part by [ADR-0021](0021-model-free-by-default.md): decision 1, "The daemon runs the embedder and nothing else", changes. The daemon runs the embedder only when `embedder.provider` is `local`. Decisions 2 and 3 stay, and they are the only path under `none`.
- **Date created:** 2026-12-04
- **Date modified:** 2026-12-11

## Context

[ADR-0016](0016-arctic-is-the-only-embedder.md) made arctic the only embedder and
[ADR-0019](0019-remove-the-local-generation-model.md) removed the in-process
generation model. Two other model paths stayed:

- **The extraction sidecar.** A separate `llama-server` program, downloaded by
  `liam fetch-models`, with its own GGUF model. It is off by default.
- **Hosted providers.** The `[hosted]` section sent extraction and summary work
  to a hosted model through a privacy gate.

The owner decided that arctic is the only model in LIAM, for v0.2.0, the first
stable release. No hosted or local generative model remains in code or config.

## Considered Alternatives

### Keep the sidecar and hosted providers as options (effort: none)

- Trade-offs: two more model paths to test, document and secure, for features
  that are off by default. Rejected.

### Keep hosted providers and remove only the local sidecar (effort: M)

- Trade-offs: keeps a network path and a privacy gate for opt-in users. The
  owner wants no generative model at all. Rejected.

### Remove every generative model, and extract and summarise without one (effort: L, chosen)

- Trade-offs: extraction runs its rules pass only, and a cluster summary is the
  sentence nearest the centroid. Quality is lower than a model would give.

## Decision

1. **Arctic is the only model.** The daemon runs the embedder and nothing else.
2. **Extraction is rules only.** The rules pass stays. The model pass does not.
3. **Cluster summaries are extractive.** Each summary is the sentence nearest the
   cluster centroid.
4. **The sidecar, the hosted layer and their config are removed.** This covers
   `llama-server`, the GGUF download in `liam fetch-models`, the R10 harness and
   the `[hosted]` section. A removed key stops the config load and the error
   names the key.
5. **Earlier ADRs are superseded where they describe these paths.** ADR-0019
   (sidecar untouched, hosted summaries), ADR-0015 (model use by extraction) and
   ADR-0007 (sidecar extraction) carry a note that points here.

## Consequences

- **One model.** One download, one loader, one set of tests, no network call for
  model work.
- **Lower extraction and summary quality.** Rules find fewer facts than a model,
  and an extractive summary is a quote, not a rewrite.
- **A breaking change for operators who set hosted or sidecar keys.** They stop
  the config load until the keys are deleted.
- **Old files stay on disk.** `~/.liam/models` may hold a sidecar GGUF. LIAM no
  longer reads it, and the user may delete it.
- **A way back.** A generative model can return through a new ADR.
