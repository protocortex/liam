# ADR-0016: arctic-embed-m-v2.0 is the only embedder

- **Status:** Accepted. Supersedes in part [ADR-0013](0013-arctic-default-embedder-and-reranker-off.md) and [ADR-0012](0012-llama-cpp-default-embedder-and-hardware-support.md): arctic stays the embedder, and the other embedders they kept selectable are removed.
- **Note, 2026-11-20:** llama.cpp no longer runs generation in the daemon, see [ADR-0019](0019-remove-the-local-generation-model.md).
- **Note, 2026-12-11:** superseded in part by [ADR-0021](0021-model-free-by-default.md): an embedder is no longer always present. Decision 1 stays, so arctic is still the only embedder. Decision 4 changes: the daemon does not refuse a store built with arctic when it runs with `embedder.provider = "none"`, and the fingerprint check applies only when an embedder is configured.
- **Date created:** 2026-11-19
- **Date modified:** 2026-12-11

## Context

ADR-0013 made Snowflake arctic-embed-m-v2.0 (int8 ONNX, CPU) the default
embedder and kept the others selectable: Qwen3-Embedding-0.6B on llama.cpp (Q8_0
and F16), Qwen3 on candle, BGE-M3 on candle, and seven small ONNX models.

- **Quality and cost.** On English, Portuguese and Spanish, arctic matched or
  beat Qwen3 Q8. It answers a query in about 8 ms against 37 ms, and its file is
  311 MB against about 640 MB.
- **Not the default.** The alternatives were not the default, and the owner
  chose to keep one embedder. They stayed in the code only because ADR-0013
  left them selectable.
- **Cost to test.** Removing them raised line coverage from 95.69% to 96.47%
  and cut the missed lines from 2,766 to 2,214. Of the 30 `#[ignore]`d tests,
  7 existed only for the deleted embedders, and each needed a model download.
- **A heavy build.** The candle models pull in candle and its GPU crates, which
  the one remaining embedder does not use.

The owner decided on 2026-11-19 that the daemon is lighter with one model.

## Considered Alternatives

### Keep the alternatives selectable (effort: none)

- Trade-offs: keeps Arabic and Chinese quality for the one user who might want
  it. Keeps the untested loaders, the multi-GB tests, candle in the build, and
  a device setting that only the alternatives read. Rejected.

### Keep one alternative, Qwen3 Q8 on llama.cpp (effort: S)

- Trade-offs: a single fallback for Arabic and Chinese. llama.cpp stays in the
  build for generation, so the cost is its loader, its tests and a 640 MB
  download nobody asked for. Rejected for the same reason as the rest: no user.

### Remove every embedder but arctic (effort: M, chosen)

- Trade-offs: deletes four loaders, the ONNX model table and the device code
  that only they used. Arabic and Chinese quality drops.

## Decision

1. **Arctic is the only embedder.** The loader keeps what makes it safe: the
   pinned revision, size and sha256 checks, the `query: ` prefix, the cut from
   768 to the configured width with a new normalisation, and one text per model
   call.
2. **`embedder.model` stays as a key, and only the arctic id or no key loads.**
   Any other value stops the daemon and the `liam` commands at config load. The
   message names the value, says arctic is the only embedder since this
   version, and says to delete the line.
3. **`embedder.device` is removed.** An old `device` line is ignored and logs one
   warning at start, because it only tuned the removed backends and stopping on
   it would help nobody.
4. **The fingerprint check stays as it was.** A store built with another
   embedder is refused with the `liam rebuild` message.
5. **candle and the `cuda` feature leave the build.** The Metal probe that
   `auto` used now asks llama.cpp, which still runs generation. `liam eval
   retrieval` and `liam eval embedder` lose `--model` and `--device`, and
   `liam devices` stops reporting an embedder device.

## Consequences

- **One model.** One loader, one set of tests, one download of 311 MB.
- **A smaller build.** candle, its GPU kernels and the crates only they pulled in
  are gone from the dependency tree.
- **Weaker Arabic and Chinese.** Qwen3 was better on both. Arabic and Chinese
  users get lower quality than they would have had.
- **A breaking change for operators who named another model.** `liamd` and
  `liam` stop at start with a message until the line is deleted, and a store
  built with another embedder needs `liam rebuild`.
- **A way back.** A second embedder can return through a new ADR, with the
  numbers in ADR-0013 as the bar to beat.

## Measured limits and the width decision

Two facts were measured after this decision and are recorded here.

1. **Cross-language recall through the fused query is weaker than same-language recall.** On a held-out set of 48 cross-language questions (8 for each direction among en, pt and es, each with 3 distractors) over a 444-memory store, hit@8 was 0.500, which is 24 of 48, measured through the production recall path (query text through `lexical_text`, a pool of `candidate_pool(8)` candidates, then the first 8 hits). The vector arm alone ranks the gold fact at or near 1. The cause is the text arm in fusion, which pulls same-language distractors above the gold fact, and not the embedding. Two experiments did not justify a change to production ranking: a width of 768, and a text arm with a lower weight and a filter on common words. The ignored test `retrieval_eval::crosslingual_baseline::tests::cross_language_recall_meets_the_baseline` pins the measured hit@8 as a floor and runs in the model-tests workflow. Correction, 2026-12-02: the cause was the depth of each search arm before fusion (three times the pool), not the text arm itself, and cutting each arm to the query's `k` raised hit@8 to 0.938, which is 45 of 48. The floor is 44 of 48: the x86 Linux CI runner measures 44 of 48 and Apple Silicon 45 of 48, because the ONNX math differs slightly between the two.
2. **The width stays 384.** Widths of 256, 384, 512 and 768 measured equal on the 72-case cross-language set by plain cosine, with hit@8 of 1.000 at every width. Multilingual nDCG@10 at 256 is en 0.959, pt 0.956 and es 0.928, against 0.959, 0.968 and 0.925 at 384. A width of 768 costs 1.78 times the disk and 1.5 times the query time. 384 is kept because it is the default every existing store is written at, and a width change needs `liam rebuild`.
