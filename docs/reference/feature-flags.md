# Feature flags

[Back to the docs index](../README.md)

LIAM has few build flags. LIAM is model-free by default, and arctic is opt-in at run time. libSQL storage
and Leiden community detection are part of every build. Arctic is the only model,
and no code in the build calls out to a model provider.

- `onnx` (`liam-model`, `liam-daemon`, on by default): the in-process arctic embedder
  (arctic-embed-m-v2.0 on the ONNX runtime, through fastembed) behind `embedder.provider = "local"`.
  Build with `--no-default-features` for a binary that links no model runtime. It serves model-free under
  `provider = "none"`, and `provider = "local"` fails at start with an error that names the feature.

The other flag:

- `test-support` (`liam-store`, `liam-log`): constructors and fixtures that
  tests in other crates use. They stay out of a release build so production code
  cannot mint a recorded value it did not read from the store or the log.

The mock embedder is not a build flag. It is a runtime choice
(`provider = "mock"`) that tests and dev use.
