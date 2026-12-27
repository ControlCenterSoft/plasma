# Shard-aware GGUF capacity preflight

Large GGUF checkpoints can occupy multiple files. A shard is part of one
model, not another model. The bounded directory reader now recognizes
`split.no` (unsigned 16-bit), `split.count` (unsigned 16-bit) and
`split.tensors.count` (signed 32-bit) metadata. A later shard may omit the
architecture value. A complete merged file with a retained zero split count
is treated as one file after its declared tensor count is checked. The capacity
preflight accepts an **ordered tuple** of
all shard paths as one model:

```python
model_capacity(("first.gguf", (
    "candidate-00001-of-00002.gguf",
    "candidate-00002-of-00002.gguf")), ram_available, gpu_available)
```

The command-line equivalent is in [capacity preflight](MODEL_CAPACITY.md).
The tool checks numbering, count, matching directory and filename family,
duplicate tensor names, declared total tensor count, metadata type and
distinct file identities. Missing or inconsistent shards fail before a
two-model capacity result is reported. It reads tensor directories, not
weights. Exact supported tensor payloads form only a **necessary** lower
bound; opaque quantization spans are separate. A zero shortfall does not
prove that a placement or a model inference schedule is feasible.

This is not a multi-file executor. Tokenizer parsing, CPU arithmetic,
CUDA kernels, KV state and language-model decoding are not validated for a
new architecture by this preflight. The checks are unscored and do not
change the published readiness percentage.
