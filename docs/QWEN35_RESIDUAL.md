# Verified post-attention MoE residual phase

`plasma.qwen35_residual.execute_qwen35_post_moe` accepts two or more distinct
qwen35moe GGUF files and externally supplied vectors **after** the token
mixer/attention residual. It hashes and concurrently stages each model's
selected `post_attention_norm.weight` block in a shared RAM budget, checks
the bytes on staging, performs RMS normalization, calls the bounded selected
and shared expert MoE subgraph, then adds the original vector as the FFN
residual. Normalization supports exact F32 and F16 1D weights. A changed file,
wrong shape, nonfinite value or invalid epsilon fails before a result is
reported.

The epsilon is supplied explicitly by the caller. The implementation uses
`x / sqrt(mean(x²) + epsilon) * weight`; the caller must obtain the correct
model configuration value before interpreting a real output as model parity.
The synthetic numerical fixture compares two different files against an
independent direct arithmetic result and also checks three-model isolation.
Weight staging RAM is bounded per phase; Python vector allocations are not
included in the reported logical block budget.

On a host with two installed files, the read-only diagnostic is:

```bash
python -m benchmarks.real_post_moe first.gguf second.gguf \
  --layer 0 --top-k 1 --epsilon 1e-6
```

That command supplies deterministic **synthetic** input vectors. It reports
summary counts, verified bytes and bounded window totals, not a token or a
complete layer output. The preceding recurrent/attention branch, embedding,
LM head, KV state and GPU inference are absent. A real-checkpoint numerical
oracle has not validated the output. This check is unscored; it does not
change the published readiness percentage.
