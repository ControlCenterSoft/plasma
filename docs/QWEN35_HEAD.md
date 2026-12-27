# Bounded final normalization and selected output logits

`plasma/qwen35_head.py` accepts distinct qwen35moe GGUF files, one supplied
final hidden vector per model and one to 32 selected output token IDs for
each. It checks F32/F16 final RMSNorm weights in a shared `ModelPool`,
releases that phase, and reads only one verified output row per active model
in each subsequent shared RAM window. F32, F16, Q4_0, Q8_0, Q5_K, Q6_K
and IQ4_XS row arithmetic uses the bounded CPU matrix reference.
The logical staged-weight RAM peak is the maximum of the norm phase and
the one-row-per-model phase. Python vectors are outside this weight budget.

The read-only probe supplies deterministic synthetic final hidden vectors
and explicitly requested candidate token IDs:

```bash
python -m benchmarks.real_head first.gguf second.gguf \
  --ids-a 0,1,1000 --ids-b 0,1,1000 --epsilon 1e-6
```

The two-file and three-file fixtures use an independent scalar oracle for
selected logits and verify isolation, bounded windows, varied candidate
counts, invalid IDs, file aliases, changed files and nonfinite weights.
The separate real-checkpoint probe validates selected bytes and CPU
arithmetic but has no independent full-checkpoint oracle.

This is the terminal model phase **only when supplied a genuine final
hidden state**. The probe's hidden vectors are synthetic; it does not
execute a transformer layer, score the whole vocabulary, perform argmax,
produce tokens or use GPU inference kernels. Its parallel windows are
shared loading demands, not a physical I/O speedup measurement. The
10-point complete reader and 15-point concurrent inference gates stay
open until end-to-end numerical and hardware evidence exists.
