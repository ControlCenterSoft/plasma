# Bounded Qwen35 token-embedding lookup

`plasma/qwen35_embedding.py` takes distinct GGUF v3 files and one sequence
of token IDs per file. It accepts two to eight models, at most 32 token IDs
per model, a width up to 4096 and F32, F16, Q4_0, Q8_0 or IQ4_XS rows.
Each wave hashes and stages only one complete row per active model in a
shared `ModelPool`. Independent workers can read different files at the
same time. The selected bytes are checked again on staging and leased for
the CPU decoder. After a wave, the lease ends before the next rows are
admitted, so the logical staged-weight RAM budget is one row per model.
Python output vectors are not included in that weight budget.

The read-only CLI first applies each file's own byte-level BPE tokenizer and
checks that the vocabulary size matches the embedding row count:

```bash
python -m benchmarks.real_embeddings first.gguf second.gguf \
  --text-a 'Hello' --text-b 'Привет'
```

It reports token IDs, vector widths, nonzero counts, checked selected bytes
and bounded RAM usage; it does not print the vectors or input text. Unit
fixtures independently check F32, F16, Q4_0, Q8_0 and IQ4_XS coefficients,
two and three model isolation, token order, variable lengths, invalid IDs,
unsupported encodings and changed-file rejection.

This is the input lookup to a future layer graph. It does **not** evaluate
attention, recurrent state, the MoE residual, output projection or a model
token. The CLI has no independent numerical oracle for entire real-file
embedding vectors. `parallel_row_windows` counts two or more concurrent
model demands, not measured physical I/O overlap. This check is unscored:
the 10-point full-model reader gate and 15-point concurrent inference gate
remain open until end-to-end numerical and hardware evidence exists.
