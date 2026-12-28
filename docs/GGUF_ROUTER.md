# Bounded expert-router logits

`plasma.gguf_router.route_expert_candidates` reads one layer's
`ffn_gate_inp.weight` tensor from **two or more distinct GGUF files**. It
verifies only selected whole rows, then evaluates their raw linear logits
against one finite input vector per model under one shared logical RAM
budget. It orders logits from highest to lowest, breaking exact ties by
smaller expert ID. The result includes every raw logit and the selected
top-k IDs. Three-file synthetic tests cover different selections, ties and
more verified bytes in total than fit in the active RAM budget.

For two installed Qwen35 GGUF checkpoints, run a read-only probe:

```sh
python -m benchmarks.real_router_probe first.gguf second.gguf \
  --layer 0 --top-k 2
```

The probe uses one deterministic dense input vector and validates the whole
tensor inventory before streaming. Its recorded run evaluated 256 router
rows per file in 128 shared windows, scheduled lookahead for 127 windows,
and verified 4,194,304 weight bytes under a 65,536-byte logical RAM budget.
The first file's top two IDs were 69 and 205; the second file's were 102
and 69. All 256 logits in each file were nonzero. An independent one-off
calculation read the F32 rows directly with `struct.unpack_from` and used
`math.fsum` for each dot product. It reproduced every one of the 512 logits
and both top-k rankings, with maximum absolute differences below 5e-15.
The files were read only; model weights were not transferred.

With `--execute-top-one`, the probe feeds each file's highest-ranked ID
into the existing selected-expert CPU subgraph. This is a sequential
diagnostic composition with separate bounded staging phases, not a weighted
multi-expert model layer. On the recorded dense input, the first model's
chosen expert 69 produced 2048 nonzero output values. The second model's
chosen expert 102 produced an all-zero output despite a nonzero router
score. Follow-up read-only scans found its entire layer-0 selected-expert
down tensor (184,549,376 bytes) contains only zero bytes. Its selected
gate also had zero IQ4_XS base scales in all 4,096 quantized blocks; this
checkpoint cannot qualify as a two-model inference oracle on this layer.
See [bounded MoE execution](QWEN35_MOE.md) for additional layer-5 evidence.

These are **raw candidate scores**, not an architecture-specific MoE
forward pass. GGUF tensor shape alone does not establish whether the model
normalizes, scales or otherwise weights its selected experts. The router
by itself does not execute expert gate/up/down, shared experts, recurrent state,
attention, KV cache or token generation. Its scheduled lookahead count is
not a physical I/O speedup measurement. The check is unscored in the
milestone report; full-model reading and concurrent inference remain open.
