# Bounded Qwen35 sparse feed-forward subgraph

`plasma.qwen35_moe.execute_qwen35_moe_subgraph` evaluates one layer's
router, top-k selected experts and sigmoid-gated shared expert for two or
more distinct GGUF files. The GGUF spans are hashed and rechecked while
staged. Within each phase, both files share one logical RAM limit, and
the next paired row window may load while the current one is leased.
Each selected expert phase releases its pool before the next phase; peak
logical staging budget is the maximum phase budget, not the sum of all
weights read. Other Python arrays and the OS cache are not included in
this bound.

Selected weights are `exp(logit - max(selected_logits))` divided by their
sum. This is equivalent to softmax over all experts followed by renormalizing
the top-k, without depending on the unselected probabilities. Equal raw
logits select the lower expert ID first. The shared gate applies a sigmoid
to a separate linear row; its SwiGLU output is added after routed aggregation.
The formula and expected tensor layout were checked against the public
[Qwen3.5 MoE implementation](https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen3_5_moe/modeling_qwen3_5_moe.py).
The Plasma code is independently authored.

`tests/test_qwen35_moe.py` uses three small files and an independent scalar
oracle for selected experts, tie order, weights, shared gate and final
outputs. A second case checks extreme logits, a malformed shared tensor
and a hardlink alias. Other tests cover row decoding and bounds. An optional
read-only diagnostic on installed model files is:

```sh
python -m benchmarks.real_router_probe first.gguf second.gguf \
  --layer 0 --top-k 8 --execute-moe
```

The top-k count is explicit; validate it against the checkpoint's model
configuration. The diagnostic recomputes the raw router in its existing
report, so its I/O tally in `bounded_moe_subgraph` includes a second router
pass. It does not imply physical GPU overlap.

On two installed checkpoints with `--top-k 8`, the read-only layer-0 run
visited 4,737 paired windows, scheduled lookahead in 4,727 of them and
verified 50,806,784 bytes under a 65,536-byte peak logical staging budget.
The first file had nonzero routed and shared outputs; the second had a
nonzero shared output but all selected routed outputs were zero. Layer 5
also visited 4,737 windows and verified 49,332,224 bytes, with the same
zero-routed outcome for the second file. Both final MoE vectors were nonzero
because the shared expert contributed. This is not a two-model parity proof.

The second checkpoint needs qualification before it can serve as an
inference oracle. A full read-only scan found every one of the 184,549,376
bytes in its layer-0 `ffn_down_exps.weight` tensor zero. For selected
experts 102 (layer 0) and 146 (layer 5), all 4,096 IQ4_XS block
base scales in each gate tensor were zero. The layer-5 down tensor has
nonzero raw bytes overall, yet its selected expert 146 had zero base scales
in all 4,096 blocks. The published
[IQ4_XS layout](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-common.h)
stores the base scale in
the first two bytes of each 136-byte block; a zero base scale produces
zero decoded weights. This identifies a checkpoint data limitation for the
tested experts, without establishing how those bytes were produced. The
local file's full SHA-256 is
`ba3134879af7f6c163fd23aa24e6b691c4a7f8bc7c2c7e4cdb6db76656aa0e80`,
matching the [publisher's recorded digest](https://huggingface.co/groxaxo/Qwen3.6-35B-A3B-Abliterated-Heretic-GGUF/blob/932b284aaa77ead40f4762927c66cbdf1da953f7/Qwen3.6-35B-A3B-Abliterated-Heretic-IQ4_XS.gguf).
The zeros are present in that published file, not introduced by a local
truncated transfer. A different checkpoint still needs independent validation.

This subgraph takes an already prepared hidden vector. It does not run
embedding, normalization, attention, the gated recurrent branch, residuals,
KV cache or next-token sampling. It does not establish parity with an
independent real-checkpoint MoE forward, and it does not perform GPU math.
The 10-point full-model reader and 15-point concurrent-inference gates remain
open; this is a twelfth unscored integration check, not a percent increase.
