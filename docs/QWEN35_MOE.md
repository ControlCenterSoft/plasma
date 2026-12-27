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

This subgraph takes an already prepared hidden vector. It does not run
embedding, normalization, attention, the gated recurrent branch, residuals,
KV cache or next-token sampling. It does not establish parity with an
independent real-checkpoint MoE forward, and it does not perform GPU math.
The 10-point full-model reader and 15-point concurrent-inference gates remain
open; this is a twelfth unscored integration check, not a percent increase.
