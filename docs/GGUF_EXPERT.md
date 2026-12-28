# Selected expert subgraphs from two GGUF checkpoints

`plasma.gguf_index.GGUFIndex.block_expert_rows` selects one expert's whole
rows from an exact 3D GGUF tensor. Its dimensions are (input columns,
output rows per expert, expert slots). It hashes just the selected slice;
`ModelPool` verifies the digest again when it reads the file. The original
bounded CPU matrix reference supports F32, F16, Q4_0, Q8_0, Q5_K, Q6_K
and IQ4_XS.
Unknown or unsupported encodings fail before the subgraph starts hashing
the selected rows. Each matrix window has at most 4096 elements.

`plasma.gguf_expert.execute_selected_experts` accepts two or more distinct
file indexes, expert IDs and input vectors with matching widths. It streams
the complete **selected** gate, up and down expert matrices in verified
windows under one logical RAM budget. It computes the CPU SwiGLU result
`down(silu(gate(x)) * up(x))` for each model and reports window and byte
counts. Only selected experts are decoded. Unit tests use independently
computed outputs from two synthetic files, including unselected invalid
weights and unsupported-type rejection.

For two installed Qwen35 GGUF checkpoints, a read-only probe is:

```sh
python -m benchmarks.real_expert_forward first.gguf second.gguf \
  --layer 5 --expert-a 0 --expert-b 1
```

The recorded host run traversed 512 two-model row windows, scheduled
lookahead for 511 windows, verified 5,013,504 selected weight bytes and
used a 26,112-byte logical RAM budget. The first expert produced 2048
nonzero output values. The second produced an all-zero output; inspection
found zero-quantized gate and down tensors at that layer in the second file.
This does not establish whether the file is faulty or whether its weights
are intentionally sparse. The selected tensors are read only. The probe
reports the zero output as a degenerate selected expert, so it cannot serve
as a two-checkpoint numerical parity oracle. In the first five layers of
that checkpoint the expert down tensor is Q5_K. The new bounded CPU decoder
can execute one of these selected experts; the layer-0 probe with expert 155
in the second file traversed another 512 windows and 5,177,344 selected
bytes. Its gate and up activations were nonzero, while its final output was
zero. The selected down matrix had zero quantization scales across the
inspected expert. This observation does not establish a general cause for
all experts or layers. A separate nonzero Q5_K shared-expert row and a
nonzero Q6_K output row matched an installed independent decoder on sampled
coefficients and dot products. The synthetic two-file tests include
nonzero Q5_K and Q6_K down-matrix outputs.

The separate `benchmarks.real_expert_rows` command verifies a task-priority
RAM/VRAM switch for one selected row from each real file on a CUDA device.
The complete expert arithmetic above is CPU only; its 511 scheduled
lookahead windows are not a measured physical I/O speedup. Neither probe
executes MoE routing, attention, the recurrent path, KV cache or token
generation. They do not award the full-model reader or concurrent inference
milestones. The [bounded router-logit path](GGUF_ROUTER.md) can provide
candidate expert IDs from the same layer, but this still lacks model-specific
weighted MoE execution.
