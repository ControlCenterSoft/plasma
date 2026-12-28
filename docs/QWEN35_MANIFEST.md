# Complete qwen35moe tensor inventory

`plasma.qwen35_manifest.inspect_qwen35` validates every tensor name and shape
in one indexed GGUF file. It checks embedding/output compatibility, contiguous
layers, exclusive recurrent or attention layouts, shared and routed expert
shapes, and exact known payload spans. An unknown or malformed tensor fails
the inventory before any weight payload is read. It does **not** establish
correct layer math, tensor decoding, token generation or inference parity.

`pair_layer_footprints` pairs all layer numbers across two or more distinct
files and computes a size lower bound for each window. It does not choose
which tensors to upload, reserve memory, hash weights or prove placement.
Run the read-only probe on a host with both files:

```bash
python -m benchmarks.qwen35_manifest first.gguf second.gguf --hardware
```

On 27 December 2026, two installed checkpoints each exposed **733 exact
tensor spans**, **40 layers**, **30 recurrent layers**, **10 attention layers**
and **256 routed experts**. Their exact tensor bytes totalled 55,820,473,344;
the largest pair of same-index layers contained 1,391,392,256 bytes.
At that instant, 49,948,692,480 bytes of RAM were available and the CUDA
driver reported 1,292,304,384 free VRAM bytes. Thus full weight co-residency
had a known shortfall of **4,579,476,480 bytes** before KV cache, runtime
state, transfer buffers and other overhead. A later snapshot will differ.
No paired layer exceeded the *sum* of those free budgets; that is only a
necessary size bound, not proof it can be placed or executed.

The first file's tensor encodings were F32 and Q8_0. The second also contains
Q5_K and Q6_K. Bounded CPU row arithmetic now handles these formats and can
walk one selected 3D expert subgraph per file. It still cannot run the
complete model graph, model-specific weighted routing or token generation.
The inventory's `cpu_row_unsupported_types` now shares the CPU matrix
format list, avoiding the earlier stale report that labeled Q5_K and Q6_K
unsupported after their decoders were added. An empty unsupported list
does not imply a complete forward pass.
The complete 10-point reader gate requires a forward graph, all needed
weight decoding and generated-token parity with a separate oracle. The
15-point concurrent inference gate additionally needs two real models
decoding under one shared budget. Both remain open.
