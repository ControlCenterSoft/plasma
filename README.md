# Plasma

Plasma is an independent inference runtime for large language models, with an initial focus on efficient mixture-of-experts execution on constrained hardware.

## Design goals

- Correct, reproducible inference before optimization.
- Resource-aware scheduling across CPU, GPU, system memory and NVMe.
- Concurrent use of two or more LLMs, with task-dependent placement and
  background loading of their weights across RAM and GPU memory.
- Asynchronous expert loading with bounded memory usage.
- Fair scheduling for concurrent requests.
- Hardware-aware autotuning using measured latency and throughput.
- Explicit numerical-accuracy policies and benchmark reproducibility.

## Architecture roadmap

1. **Reference core:** model metadata, tensor operations, tokenizer, CPU reference path and correctness tests.
2. **Trace simulator:** deterministic event simulation, memory budgets, LRU baseline and adaptive scheduling policies.
3. **Accelerated execution:** CUDA backend and asynchronous transfers.
4. **Runtime:** request scheduling, expert placement, KV-cache management and OpenAI-compatible API.
5. **Optimization:** profiling, autotuning and regression benchmarks.

## Engineering principles

All source code must be independently authored. Technical decisions must be supported by original specifications, publicly available research or independently produced measurements. Track dependency licenses and provenance. Do not copy third-party implementation code or test fixtures.

Performance claims require a fixed model, workload, hardware profile, baseline, repeated measurements and correctness validation.

## Status

Research components exist for small CPU tensor operations, file integrity,
event simulation, residency accounting and parallel staging of verified blocks
from multiple models. Staging uses actual file reads and can call an injected
device-copy adapter. Request-lifetime pins protect concurrently staged models
from eviction while their bytes or device handles are in use. A synchronous
CUDA Driver API adapter has passed bounded transfer/readback checks on an
RTX 2080 Ti; it does not provide inference kernels. A small routed CPU reference
now evaluates selected file-backed experts from two models while their blocks
remain pinned in the shared pool. It is not a full LLM inference path.
A bounded, independently written GGUF v3 directory reader can locate and
integrity-check selected tensors, including opaque quantized spans, and read
bounded tokenizer metadata for two files. A separate original byte-level BPE
path handles explicit `gpt2`/`qwen2` and `gpt2`/`qwen35` vocabularies. It
matched an independently recorded set of 26 token-ID cases for each of two
real Qwen35 GGUF files; a separate 200-string probe also matched on one file.
This is bounded tokenizer parity, not a complete model decode or real-token
generation.
A bounded CPU reference evaluates selected F32, F16, Q4_0, Q8_0, Q5_K, Q6_K
and IQ4_XS GGUF matrices from verified host bytes. Whole-row selection can
read a small slice of a large tensor and hold rows from different checkpoints in the
shared pool. These quantized paths are bounded CPU references, not GPU inference
kernels. A selected-expert path also reads 3D gate/up/down rows for one expert
per model, then computes complete bounded CPU SwiGLU expert subgraphs under
one shared RAM limit. Speculative next-window reads can reclaim idle
host-only cache without evicting active or GPU-resident copies. Complete
model execution and real-token generation remain open work.
A bounded router-logit path evaluates the candidate scores of all experts
from two or more GGUF files and reports raw top-k IDs. Three-file synthetic
tests and a two-file real probe validate the row order and arithmetic. An
optional diagnostic sends each model's top ID to the selected-expert CPU
path. A separate bounded CPU reference now applies normalized top-k weights,
evaluates each selected expert and adds a sigmoid-gated shared expert for
two or more files. It is one feed-forward subgraph; recurrent state,
attention, the preceding attention residual and token generation remain to be
implemented. A separate bounded CPU phase adds the post-attention MoE
residual for externally supplied vectors.
An optional tiered request path can release a verified GPU block's host copy,
so two models can fit across RAM and VRAM even when their combined blocks do
not fit RAM alone. A synthetic two-block chunked transfer passed on the GPU;
GPU handles still require a future inference backend to perform arithmetic.
New admissions pause until all phases of a tiered batch are pinned, then
continue alongside its active request when memory is available.
Tiered requests may also wait for a busy model to release capacity using a
bounded timeout; permanent errors still fail promptly.
An optional verified chunk upload can stage a GPU block larger than the RAM
transfer buffer. The chunked path remains synchronous. If enough RAM is free,
host-only file reads now overlap
oversized device streams in the same multi-model request.
When a device reports free VRAM, admission also checks that estimate and
pending reservations; an optional safety headroom is configurable. This
cannot guarantee a later CUDA allocation will succeed.
An opt-in bounded page-locked CUDA path now permits two model staging workers
to enqueue uploads on separate nonblocking streams and only exposes handles
after stream completion. The default synchronous adapter remains available;
neither path provides a GPU inference kernel or a measured DMA speedup.

Run `python -m benchmarks.progress` for the current, test-gated milestone
percentage and its exact criteria. This is a planning metric, not a claim that
the product is ready to run real models. A live GPU adds five points and two
real tokenizer files can add a separate five points when they pass the
committed independent fixture. [Task-aware prefetch](docs/TASK_PLACEMENT.md)
chooses GPU preferences across multiple model workloads; see also
[progress and next gates](docs/PROGRESS.md).
The [two-model CPU reference](docs/REFERENCE_BATCH.md) describes the
end-to-end file, placement and arithmetic check and its limits.
See [GGUF index limits](docs/GGUF_INDEX.md) for the file-format subset.
See [GGUF numerical reference](docs/GGUF_MATRIX.md) for the supported matrix types.
See [selected expert execution](docs/GGUF_EXPERT.md) for the two-checkpoint
subgraph, read-only hardware probe and its observed checkpoint limitation.
See [bounded router logits](docs/GGUF_ROUTER.md) for multi-checkpoint top-k
selection and its numerical and architectural limits.
See [bounded MoE subgraph](docs/QWEN35_MOE.md) for selected and shared expert
aggregation, numerical tests and its remaining real-checkpoint oracle gap.
See [post-MoE residual](docs/QWEN35_RESIDUAL.md) for verified RMS norm
weights and the residual addition around that bounded CPU subgraph.
See [token embedding lookup](docs/QWEN35_EMBEDDING.md) for two or more
independent text-to-vector reads under a shared, bounded RAM budget.
See [selected final logits](docs/QWEN35_HEAD.md) for a bounded final-norm
and output-row CPU reference on externally supplied hidden vectors.
See [expert payload health](docs/GGUF_HEALTH.md) for a bounded, verified
read-only diagnostic of provably zero selected-expert tensors.
See [whole-model capacity preflight](docs/MODEL_CAPACITY.md) for an honest
read-only lower bound before attempting to place two or more GGUF checkpoints.
See [split GGUF preflight](docs/GGUF_SHARDS.md) for grouping every shard of
one checkpoint as one model; the index does not run that architecture.
See [qwen35moe structural inventory](docs/QWEN35_MANIFEST.md) for a complete
read-only graph directory check and paired-layer size bounds on two real
checkpoints; model execution remains unimplemented.
See [bounded weight windows](docs/STREAMING.md) for a request-scoped path
through multiple model blocks when their total exceeds RAM plus VRAM. It can
prefetch the next window's verified host bytes, reclaiming idle RAM cache if
needed. This does not perform GPU inference or generate tokens.
The optional `python -m benchmarks.real_gguf_rows` command verifies two
selected rows from separate local GGUF files, with GPU transfer/readback when
`--hardware` is supplied. With `--hardware --tier-switch`, it keeps one row
from each real model resident and reverses which row occupies VRAM when the
task priority changes. It does not perform language-model inference.
See [tokenizer limits](docs/TOKENIZER.md) for the tested text path.
See [exclusive tier placement](docs/TIERED_TASKS.md) for memory limits.
See [chunked transfer limits](docs/CHUNKED_DEVICE.md) for the upload path.

On an authorized NVIDIA GPU host, run `python -m benchmarks.cuda_smoke` to
verify two independent file-backed transfers and byte-for-byte readback.
Run `python -m benchmarks.progress --hardware` there to repeat that check
and count its five-point milestone if it succeeds.
See [CUDA adapter limits](docs/CUDA_DEVICE.md) before treating its output as
hardware evidence.
The recorded bounded result and its exact limits are in
[hardware validation](docs/HARDWARE_VALIDATION.md).
The [F32 CUDA arithmetic probe](docs/GPU_F32_PROBE.md) submits two verified
real router rows on independent streams and checks GPU results against CPU.
It is an unscored selected-row experiment, not full-model GPU inference.
The [quantized CUDA row probe](docs/GPU_QUANTIZED_PROBE.md) reads selected
Q8_0 and IQ4_XS bytes directly on GPU, with explicit synthetic basis checks
and independent real-file CPU comparison. It is not a full quantized layer.
The [resident-row GPU probe](docs/GPU_RESIDENT_ROWS.md) keeps two verified
model slices charged to the common RAM/VRAM ledger across two GPU dot calls.
It also tests a task-priority switch when only one selected row fits VRAM.
Selected expert gate windows from two or more distinct models can now change
their GPU row placement when task heat changes between leases; cold rows
stay verified in RAM. These are narrow experiments without token generation.
