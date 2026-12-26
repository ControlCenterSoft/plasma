# Plasma experimental architecture

## Scope

The codebase combines a deterministic expert-residency simulator, a bounded
file-backed multi-model weight pool, small CPU tensor references, and a
synchronous CUDA transfer adapter. The reference batch loads selected FP32
expert matrices and computes independent outputs from two models. It is not
a full LLM runtime: no validated real-model tokenizer, GPU inference kernels,
KV-cache serving or measured dual-model decode exists yet.
A bounded GGUF v3 directory reader now exposes F32/F16 tensor spans and
opaque quantized spans plus bounded tokenizer metadata; it is only a first
part of the full model reader. A limited original `gpt2`/`qwen2` byte-level
BPE path handles synthetic vocabularies, but has no real-model parity evidence.

## Contracts

- Expert identity: nonnegative integer assigned by the workload producer.
- Cache capacity: count of equally sized expert slots.
- Durations: nonnegative milliseconds.
- Policies: online LRU and cumulative-frequency eviction.
- Workloads: synthetic, seeded and repeatable.

## Model limitations

The original simulator serialized transfers and compute for each demand miss.
Newer modules include an event simulation with independent channel events,
size-aware RAM/VRAM admission and concurrent file staging. These prototypes
have separate contracts. Do not equate simulator timings or logical residency
with measured transfers or inference on a physical GPU.

## Next milestones

1. Read a real model format and tokenizer; compare model outputs with an
   independent correctness oracle.
2. Verify CUDA transfers and memory limits on the actual GPU, then add
   measured asynchronous transfer and inference kernels.
3. Decode two distinct LLMs under a shared RAM/VRAM budget and measure
   latency, throughput and accuracy against fixed baselines.
4. Account for independent KV caches and safely serve concurrent requests.
5. Validate adaptive scheduling against recorded hardware measurements.

## Verification

Run `python -m unittest discover -s tests -v`.
Run `python -m benchmarks.run` to print machine-readable synthetic results.

Performance improvements must be demonstrated against identical workloads
and a fixed baseline, including correctness and confidence intervals.
