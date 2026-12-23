# Plasma

Plasma is an independent inference runtime for large language models, with an initial focus on efficient mixture-of-experts execution on constrained hardware.

## Design goals

- Correct, reproducible inference before optimization.
- Resource-aware scheduling across CPU, GPU, system memory and NVMe.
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

Architecture and roadmap established. The inference runtime is not yet implemented.
