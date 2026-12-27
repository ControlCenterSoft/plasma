# Preflight of two or more GGUF model weights

`python -m benchmarks.model_capacity first.gguf second.gguf --hardware`
reads GGUF tensor directories and current Linux `MemAvailable` plus CUDA
driver free VRAM. It does **not** load weights. The model paths must identify
distinct files; the JSON report uses generic model numbers rather than paths.
Optional `--ram-reserve-bytes` and `--gpu-reserve-bytes` subtract headroom
before comparing capacity. The defaults are zero, so a displayed deficit is
already optimistic about KV cache, runtime buffers and other allocations.

For supported exact tensor formats, including Q5_K and Q6_K block geometry,
the sum of payload sizes is a reliable
lower bound on bytes needed to hold all those tensors simultaneously. If it
exceeds current usable RAM plus VRAM, `known_shortfall_bytes` proves that
**full weight residency is impossible at that instant** under those budgets.
It does not prove that inference is impossible: streaming from storage or
releasing another workload can change the situation. Unknown tensor formats
are counted separately as opaque file spans that may include alignment
padding; they never create a false impossibility verdict.

A zero shortfall does **not** establish feasibility. Individual tensors may
not fit in either tier, external processes can change free memory, and the
planner needs more space for transfers, KV cache, activations and scheduling.
This command intentionally reports `full_residency_proven=false` in all
cases. It never claims to run complete LLMs or to measure tokens per second.
