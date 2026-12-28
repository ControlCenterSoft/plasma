# Two-model CPU reference batch

`plasma.reference_batch.execute_reference_batch` connects three existing
components: independently verified file-backed weight blocks, shared
task-aware RAM/GPU residency, and a small routed SwiGLU CPU reference.
It accepts two or more independent requests, stages only their selected
experts in one pinned batch, and computes results using worker threads.
The selected blocks remain leased until all workers finish or fail.

Each `ReferenceExpert` has separate `gate`, `up`, and `down` `ModelBlock`
values, a vector width and a hidden width. The three files hold raw
little-endian FP32 matrices with shapes `hidden × width`, `hidden × width`,
and `width × hidden`. Every file's digest and exact byte count must come
from a trusted source. The reference caps each matrix at 4096 elements.
The `ReferenceRequest` holds its own vector, router logits, top-k count,
and a nonnegative heat estimate for placement. Ties in routing choose the
lower expert index. Unselected files are not opened.

```python
from plasma.multimodel import ModelPool
from plasma.reference_batch import execute_reference_batch

# chat_request and code_request contain independently supplied, verified
# ModelBlock metadata and small FP32 matrices.
with ModelPool(ram_bytes=96, gpu_bytes=32, device=device, workers=2) as pool:
    result = execute_reference_batch(pool, (chat_request, code_request))
    print(result.outputs, result.placement)
```

The snippet shows the API; the caller must construct the requests and device
adapter. `tests/test_reference_batch.py` creates real test files and supplies
a complete executable example. Both models compute independent numerical
results, with a shared logical memory budget. A fake device checks lifetime
and placement; it is not evidence that CUDA executed. When a real CUDA
adapter is supplied, weight bytes can be copied to VRAM, but **all arithmetic
here still runs on the CPU using the RAM copies**. Python worker threads do
not establish scalable simultaneous GPU inference.

The unscored `two_model_cpu_reference_execution` check in
`python -m benchmarks.progress` tracks this bridge without awarding points
for full model decoding. The 15-point full model reader/tokenizer and
15-point concurrent real-model inference gates remain open. Next acceptance
work is a real model reader and tokenizer with independent expected outputs,
GPU kernels and overlapping transfers, then two real LLMs under a shared
memory budget with correctness and latency measurements.
