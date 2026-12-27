# Bounded two-model CUDA arithmetic probe

`plasma/kernels/f32_dots.cu` is an independently authored F32 dot kernel. It
submits one verified router-row/vector pair per model on a separate nonblocking
CUDA stream. Pinned host buffers back asynchronous transfers. All streams are
drained before returning results or freeing input buffers; a failed drain
quarantines the affected allocations until process exit.

Build locally on the target CUDA host from the checked-out source:

```bash
nvcc -O2 -std=c++14 -arch=sm_75 --shared -Xcompiler -fPIC \
  -o /tmp/plasma-f32-dots.so plasma/kernels/f32_dots.cu
python3 -m benchmarks.real_router_cuda /trusted/first.gguf /trusted/second.gguf \
  --library /tmp/plasma-f32-dots.so --row-a 69 --row-b 102
```

The host verifies two separate GGUF row slices via SHA-256, leases both in
one bounded RAM pool, decodes them on CPU, converts them to F32, and compares
the GPU results with independent CPU sums. The two rows and synthetic vectors
are bounded to 4096 elements each; at most eight model pairs can be passed to
the kernel. The fixed tolerance accounts for GPU reduction order and F32
rounding. The probe does not run quantized kernels, maintain weights across
calls, measure physical overlap, execute a full layer or generate tokens.
It is a separate, unscored hardware experiment, so it leaves the 40-point
GPU plus tokenizer milestone unchanged. Do not interpret it as concurrent
LLM inference or seamless RAM/VRAM placement of complete models.
