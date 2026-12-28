# GPU-resident verified model rows

`plasma/resident_gpu.py` implements the model pool's upload, free and memory
telemetry interface using original CUDA source in `quantized_dots.cu`.
It accepts at most 4,352 bytes per uploaded row. Successful uploads return
only after each nonblocking transfer stream has completed. The shared
`ModelPool` ledger charges selected bytes to RAM and VRAM while request
leases pin both model handles. A failed drain quarantines affected buffers
instead of freeing an in-flight source or device row.

On a trusted NVIDIA host, build locally and run the real-file test:

```bash
nvcc -O2 -std=c++14 -arch=sm_75 --shared -Xcompiler -fPIC \
  -o /tmp/plasma-quantized-dots.so plasma/kernels/quantized_dots.cu
python3 -m benchmarks.real_resident_quantized_cuda \
  /trusted/first-q8.gguf /trusted/second-iq4.gguf \
  --library /tmp/plasma-quantized-dots.so
```

The probe verifies token embedding row 0 from two distinct GGUF files and
keeps both GPU allocations live for two independent dot calls. A CPU GGUF
reference checks each result. GPU memory telemetry and a 16 MiB admission
headroom are used, but the free-memory estimate can change after the check.
The same CUDA entry point also accepts one retained row for a bounded
task-priority switch with one GPU slot:

```bash
python3 -m benchmarks.real_resident_tier_switch \
  /trusted/first-q8.gguf /trusted/second-iq4.gguf \
  --library /tmp/plasma-quantized-dots.so
```

Both rows stay in the shared RAM pool. The first request leases the hot
first-model row in VRAM and keeps the second in RAM; after release, reversing
task heat moves the second row to VRAM. A CUDA dot for the hot row and a CPU
read of the cold row check both phases. The switch is between request
leases, so it does not demonstrate moving a pinned active model.
This is a row-level placement test, not a whole-model RAM/VRAM switch,
concurrent LLM decoding, measured transfer overlap or a production backend.
Device execution uses short GPU streams and does not retain activation or
KV state. It has no performance or full-model numerical parity claim.

## Selected expert gate output window

`plasma/gpu_expert_window.py` extends the same lease and ledger to one to
four output rows per model from a chosen 3D expert gate tensor. A request
retains up to eight independent GPU handles from two distinct GGUF files,
compares each raw Q8_0/IQ4_XS GPU dot against its verified CPU reference,
then repeats the calculation without re-uploading weights. The input hidden
vectors are supplied by the caller; this path does not choose experts or
execute a full MoE layer.

On the authorized GPU host after compiling the library above:

```bash
python3 -m benchmarks.real_gpu_expert_window \
  /trusted/first-q8.gguf /trusted/second-iq4.gguf \
  --library /tmp/plasma-quantized-dots.so \
  --expert-a 69 --expert-b 120 --layer 0 --first-row 41 --rows 4
```

The probe reports per-model partial gate outputs and maximum absolute error,
as well as logical weight bytes retained in RAM and VRAM. It does not
measure physical stream overlap, model-scale transfer, full inference,
throughput or token generation.

## Task-aware expert row placement

`plasma/gpu_expert_priority.py` accepts 2–8 distinct GGUF files and at most
eight selected rows in one request. It keeps every row's verified host copy
in the shared pool, selects a GPU subset from task heat and the VRAM weight
budget, and evaluates the remaining rows with the CPU reference. A later
request can change task priorities after the first lease ends. The same
pool remains open, so unchanged rows do not require new host reads. The
test suite exercises two-model and three-model priority changes, numerical
results and cleanup on a mismatched GPU result.

For two known Q8_0/IQ4_XS checkpoints, the read-only hardware command
chooses a VRAM budget for three Q8_0 rows plus one IQ4_XS row:

```bash
python3 -m benchmarks.real_gpu_expert_priority \
  /trusted/first-q8.gguf /trusted/second-iq4.gguf \
  --library /tmp/plasma-quantized-dots.so \
  --expert-a 69 --expert-b 120 --layer 0 --first-row 41 --rows 4
```

The probe requires an observable GPU row-placement change and nonzero
partial outputs from both files. Its logical ledger counts selected weight
bytes, not transfer staging, activation/output allocations or KV state.
The GPU choice changes **between** leases, without preempting an active
inference request. There is no full-model decoding or physical overlap
measurement in this probe.
