# Bounded quantized CUDA arithmetic

The original CUDA source `plasma/kernels/quantized_dots.cu` reads GGUF Q8_0
and IQ4_XS bytes directly on the GPU. Each model's selected row and synthetic
input vector use their own pinned host buffers, device buffers and nonblocking
stream. The caller verifies exact file slices in one shared bounded RAM pool,
leases both during the call, and checks their GPU results against CPU GGUF
matrix-vector reference arithmetic. Six exact one-hot synthetic basis checks
cover positive/negative Q8 values and both IQ4 packed nibbles, including a
negative group scale.

On a trusted host with the CUDA compiler, compile from the checked-out source:

```bash
nvcc -O2 -std=c++14 -arch=sm_75 --shared -Xcompiler -fPIC \
  -o /tmp/plasma-quantized-dots.so plasma/kernels/quantized_dots.cu
python3 -m benchmarks.real_quantized_cuda /trusted/first.gguf /trusted/second.gguf \
  --library /tmp/plasma-quantized-dots.so
```

The default rows select token embedding row 0 from a Q8_0 file and token
embedding row 0 from an IQ4_XS file, both 2048 elements wide. A different
pair can be selected with `--tensor-a`, `--tensor-b`, `--row-a`, `--row-b`.
Only two to eight aligned rows of at most 4096 elements are accepted. A
failed stream is drained or quarantined before its host buffers are released.

This computes a dot product for selected rows, not a complete embedding,
router, quantized layer, full forward pass or generated token. It does not
measure physical overlap or keep weights on GPU between calls. The GPU
allocations in this command are separate from the task placement ledger.
The optional [resident-row path](GPU_RESIDENT_ROWS.md) uses shared ledger
accounting instead. This narrow experiment carries no milestone points
until the full device backend gate has end-to-end hardware parity and
measured limits.
