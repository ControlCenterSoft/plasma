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
This is a row-level placement test, not a whole-model RAM/VRAM switch,
concurrent LLM decoding, measured transfer overlap or a production backend.
Device execution uses short GPU streams and does not retain activation or
KV state. It has no performance or full-model numerical parity claim.
