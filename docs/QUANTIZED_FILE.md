# File-backed INT8 expert reference

Plasma's original PLQ1 test format stores three row-major signed INT8
matrices and per-row little-endian FP32 scales. The reader validates the
magic, dimensions, declared section lengths, truncation and trailing bytes.
The CPU reference executes the loaded SwiGLU expert.

This is NOT a compatible reader for GGUF, GPTQ, AWQ or other model formats.
It does not include a tokenizer, CUDA kernels or full model inference.

Six focused tests were executed locally and passed. The round-trip test
allows FP32 scale rounding rather than requiring exact Python float equality.

Run: `python -m unittest discover -s tests -v`

Remaining: trusted manifests and hashes, bounded streaming of very large
matrices, GPU transfers, external model-format compatibility and numerical
parity testing against real model fixtures.
