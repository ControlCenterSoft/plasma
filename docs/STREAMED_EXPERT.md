# File-backed CPU expert execution

Plasma can read the three FP32 matrices of one SwiGLU expert from exact
binary file ranges and execute that expert on its CPU reference path.
The file format is explicitly little-endian FP32 with row-major matrices.

This is a small correctness milestone, not an optimized runtime. Only
the requested expert's matrices are loaded for each invocation.

Run: `python -m unittest discover -s tests -v`

Limitations: no quantization, tokenizer, full transformer, GPU transfer,
integrity manifest, tensor memory pooling, or persistent expert cache.
The in-flight read budget is not a bound on total process memory.
