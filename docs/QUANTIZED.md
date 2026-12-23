# Symmetric int8 CPU reference

Plasma includes a simple independently implemented per-row symmetric int8
quantizer and matrix-vector reference. Each row has a positive FP64 Python
scale; weights are signed int8 values in a compact byte buffer.

The implementation uses round-to-nearest-even via Python's round and clamps
quantized weights to [-127, 127]. It is a correctness reference, not a
compatible decoder for GGUF, GPTQ, AWQ or other external quantized formats.

Six tests were executed locally and passed:
`python -m unittest discover -s tests -v`

Limitations: no groupwise scales, zero points, quantized activations, SIMD,
CUDA kernels, real model loading, or measured throughput. Error bounds
depend on the weight distribution. Production quantization requires
representative model-level accuracy tests and hardware-specific kernels.
