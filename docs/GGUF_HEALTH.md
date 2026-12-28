# Verified selected-expert payload screening

`python -m benchmarks.real_model_health checkpoint.gguf --layer 0 --expert 102`
reads the **complete selected expert** in each exact 3D gate, up and down
tensor. It does not read other experts or modify the checkpoint. Each window
is at most 64 KiB, is hashed through the GGUF index and is verified again
after a bounded read. A changed file, unsupported format, invalid layout or
nonfinite scale fails explicitly. At most 4096 windows per tensor are allowed.

For supported F32 and F16 weights, it counts nonzero scalar values. For
Q4_0, Q8_0, Q5_K, Q6_K and IQ4_XS it counts blocks whose **effective base
scale** is nonzero. If every scalar or every effective scale is zero, the
corresponding selected tensor must dequantize to zero for every input. An
IQ4_XS tensor can have many nonzero raw bytes and still have zero output when
its base scale is zero. Q5_K has two effective base scales, both checked.

The JSON field `any_proven_zero_path` flags this conclusive condition for any
of the three tensors. A false value does **not** prove useful weights, model
health, language quality, or independent inference parity: nonzero scales may
multiply zero codes, cancellation may occur and other layers are uninspected.
The tool reads selected experts only; it is not a full-file integrity check.
`full_model_validation` is always false. Its test is an unscored integration
check and does not change the published milestone percentage.
