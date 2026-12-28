"""Evidence-based Plasma milestone report; does not claim production readiness."""

import argparse
import json
import subprocess
import sys
from pathlib import Path


# Weights are a published planning rubric, not a measure of code volume.
# A gate counts only when the corresponding tests pass in this checkout.
GATES = (
    ("small_tensor_reference", 3, ("test_cpu_reference.py", "test_attention.py")),
    ("verified_file_blocks", 3, ("test_integrity.py", "test_snapshot.py")),
    ("deterministic_scheduling", 3, ("test_events.py", "test_multirequest.py")),
    ("bounded_residency", 4, ("test_residency.py", "test_orchestrator.py")),
    ("concurrent_multimodel_staging", 7, ("test_multimodel.py",)),
    ("task_aware_multimodel_prefetch", 5, ("test_task_placement.py",)),
    ("request_lifetime_multi_model_pinning", 5, ("test_request_lifetime.py",)),
    ("real_two_model_tokenizer_parity", 5, ()),
    ("full_model_reader", 10, ()),
    ("cuda_two_model_roundtrip", 5, ()),
    ("measured_device_backend", 15, ()),
    ("concurrent_model_inference", 15, ()),
    ("kv_cache_and_serving_api", 10, ()),
    ("hardware_parity_and_regression", 10, ()),
)

# Narrow integration checks are visible even when the published LLM-level
# acceptance gate they contribute to remains open. They carry no points.
UNSCORED_CHECKS = (
    ("two_model_cpu_reference_execution", "test_reference_batch.py"),
    ("bounded_gguf_tensor_directory", "test_gguf_index.py"),
    ("bounded_gguf_quantized_rows", "test_gguf_matrix.py"),
    ("two_model_weight_capacity_lower_bound", "test_model_capacity.py"),
    ("complete_split_model_capacity_preflight", "test_model_capacity.py"),
    ("two_model_bounded_weight_windows", "test_streaming.py"),
    ("complete_qwen35_hybrid_inventory", "test_qwen35_manifest.py"),
    ("two_model_selected_expert_subgraph", "test_gguf_expert.py"),
    ("multi_model_bounded_router_logits", "test_gguf_router.py"),
    ("two_model_weighted_moe_subgraph", "test_qwen35_moe.py"),
    ("two_model_post_moe_residual", "test_qwen35_residual.py"),
    ("two_model_verified_token_embeddings", "test_qwen35_embedding.py"),
    ("multi_model_selected_output_logits", "test_qwen35_head.py"),
    ("verified_expert_payload_health", "test_gguf_health.py"),
    ("qwen2_byte_bpe_synthetic", "test_tokenizer.py"),
    ("exclusive_ram_gpu_multi_model_placement", "test_tiered_tasks.py"),
    ("chunked_verified_device_upload", "test_streamed_transfer.py"),
    ("two_model_f32_cuda_abi_boundary", "test_gpu_f32.py"),
    ("two_model_quantized_cuda_abi_boundary", "test_gpu_quantized.py"),
    ("two_model_resident_gpu_pool_lifetime", "test_resident_gpu.py"),
    ("two_model_gpu_expert_gate_window", "test_gpu_expert_window.py"),
)


def _tests_pass(root: Path, pattern: str) -> bool:
    result = subprocess.run(
        [sys.executable, "-m", "unittest", "discover", "-s", "tests",
         "-p", pattern, "-q"], cwd=root, capture_output=True, text=True)
    return result.returncode == 0 and "Ran 0 tests" not in result.stderr


def _tokenizer_evidence(models: tuple[str, str] | None, root: Path) -> dict | None:
    if models is None:
        return None
    from plasma.gguf_index import read_gguf_index
    from .tokenizer_parity import run

    paths = tuple(Path(model).resolve() for model in models)
    if paths[0] == paths[1]:
        return {"verified": False, "reason": "two distinct model files are required"}
    results = []
    cases = root / "benchmarks" / "cases" / "qwen35_oracle_v1.jsonl"
    try:
        for path in paths:
            index = read_gguf_index(path)
            inventory = index.tokenizer_inventory()
            if (index.architecture != "qwen35moe" or inventory.model != "gpt2"
                    or inventory.pre != "qwen35" or len(inventory.tokens) < 200_000):
                return {"verified": False, "reason": "unsupported model or tokenizer metadata"}
            results.append(run(path, cases))
    except (OSError, EOFError, ValueError, UnicodeError, RuntimeError,
            NotImplementedError) as error:
        return {"verified": False, "reason": type(error).__name__}
    return {"verified": all(item["verified"] and item["cases"] >= 26
                            for item in results),
            "models": len(results), "cases_per_model": [item["cases"] for item in results],
            "matched_per_model": [item["matched"] for item in results]}


def report(hardware: bool = False,
           tokenizer_models: tuple[str, str] | None = None):
    root = Path(__file__).resolve().parents[1]
    gates = []
    hardware_result = None
    tokenizer_result = _tokenizer_evidence(tokenizer_models, root)
    if hardware:
        # A real driver is required; the simulated driver is used only in
        # isolated unit tests and never by this CLI path.
        from .cuda_smoke import run
        hardware_result = run()
    for name, weight, tests in GATES:
        if name == "real_two_model_tokenizer_parity":
            passed = isinstance(tokenizer_result, dict) and tokenizer_result.get("verified") is True
        elif name == "cuda_two_model_roundtrip":
            passed = (isinstance(hardware_result, dict)
                      and hardware_result.get("hardware_verified") is True
                      and hardware_result.get("models", 0) >= 2)
        else:
            passed = bool(tests)
        if tests:
            for test in tests:
                passed &= _tests_pass(root, test)
        gates.append({"gate": name, "weight": weight, "passed": passed})
    if sum(g["weight"] for g in gates) != 100:
        raise AssertionError("milestone weights must sum to 100")
    return {"scope": "published milestones, including research prototypes",
            "milestone_percent": sum(g["weight"] for g in gates if g["passed"]),
            "production_ready": False, "hardware_evidence": hardware_result,
            "tokenizer_evidence": tokenizer_result,
            "unscored_checks": [
                {"check": name, "passed": _tests_pass(root, pattern)}
                for name, pattern in UNSCORED_CHECKS],
            "gates": gates}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Report test-gated Plasma milestones")
    parser.add_argument("--hardware", action="store_true",
                        help="run bounded two-model test on the installed NVIDIA GPU")
    parser.add_argument("--tokenizer-model-a", help="first installed Qwen35 GGUF model")
    parser.add_argument("--tokenizer-model-b", help="second installed Qwen35 GGUF model")
    args = parser.parse_args()
    if bool(args.tokenizer_model_a) != bool(args.tokenizer_model_b):
        parser.error("both --tokenizer-model-a and --tokenizer-model-b are required")
    models = ((args.tokenizer_model_a, args.tokenizer_model_b)
              if args.tokenizer_model_a else None)
    print(json.dumps(report(hardware=args.hardware, tokenizer_models=models), indent=2))
