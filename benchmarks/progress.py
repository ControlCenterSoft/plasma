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
    ("full_model_reader_and_tokenizer", 15, ()),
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
    ("qwen2_byte_bpe_synthetic", "test_tokenizer.py"),
    ("exclusive_ram_gpu_multi_model_placement", "test_tiered_tasks.py"),
    ("chunked_verified_device_upload", "test_streamed_transfer.py"),
)


def _tests_pass(root: Path, pattern: str) -> bool:
    result = subprocess.run(
        [sys.executable, "-m", "unittest", "discover", "-s", "tests",
         "-p", pattern, "-q"], cwd=root, capture_output=True, text=True)
    return result.returncode == 0 and "Ran 0 tests" not in result.stderr


def report(hardware: bool = False):
    root = Path(__file__).resolve().parents[1]
    gates = []
    hardware_result = None
    if hardware:
        # A real driver is required; the simulated driver is used only in
        # isolated unit tests and never by this CLI path.
        from .cuda_smoke import run
        hardware_result = run()
    for name, weight, tests in GATES:
        passed = (isinstance(hardware_result, dict)
                  and hardware_result.get("hardware_verified") is True
                  and hardware_result.get("models", 0) >= 2
                  if name == "cuda_two_model_roundtrip" else bool(tests))
        if tests:
            for test in tests:
                passed &= _tests_pass(root, test)
        gates.append({"gate": name, "weight": weight, "passed": passed})
    if sum(g["weight"] for g in gates) != 100:
        raise AssertionError("milestone weights must sum to 100")
    return {"scope": "published milestones, including research prototypes",
            "milestone_percent": sum(g["weight"] for g in gates if g["passed"]),
            "production_ready": False, "hardware_evidence": hardware_result,
            "unscored_checks": [
                {"check": name, "passed": _tests_pass(root, pattern)}
                for name, pattern in UNSCORED_CHECKS],
            "gates": gates}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Report test-gated Plasma milestones")
    parser.add_argument("--hardware", action="store_true",
                        help="run bounded two-model test on the installed NVIDIA GPU")
    print(json.dumps(report(hardware=parser.parse_args().hardware), indent=2))
