"""Evidence-based Plasma milestone report; does not claim production readiness."""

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
    ("measured_device_backend", 20, ()),
    ("concurrent_model_inference", 15, ()),
    ("kv_cache_and_serving_api", 10, ()),
    ("hardware_parity_and_regression", 10, ()),
)


def report():
    root = Path(__file__).resolve().parents[1]
    gates = []
    for name, weight, tests in GATES:
        passed = bool(tests)
        if tests:
            for test in tests:
                result = subprocess.run(
                    [sys.executable, "-m", "unittest", "discover", "-s", "tests",
                     "-p", test, "-q"], cwd=root, capture_output=True, text=True)
                passed &= result.returncode == 0 and "Ran 0 tests" not in result.stderr
        gates.append({"gate": name, "weight": weight, "passed": passed})
    if sum(g["weight"] for g in gates) != 100:
        raise AssertionError("milestone weights must sum to 100")
    return {"scope": "published milestones, including research prototypes",
            "milestone_percent": sum(g["weight"] for g in gates if g["passed"]),
            "production_ready": False, "gates": gates}


if __name__ == "__main__":
    print(json.dumps(report(), indent=2))
