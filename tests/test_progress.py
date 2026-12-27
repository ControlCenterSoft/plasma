import unittest
from unittest.mock import patch

from benchmarks.progress import report


class ProgressEvidenceTests(unittest.TestCase):
    def test_simulated_driver_tests_do_not_award_gpu_points(self):
        with patch("benchmarks.cuda_smoke.run", side_effect=AssertionError("unexpected GPU probe")):
            result = report()
        self.assertEqual(result["milestone_percent"], 30)
        self.assertIsNone(result["hardware_evidence"])
        self.assertEqual(result["unscored_checks"], [
            {"check": "two_model_cpu_reference_execution", "passed": True},
            {"check": "bounded_gguf_tensor_directory", "passed": True},
            {"check": "bounded_gguf_quantized_rows", "passed": True},
            {"check": "qwen2_byte_bpe_synthetic", "passed": True},
            {"check": "exclusive_ram_gpu_multi_model_placement", "passed": True},
            {"check": "chunked_verified_device_upload", "passed": True}])
        self.assertFalse(next(g for g in result["gates"]
                              if g["gate"] == "cuda_two_model_roundtrip")["passed"])

    def test_hardware_option_requires_two_model_success_report(self):
        with patch("benchmarks.cuda_smoke.run", return_value={"hardware_verified": False,
                                                               "models": 2}):
            self.assertEqual(report(hardware=True)["milestone_percent"], 30)
        with patch("benchmarks.cuda_smoke.run", return_value={"hardware_verified": True,
                                                               "models": 2}):
            self.assertEqual(report(hardware=True)["milestone_percent"], 35)


if __name__ == "__main__":
    unittest.main()
