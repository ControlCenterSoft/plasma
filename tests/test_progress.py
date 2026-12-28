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
            {"check": "two_model_weight_capacity_lower_bound", "passed": True},
            {"check": "complete_split_model_capacity_preflight", "passed": True},
            {"check": "two_model_bounded_weight_windows", "passed": True},
            {"check": "complete_qwen35_hybrid_inventory", "passed": True},
            {"check": "two_model_selected_expert_subgraph", "passed": True},
            {"check": "multi_model_bounded_router_logits", "passed": True},
            {"check": "two_model_weighted_moe_subgraph", "passed": True},
            {"check": "two_model_post_moe_residual", "passed": True},
            {"check": "two_model_verified_token_embeddings", "passed": True},
            {"check": "multi_model_selected_output_logits", "passed": True},
            {"check": "verified_expert_payload_health", "passed": True},
            {"check": "qwen2_byte_bpe_synthetic", "passed": True},
            {"check": "exclusive_ram_gpu_multi_model_placement", "passed": True},
            {"check": "chunked_verified_device_upload", "passed": True},
            {"check": "two_model_f32_cuda_abi_boundary", "passed": True},
            {"check": "two_model_quantized_cuda_abi_boundary", "passed": True},
            {"check": "two_model_resident_gpu_pool_lifetime", "passed": True},
            {"check": "two_model_gpu_expert_gate_window", "passed": True}])
        self.assertFalse(next(g for g in result["gates"]
                              if g["gate"] == "cuda_two_model_roundtrip")["passed"])

    def test_hardware_option_requires_two_model_success_report(self):
        with patch("benchmarks.cuda_smoke.run", return_value={"hardware_verified": False,
                                                               "models": 2}):
            self.assertEqual(report(hardware=True)["milestone_percent"], 30)
        with patch("benchmarks.cuda_smoke.run", return_value={"hardware_verified": True,
                                                               "models": 2}):
            self.assertEqual(report(hardware=True)["milestone_percent"], 35)

    def test_tokenizer_evidence_requires_two_distinct_real_files(self):
        duplicate = report(tokenizer_models=("/missing/model.gguf", "/missing/model.gguf"))
        self.assertEqual(duplicate["milestone_percent"], 30)
        self.assertEqual(duplicate["tokenizer_evidence"]["reason"],
                         "two distinct model files are required")
        missing = report(tokenizer_models=("/missing/one.gguf", "/missing/two.gguf"))
        self.assertEqual(missing["milestone_percent"], 30)
        self.assertEqual(missing["tokenizer_evidence"]["reason"], "FileNotFoundError")


if __name__ == "__main__":
    unittest.main()
