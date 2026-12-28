import hashlib
import tempfile
import threading
import time
import unittest
from pathlib import Path
from struct import pack
from unittest.mock import patch

from plasma.cpu_reference import routed_experts
from plasma.multimodel import ModelBlock, ModelPool
from plasma.reference_batch import (ReferenceExpert, ReferenceRequest,
                                    execute_reference_batch)
import plasma.reference_batch as reference_batch


class Device:
    def __init__(self):
        self.live = set()

    def upload(self, data):
        handle = object()
        self.live.add(handle)
        return handle

    def free(self, handle):
        self.live.remove(handle)


class ReferenceBatchTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.directory = Path(directory.name)

    def block(self, model, name, values, digest=None):
        raw = pack(f"<{len(values)}f", *values)
        path = self.directory / f"{model}-{name}.bin"
        path.write_bytes(raw)
        return ModelBlock(model, name, str(path), 0, len(raw),
                          digest or hashlib.sha256(raw).hexdigest())

    def expert(self, model, label, scale=1):
        gate = [scale, 0, 0, scale]
        up = [1, 0, 0, 1]
        down = [1, 0, 0, 1]
        return (ReferenceExpert(self.block(model, f"{label}-gate", gate),
                                self.block(model, f"{label}-up", up),
                                self.block(model, f"{label}-down", down), 2, 2),
                (self.matrix(gate), self.matrix(up), self.matrix(down)))

    @staticmethod
    def matrix(values):
        return [list(values[:2]), list(values[2:])]

    @staticmethod
    def request(identifier, model, vector, experts, logits=(0.0,), top_k=1):
        return ReferenceRequest(identifier, model, tuple(vector), tuple(logits),
                                tuple(experts), top_k)

    def test_two_models_compute_while_split_between_gpu_and_ram(self):
        chat, chat_weights = self.expert("chat", "one", 2)
        code, code_weights = self.expert("code", "one", 3)
        requests = (self.request("chat-1", "chat", [1, 2], [chat]),
                    self.request("code-1", "code", [2, 1], [code]))
        device = Device()
        with ModelPool(96, 32, device) as pool:
            result = execute_reference_batch(pool, requests)
            self.assertEqual(len(result.placement.actual_gpu), 2)
            self.assertEqual(len(result.placement.ram_only), 4)
            self.assertEqual({key[0] for key in result.placement.actual_gpu},
                             {"chat", "code"})
            self.assertEqual((pool.ledger.used("ram"), pool.ledger.used("gpu")),
                             (96, 32))
            for request, weights, (_, output) in zip(requests,
                                                     (chat_weights, code_weights),
                                                     result.outputs):
                self.assertEqual(list(output), routed_experts(
                    list(request.vector), [0.0], [weights], 1))
        self.assertFalse(device.live)

    def test_selected_experts_only_and_top_k_matches_reference(self):
        one, weights_one = self.expert("a", "one", 1)
        two, weights_two = self.expert("a", "two", 2)
        unused, _ = self.expert("a", "unread", 5)
        Path(unused.gate.path).unlink()
        request = self.request("route", "a", [1, 2], [one, two, unused],
                               logits=(0.0, 1.0, -20.0), top_k=2)
        with ModelPool(96, 0) as pool:
            result = execute_reference_batch(pool, (request,))
            expected = routed_experts([1, 2], [0.0, 1.0],
                                      [weights_one, weights_two], 2)
            for actual, value in zip(result.outputs[0][1], expected):
                self.assertAlmostEqual(actual, value, places=6)
            self.assertEqual(pool.ledger.used("ram"), 96)

    def test_parallel_cpu_requests_hold_leases_until_both_finish(self):
        a, _ = self.expert("a", "one")
        b, _ = self.expert("b", "one")
        third = self.block("c", "extra", [1.0])
        barrier = threading.Barrier(2, timeout=3)
        original = reference_batch.feedforward

        with ModelPool(96, 0) as pool:
            def checking_compute(*args):
                barrier.wait()
                with self.assertRaises(BufferError):
                    pool.stage(third)
                return original(*args)

            with patch.object(reference_batch, "feedforward", checking_compute):
                result = execute_reference_batch(pool, (
                    self.request("a1", "a", [1, 2], [a]),
                    self.request("b1", "b", [2, 1], [b])))
            self.assertEqual(len(result.outputs), 2)
            pool.stage(third).result()
            pool.ledger.check()

    def test_corruption_releases_batch_and_does_not_expose_weights(self):
        bad, _ = self.expert("bad", "one")
        broken = ReferenceExpert(bad.gate, bad.up,
                                 ModelBlock("bad", bad.down.name,
                                            bad.down.path, 0, bad.down.size,
                                            "0" * 64), 2, 2)
        with ModelPool(48, 0) as pool:
            original_read = pool._loader._read

            def slow_healthy_read(block):
                if block.path != broken.down.path:
                    time.sleep(0.03)
                return original_read(block)

            pool._loader._read = slow_healthy_read
            with self.assertRaisesRegex(ValueError, "integrity"):
                execute_reference_batch(pool, (
                    self.request("bad", "bad", [1, 2], [broken]),))
            pool._loader._read = original_read
            self.assertTrue(all(entry.pins == 0 for entry in pool._entries.values()))
            self.assertNotIn(("bad", bad.down.name), pool._entries)
            good, _ = self.expert("good", "one")
            self.assertEqual(len(execute_reference_batch(pool, (
                self.request("good", "good", [1, 2], [good]),)).outputs), 1)

    def test_invalid_shape_and_duplicate_request_fail_before_staging(self):
        expert, _ = self.expert("a", "one")
        valid = self.request("same", "a", [1, 2], [expert])
        invalid = self.request("bad", "a", [1, 2, 3], [expert])
        with ModelPool(48, 0) as pool:
            with self.assertRaisesRegex(ValueError, "shape"):
                execute_reference_batch(pool, (invalid,))
            with self.assertRaisesRegex(ValueError, "duplicate"):
                execute_reference_batch(pool, (valid, valid))
            self.assertEqual(pool.ledger.used("ram"), 0)


if __name__ == "__main__":
    unittest.main()
