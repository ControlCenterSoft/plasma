import unittest
from plasma.orchestrator import admit, complete_reservations
from plasma.placement import Limits, Weight


class AdmissionTests(unittest.TestCase):
    def test_large_model(self):
        weights = [Weight('core', 6, 100, True), Weight('hot', 4, 90),
                   Weight('warm', 8, 30), Weight('cold', 30, 1)]
        a = admit(weights, Limits(12, 16, gpu_reserved_bytes=2))
        self.assertEqual(a.placement.nvme, ('cold',))
        self.assertEqual((a.ledger.used('gpu'), a.ledger.used('ram')), (10, 8))
        self.assertTrue(all(x.state == 'reserved' for x in a.ledger.snapshot()))
        complete_reservations(a)
        self.assertTrue(all(x.state == 'resident' for x in a.ledger.snapshot()))

    def test_only_disk(self):
        a = admit([Weight('large', 100, 1)], Limits(0, 0))
        self.assertEqual(a.ledger.snapshot(), ())
        self.assertEqual(a.placement.nvme, ('large',))

    def test_mandatory_failure(self):
        with self.assertRaises(ValueError):
            admit([Weight('core', 20, 1, True)], Limits(10, 100))

    def test_reserved_capacity(self):
        a = admit([Weight('x', 6, 1)], Limits(10, 10, 5, 0))
        self.assertEqual(a.ledger.available('gpu'), 5)
        self.assertEqual(a.ledger.used('ram'), 6)

    def test_repeated_completion(self):
        a = admit([Weight('x', 2, 1)], Limits(2, 0))
        complete_reservations(a)
        complete_reservations(a)
        self.assertEqual(a.ledger.used('gpu'), 2)


if __name__ == '__main__':
    unittest.main()
