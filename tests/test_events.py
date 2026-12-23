import unittest
from plasma.events import Task, run


class EventTests(unittest.TestCase):
    def test_empty(self):
        self.assertEqual(run([], 100, 10).elapsed_ms, 0)

    def test_hit(self):
        r = run([Task(1, 10, 5), Task(1, 10, 5)], 10, 10)
        self.assertEqual((r.hits, r.misses, r.elapsed_ms), (1, 1, 11))

    def test_prefetch_overlaps_compute(self):
        tasks = [Task(1, 10, 5, 2), Task(2, 10, 1)]
        a = run(tasks, 20, 10)
        b = run(tasks, 20, 10, prefetch=True)
        self.assertEqual(a.elapsed_ms, 8)
        self.assertEqual(b.elapsed_ms, 7)
        self.assertEqual((b.prefetch_issued, b.prefetch_used), (1, 1))

    def test_eviction_by_bytes(self):
        r = run([Task(1, 10, 1), Task(2, 20, 1), Task(1, 10, 1)], 20, 10)
        self.assertEqual((r.hits, r.misses), (0, 3))

    def test_oversized_stream(self):
        r = run([Task(1, 20, 1), Task(1, 20, 1)], 10, 10)
        self.assertEqual((r.hits, r.misses, r.bytes_transferred), (0, 2, 40))

    def test_invalid(self):
        for args in [(-1, 10), (10, 0)]:
            with self.assertRaises(ValueError):
                run([], *args)
        with self.assertRaises(ValueError):
            run([Task(1, 10, 1), Task(1, 20, 1)], 30, 10)


if __name__ == '__main__':
    unittest.main()
