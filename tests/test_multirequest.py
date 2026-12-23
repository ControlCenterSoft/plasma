import unittest
from plasma.multirequest import Request, Work, run


class MultiRequestTests(unittest.TestCase):
    def test_empty(self):
        self.assertEqual(run([], 10, 10).elapsed_ms, 0)

    def test_arrival(self):
        r = run([Request('later', 10, (Work(1, 10, 2),))], 10, 10)
        self.assertEqual((r.elapsed_ms, r.requests[0].latency_ms), (13, 3))

    def test_zero_work(self):
        r = run([Request('empty', 5, ())], 10, 10)
        self.assertEqual(r.requests[0].completion_ms, 5)

    def test_shared_cache(self):
        tasks = [Request('a', 0, (Work(1, 10, 1),)),
                 Request('b', 0, (Work(1, 10, 1),))]
        r = run(tasks, 10, 10)
        self.assertEqual((r.hits, r.misses, r.elapsed_ms), (1, 1, 3))

    def test_affinity(self):
        tasks = [Request('a', 0, (Work(1, 10, 1), Work(1, 10, 1))),
                 Request('b', 0, (Work(2, 10, 1),)),
                 Request('c', 0, (Work(1, 10, 1),))]
        a = run(tasks, 10, 10, 'round_robin')
        b = run(tasks, 10, 10, 'affinity')
        self.assertLessEqual(b.misses, a.misses)

    def test_invalid(self):
        with self.assertRaises(ValueError):
            run([Request('x', 0, ()), Request('x', 1, ())], 10, 10)
        with self.assertRaises(ValueError):
            run([Request('x', 0, (Work(1, -1, 1),))], 10, 10)
        with self.assertRaises(ValueError):
            run([], 10, float('nan'))


if __name__ == '__main__':
    unittest.main()
