import unittest
from plasma.attention import KVCache, causal_attention, dot


class AttentionTests(unittest.TestCase):
    def test_dot(self):
        self.assertEqual(dot([1, 2], [3, 4]), 11)

    def test_single_token(self):
        self.assertEqual(causal_attention([[1, 0]], [[0, 1]], [[3, 4]]), [[3, 4]])

    def test_causal_mask(self):
        q = [[1], [1]]
        k = [[0], [0]]
        v = [[2], [10]]
        r = causal_attention(q, k, v)
        self.assertEqual(r[0], [2])
        self.assertEqual(r[1], [6])

    def test_cache_incremental(self):
        c = KVCache(1, 2)
        c.append([0], [2])
        self.assertEqual(c.attend([1]), [2])
        c.append([0], [10])
        self.assertEqual(c.attend([1]), [6])

    def test_budget(self):
        c = KVCache(1, 1)
        c.append([0], [0])
        with self.assertRaises(MemoryError):
            c.append([0], [0])

    def test_invalid_dimensions(self):
        with self.assertRaises(ValueError):
            dot([1], [1, 2])
        with self.assertRaises(ValueError):
            causal_attention([[1]], [[1]], [[1, 2]])
        with self.assertRaises(ValueError):
            KVCache(0, 1)


if __name__ == '__main__':
    unittest.main()
