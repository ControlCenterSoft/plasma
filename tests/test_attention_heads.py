import unittest
from plasma.attention_heads import GroupedKV, rotary

class GroupedAttentionTests(unittest.TestCase):
    def test_rotary_position_zero(self):
        self.assertEqual(rotary([1.,2.,3.,4.], 0), [1.,2.,3.,4.])
    def test_rotary_preserves_norm(self):
        v = [1.,2.,3.,4.]
        w = rotary(v, 12)
        self.assertAlmostEqual(sum(x*x for x in v), sum(x*x for x in w))
    def test_grouped_heads(self):
        c = GroupedKV(4,2,2,3)
        r = c.step([[1.,0.]]*4, [[1.,0.],[0.,1.]], [[2.,3.],[7.,9.]])
        self.assertEqual(r, [[2.,3.],[2.,3.],[7.,9.],[7.,9.]])
    def test_incremental_causal(self):
        c = GroupedKV(1,1,2,2)
        c.step([[1.,0.]], [[0.,0.]], [[2.,4.]], apply_rotary=False)
        self.assertEqual(c.step([[1.,0.]], [[0.,0.]], [[6.,8.]], apply_rotary=False), [[4.,6.]])
    def test_budget(self):
        c = GroupedKV(1,1,2,1)
        c.step([[0.,0.]], [[0.,0.]], [[0.,0.]])
        with self.assertRaises(MemoryError):
            c.step([[0.,0.]], [[0.,0.]], [[0.,0.]])
    def test_invalid_is_atomic(self):
        c = GroupedKV(2,1,2,2)
        with self.assertRaises(ValueError):
            c.step([[1.,0.]], [[1.,0.]], [[1.,0.]])
        self.assertEqual(len(c.keys), 0)
    def test_invalid_configuration(self):
        with self.assertRaises(ValueError):
            GroupedKV(3,2,2,4)
        with self.assertRaises(ValueError):
            rotary([1.,2.,3.],1)
