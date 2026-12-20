import unittest
from descriptor_stress import drift
class Check(unittest.TestCase):
    def test_independent_axes_and_clamping(self):
        for mode,axes in [('sparse_down',{0,5,10,15}),('alternating',{0,5,10,15}),('paired_offset',{11,12,13,14})]:
            for row in range(280):
                for v in (0,3,15):
                    base=[v]*16; out=drift(base,row,mode)
                    self.assertTrue(all(0<=x<=15 for x in out))
                    self.assertTrue(all(abs(a-b)<=1 for a,b in zip(base,out)))
                    self.assertEqual(base,[v]*16)
                    self.assertTrue({i for i,p in enumerate(out) if p!=v}<=axes)
    def test_unknown(self):
        with self.assertRaises(ValueError):drift([5]*16,0,'unknown')
