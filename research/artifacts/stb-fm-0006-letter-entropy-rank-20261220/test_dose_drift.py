import unittest
from descriptor_stress import drift
from dose_drift import signed_dose
class Tests(unittest.TestCase):
    def test_all_rows_and_levels(self):
        for row in range(22):
            for level in range(16):
                v=[level]*16
                self.assertEqual(signed_dose(v,row,-1),drift(v,row,'sparse_down'))
                self.assertEqual(signed_dose(v,row,0),v)
                for k in range(16):
                    doses=[signed_dose(v,row,x)[k] for x in (-2,-1,0,1,2)]
                    self.assertEqual(doses,sorted(doses))
                    if k not in (0,5,10,15):self.assertEqual(doses,[level]*5)
        with self.assertRaises(ValueError):signed_dose([0]*16,0,3)
