import unittest
from descriptor_stress import drift
from view_drift import source_rows
class Check(unittest.TestCase):
    def test_independent_pair_identity(self):
        rows=[[j]*16 for j in range(16)];ids=list(range(55,71));pairs=[(2,9),(3,1),(15,15)]
        for mode in ('sparse_down','alternating','paired_offset'):
            a,b=source_rows(pairs,rows,ids,mode)
            self.assertEqual(a,[drift(rows[i],ids[i],mode) for i,_ in pairs])
            self.assertEqual(b,[drift(rows[j],ids[j],mode) for _,j in pairs])
            self.assertEqual(a[-1],b[-1]);self.assertEqual(rows[2],[2]*16)
