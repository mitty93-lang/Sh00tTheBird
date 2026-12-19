import unittest
from descriptor_stress import drift
from one_view import rows_by_view
class Tests(unittest.TestCase):
    def test_single_and_opposite(self):
        rows=[tuple([8+i]*16) for i in range(4)]
        ids=[3,9,14,26];pairs=[(1,3),(2,0)]
        for mode in ('sparse_down','alternating','paired_offset'):
            for side in ('A','B'):
                with self.subTest(mode=mode,side=side):
                    a,b=rows_by_view(pairs,rows,ids,mode,side)
                    self.assertEqual(a,[drift(rows[i],ids[i],mode) if side=='A' else rows[i] for i,j in pairs])
                    self.assertEqual(b,[drift(rows[j],ids[j],mode) if side=='B' else rows[j] for i,j in pairs])
        self.assertEqual(rows,[tuple([8+i]*16) for i in range(4)])
        with self.assertRaises(ValueError):rows_by_view([],rows,ids,'sparse_down','C')
