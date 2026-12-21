import unittest,itertools,numpy as np
from baseline_label_gate import constrain
class Test(unittest.TestCase):
    def test_truth_table_including_ties(self):
        for a,b,c,k,existing in itertools.product(range(3),range(3),range(3),range(3),(False,True)):
            row=[a,b,c]
            self.assertEqual(bool(constrain(np.array([row]),np.array([k]),np.array([existing]))[0]),existing and row.index(max(row))==k)
