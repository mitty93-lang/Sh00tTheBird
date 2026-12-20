import unittest,numpy as np
from specialist_aug import matrix,select_cut
from dose_drift import signed_dose
class Test(unittest.TestCase):
    def test_matrix_identity(self):
        rows=[(0,)+tuple(range(16)),(1,)+tuple(range(15,-1,-1))]
        for q in range(-2,3):
            got=np.rint(matrix(rows,[1,0],(0,5,9,15),q)*15).astype(int).tolist()
            self.assertEqual(got,[[signed_dose(rows[i][1:],i,q)[j] for j in (0,5,9,15)] for i in (1,0)])
    def test_order_statistic(self):
        self.assertEqual(select_cut([0.1,0.9,0.3,0.3],3),0.3)
        with self.assertRaises(ValueError):select_cut([],1)
