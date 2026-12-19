import unittest,numpy as np
from conditional_pairs import table
class Check(unittest.TestCase):
    def test_independent_known_condition(self):
        t=np.zeros((16,16));t[0,1]=2;t[0,2]=3;t[2,2]=1
        q=table(t)
        self.assertAlmostEqual(q[0,1],6/22*(2+2*3/22)/7)
        self.assertAlmostEqual(q[1,2],1/22*5/22)
        self.assertAlmostEqual(q.sum(),1)
    def test_zero(self):
        np.testing.assert_allclose(table(np.zeros((2,4,16,16))),1/256)
