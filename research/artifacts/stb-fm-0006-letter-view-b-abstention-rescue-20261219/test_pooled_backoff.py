import unittest,numpy as np
from pooled_backoff import tables
class Check(unittest.TestCase):
    def test_exact_pseudocount(self):
        t=np.zeros((2,1,16,16)); t[0,0,0,0]=2;t[1,0,0,1]=3
        q=tables(t)
        self.assertAlmostEqual(q[0,0,0,1],(16*(3/18)*(1/18)+16*(4/261))/34)
        np.testing.assert_allclose(q.sum(axis=(-2,-1)),[[1],[1]])
    def test_zero(self):
        np.testing.assert_allclose(tables(np.zeros((2,1,16,16))),1/256)
