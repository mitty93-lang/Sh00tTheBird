import unittest
import numpy as np
from contest_cross_regime import regime_matrix
def row(v,p,r):
    x=np.zeros(407);x[0]=v;x[4+p]=1;x[30+r]=1
    return x
class RegimeTest(unittest.TestCase):
    def test_literal_disjoint_anchor_and_equal_regime_vote(self):
        x=np.array([row(2,1,2),row(4,1,2),row(7,1,2),row(100,1,2),row(100,1,4),row(100,1,2)])
        i=np.array([0,0,0,0,0,1]);d=np.array([1,1,1,2,1,1]);r=np.array([0,0,1,1,1,1])
        q,n=regime_matrix(x,i,d,r)
        self.assertEqual(n,1)
        want=np.zeros((4,4));want[0,0]=(7-3)**2/4
        np.testing.assert_array_equal(q,want)
    def test_duplicate_regime_alone_does_not_contribute(self):
        x=np.array([row(2,1,2),row(4,1,2)])
        q,n=regime_matrix(x,np.array([0,0]),np.array([1,1]),np.array([0,0]))
        self.assertEqual(n,0);np.testing.assert_array_equal(q,np.zeros((4,4)))
