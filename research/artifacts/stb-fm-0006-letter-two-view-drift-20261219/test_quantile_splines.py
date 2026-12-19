import unittest,numpy as np
from quantile_splines import knots,design
class Check(unittest.TestCase):
    def test_train_ties(self):
        p=knots([[0,0],[0,0],[0,1],[1,1]])
        np.testing.assert_equal(p[0],[0,15]);np.testing.assert_equal(p[1],[0,15])
    def test_independent_interp(self):
        q=np.array([[0,0],[3,2],[7,9],[15,15]])
        p=[np.array([0,5,8,15]),np.array([0,1,15])]
        a=design(q/15,[(0,1)],p).toarray()[:,272:]
        for j,edge in enumerate(p):
            ref=np.array([np.interp(q[:,j],edge,np.eye(len(edge))[i]) for i in range(len(edge))]).T
            np.testing.assert_allclose(a[:,sum(map(len,p[:j])):sum(map(len,p[:j+1]))],ref)
