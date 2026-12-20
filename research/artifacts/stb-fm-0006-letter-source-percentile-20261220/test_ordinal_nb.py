import unittest,numpy as np
from ordinal_nb import bins,fit_ordinal
class Check(unittest.TestCase):
    def test_independent_laplace_oracle(self):
        x=np.array([[0,1],[1,0],[0,1],[15,0],[15,1],[15,1]],float)/15
        y=[0,0,0,1,1,1];m=fit_ordinal(x,y)
        for row in ([0,1],[15,15],[4,0],[15,1]):
            score=[]
            for k in range(2):
                score.append(np.prod([(1+sum(v[j]==q for v,l in zip(bins(x),y) if l==k))/19 for j,q in enumerate(row)]))
            np.testing.assert_allclose(m.predict_proba(np.array([row]))[0],np.array(score)/sum(score),rtol=1e-13)
    def test_out_of_range(self):
        with self.assertRaises(ValueError): bins([[2]])
