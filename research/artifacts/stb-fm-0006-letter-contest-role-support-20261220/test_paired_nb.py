import unittest
import numpy as np
from paired_nb import pair,fit_pair
class Check(unittest.TestCase):
    def test_codes_bijective(self):
        a=[[x/15,y/15] for x in range(16) for y in range(16)]
        self.assertEqual(pair(a).ravel().tolist(),list(range(256)))
    def test_fit_oracle(self):
        x=np.array([[0,1],[1,0],[0,1],[15,0],[15,1],[15,1]],float)/15
        y=[0,0,0,1,1,1]; m=fit_pair(x,y)
        for q in ([0,1],[15,1],[2,2]):
            counts=[1+sum(list(row)==list(q) for row,k in zip(np.rint(x*15),y) if k==c) for c in (0,1)]
            np.testing.assert_allclose(m.predict_proba([[16*q[0]+q[1]]])[0],np.array(counts)/sum(counts))
