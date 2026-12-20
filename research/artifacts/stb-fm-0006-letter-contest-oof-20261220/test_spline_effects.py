import unittest,numpy as np
from spline_effects import design,fit
class Check(unittest.TestCase):
    def test_partition(self):
        x=[[i/15,(15-i)/15] for i in range(16)]
        z=design(x,[(0,1)])[:,272:].toarray().reshape(16,2,6)
        np.testing.assert_allclose(z.sum(axis=-1),1)
        np.testing.assert_allclose(z[1,0,:2],[2/3,1/3]);self.assertEqual(z[15,0,5],1)
    def test_fit(self):
        x=np.array([[0,0],[1,1]]*40,float);y=[0,1]*40;o=[(0,1)]
        p=fit(x,y,o)
        np.testing.assert_equal(p.predict(design([[1/15,2/15],[14/15,14/15]],o)),[0,1])
