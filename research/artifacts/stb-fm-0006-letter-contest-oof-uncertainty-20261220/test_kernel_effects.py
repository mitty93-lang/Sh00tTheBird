import unittest,numpy as np
from kernel_effects import design,fit
class Check(unittest.TestCase):
    def test_clamping_and_mass(self):
        t=design([[0,1],[4/15,7/15]],[(0,1)])[:,272:].toarray()
        np.testing.assert_equal(t.sum(axis=1),[2,2])
        self.assertEqual([t[0,j] for j in (0,1,30,31)],[.75,.25,.25,.75])
        self.assertEqual([t[1,j] for j in (3,4,5)],[.25,.5,.25])
    def test_fit(self):
        a=np.array([[0,0],[1,1]]*40,float);y=[0,1]*40;order=[(0,1)]
        model=fit(a,y,order)
        np.testing.assert_equal(model.predict(design([[1/15,1/15],[14/15,14/15]],order)),[0,1])
