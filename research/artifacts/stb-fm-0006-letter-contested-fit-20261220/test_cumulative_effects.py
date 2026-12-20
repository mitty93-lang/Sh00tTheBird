import unittest,numpy as np
from cumulative_effects import design,fit
class Check(unittest.TestCase):
    def test_threshold_counts(self):
        a=design([[0,1],[4/15,7/15]],[(0,1)])[:,272:]
        self.assertEqual(a.shape,(2,30))
        np.testing.assert_equal(a.getnnz(axis=1),[15,11])
        np.testing.assert_equal(a.indices[15:].tolist(),[0,1,2,3,15,16,17,18,19,20,21])
    def test_fit(self):
        x=np.array([[0,0],[1,1]]*35,float);y=[0,1]*35;order=[(0,1)]
        a=fit(x,y,order)
        np.testing.assert_equal(a.predict(design([[1/15,2/15],[14/15,14/15]],order)),[0,1])
