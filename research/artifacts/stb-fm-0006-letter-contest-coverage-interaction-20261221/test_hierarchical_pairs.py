import unittest,numpy as np
from hierarchical_pairs import multiscale,fit
class Check(unittest.TestCase):
    def test_coarse_adjacent(self):
        a=multiscale(np.array([[0,0],[1/15,2/15],[1,1]]),[(0,1)])
        self.assertEqual(a.shape,(3,272))
        self.assertEqual(a.indices.tolist(),[0,256,18,256,255,271])
    def test_fitted_nearby_bins(self):
        y=[0,1]*30;a=np.array([[0,0],[1,1]]*30);o=[(0,1)]
        m=fit(a,y,o)
        np.testing.assert_equal(m.predict(multiscale([[1/15,2/15],[14/15,14/15]],o)),[0,1])
