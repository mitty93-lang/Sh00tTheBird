import unittest
import numpy as np
from smooth_pairs import variants,fit_smooth
class Check(unittest.TestCase):
    def test_edges(self):
        z=variants(np.array([[0,255]]))
        self.assertEqual([r[0].tolist() for r in z],[[0,255],[0,239],[16,255],[0,254],[1,255]])
    def test_count_mass(self):
        x=np.array([[0,0],[1,1],[1,1]],float);m=fit_smooth(x,[0,1,1],[(0,1)])
        t=m.category_count_[0]
        np.testing.assert_allclose(t.sum(axis=1),[1,2])
        self.assertEqual((t[0,0],t[0,1],t[0,16]),(.75,.125,.125))
