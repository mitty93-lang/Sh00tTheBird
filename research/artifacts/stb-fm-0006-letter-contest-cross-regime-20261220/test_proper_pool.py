import unittest
import numpy as np
from proper_pool import calibrate,blend
class Compare(unittest.TestCase):
    def test_brute_grid_and_endpoints(self):
        rng=np.random.default_rng(712)
        for _ in range(36):
            p=rng.dirichlet([1,1,1],size=12);q=rng.dirichlet([1,1,1],size=12)
            y=rng.integers(0,3,12);t=np.eye(3)[y]
            w=calibrate(p,q,y)
            oracle=min(np.square(blend(p,q,m)-t).sum() for m in np.linspace(0,1,1001))
            self.assertLessEqual(np.square(blend(p,q,w)-t).sum(),oracle+1e-12)
        self.assertEqual(calibrate([[1,0]],[[0,1]],[1]),1)
        self.assertEqual(calibrate([[1,0]],[[0,1]],[0]),0)
        self.assertEqual(calibrate([[1,0]],[[1,0]],[0]),.5)
    def test_invalid(self):
        with self.assertRaises(ValueError): calibrate([[1,0]],[[1,0]],[2])
