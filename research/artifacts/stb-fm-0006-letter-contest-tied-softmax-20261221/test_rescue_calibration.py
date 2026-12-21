import unittest,numpy as np
from rescue_calibration import crossfit
class Test(unittest.TestCase):
    def test_unusable_cv_holds(self):
        x=np.ones((12,3));y=np.ones(12,dtype=int);ids=np.arange(12)
        self.assertEqual(crossfit([(x,y,ids)])[0],None)
    def test_crossfit_deterministic(self):
        ids=np.arange(90);y=(ids%2==0).astype(int);x=np.stack([y,y,y],axis=1)
        a,m=crossfit([(x,y,ids)]*3);b,n=crossfit([(x,y,ids)]*3)
        self.assertIsNotNone(a);self.assertEqual(a,b)
        np.testing.assert_array_equal(m.coef_,n.coef_)
