import unittest
from fractions import Fraction
import numpy as np
from contest_regime_support import regime_share
class RegimeSupportTest(unittest.TestCase):
    def test_literal_fraction_and_scale_invariance(self):
        for d in range(51):
            for r in range(51):
                q=regime_share(d,r)
                self.assertEqual(q,float(Fraction(r,d+r)) if d+r else 0.)
                self.assertEqual(q,regime_share(7*d,7*r))
    def test_fixed_psd_penalty_cannot_be_larger_than_unscaled(self):
        a=np.array([[3.,1.,0.,0.],[1.,2.,1.,0.],[0.,1.,3.,0.],[0.,0.,0.,4.]])
        for d,r in ((0,0),(200,20),(1,32),(30,0)):
            q=regime_share(d,r)
            self.assertTrue(np.all(np.linalg.eigvalsh(a-a*q)>=-1e-12))
        with self.assertRaises(ValueError):regime_share(-1,2)
