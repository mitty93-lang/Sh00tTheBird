import unittest
import numpy as np
from contest_regime_huber import differences,huber
class BoundedInfluenceTest(unittest.TestCase):
    def test_gradient_over_quadratic_and_capped_cases(self):
        r=np.random.default_rng(73);d=r.normal(size=(17,4))
        for v in r.normal(size=(24,4)):
            _,a=huber(v,d)
            q=[(huber(v+e,d)[0]-huber(v-e,d)[0])/2e-6 for e in 1e-6*np.eye(4)]
            np.testing.assert_allclose(a,q,rtol=0,atol=1e-9)
    def test_exact_matching_quadratic_scale_and_capped_gradient(self):
        x=np.zeros((4,407));x[:,4]=1;x[:,30]=1;x[:,0]=[1.,0.,3.,5.]
        ids=np.array([0,0,0,1]);dose=np.array([1,1,2,1]);regime=np.array([0,1,1,0])
        d=differences(x,ids,dose,regime)
        np.testing.assert_array_equal(d,[[1.,0.,0.,0.]])
        self.assertAlmostEqual(huber(np.array([.05,0,0,0]),d)[0],.05**2/4)
        for w in (1.,100.):
            np.testing.assert_allclose(huber(np.array([w,0,0,0]),d)[1],[.05,0,0,0])
