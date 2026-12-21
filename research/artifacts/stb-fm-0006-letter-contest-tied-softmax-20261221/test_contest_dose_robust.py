import unittest
import numpy as np
from contest_dose_robust import objective,DoseRobust
class DoseTest(unittest.TestCase):
    def test_gradient_against_central_difference(self):
        rng=np.random.default_rng(19)
        groups=np.array([0,1,2]*8)
        z=np.column_stack([np.ones(24),rng.normal(size=(24,4))])
        y=rng.integers(0,2,24);q=rng.uniform(.2,1,24)
        for w in rng.normal(size=(32,5)):
            _,grad=objective(w,z,y,groups,q)
            literal=[(objective(w+d,z,y,groups,q)[0]-objective(w-d,z,y,groups,q)[0])/2e-6 for d in np.eye(5)*1e-6]
            np.testing.assert_allclose(grad,literal,atol=1e-8,rtol=0)
    def test_clean_runtime_and_missing_group(self):
        g=np.array([0,1,2]*8);x=np.arange(24)[:,None]/24;y=(x[:,0]>.5)
        m=DoseRobust().fit(x,y,g,np.ones(24))
        self.assertGreater(m.predict_proba(x)[-1,1],m.predict_proba(x)[0,1])
        with self.assertRaises(ValueError):DoseRobust().fit(x,y,g%2,np.ones(24))
