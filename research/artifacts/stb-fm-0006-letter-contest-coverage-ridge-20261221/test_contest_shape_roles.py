import itertools
import unittest
import numpy as np
from contest_shape_roles import ShapeRoles,design,loss
class ShapeRolesTest(unittest.TestCase):
    def test_synthetic_numeric_axes_and_free_role_offsets(self):
        x=np.array(list(itertools.product(range(4),range(4),range(4),range(4),range(2))),dtype=float)
        y=((x[:,1]+x[:,2]-x[:,0]-x[:,3])>=1+2*x[:,4]).astype(int)
        m=ShapeRoles().fit(x,y,np.ones(len(x)))
        q=m.predict_proba(x)[:,1].reshape(4,4,4,4,2)
        for d,sign in enumerate((-1,1,1,-1)):
            self.assertTrue(np.all(np.diff(q,axis=d)*sign>=-1e-12))
        self.assertTrue(np.all(np.diff(q,axis=4)<0))
    def test_gradient_against_finite_differences(self):
        r=np.random.default_rng(21)
        x=design(r.normal(size=(24,7))); y=r.integers(0,2,24); q=r.random(24)
        for v in r.normal(size=(24,8)):
            analytical=loss(v,x,y,q)[1]
            numerical=[(loss(v+d,x,y,q)[0]-loss(v-d,x,y,q)[0])/2e-6 for d in 1e-6*np.eye(8)]
            np.testing.assert_allclose(analytical,numerical,atol=1e-8,rtol=0)
