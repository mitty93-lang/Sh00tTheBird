import itertools
import unittest
import numpy as np
from contested_spline import Spline
class SplineTest(unittest.TestCase):
    def test_actual_nonlinear_monotonic_directions(self):
        x=np.array(list(itertools.product(range(5),repeat=4)),dtype=float)/4
        y=(x[:,1]+x[:,2]>x[:,0]+x[:,3]).astype(int)
        m=Spline().fit(x,y); output=m.predict_proba(x)[:,1].reshape((5,)*4)
        self.assertGreater(np.ptp(output),.5)
        for j,sign in enumerate((-1,1,1,-1)):
            self.assertTrue(np.all(sign*np.diff(output,axis=j)>=-1e-13))
    def test_literal_design_and_unseen_does_not_change_knots(self):
        x=np.array([[0,0,0,0],[1,1,1,1],[2,2,2,2],[3,3,3,3]],dtype=float)
        y=np.array([0,1,0,1]);m=Spline().fit(x,y)
        old=m.knots.copy()
        query=np.array([[10,-5,2,3]],dtype=float); z=[-10,-5,2,-3]
        expect=[1]+z+[max(0,v-k) for row in old for v,k in zip(z,row)]
        np.testing.assert_array_equal(m.design(query)[0],expect)
        m.predict_proba(query)
        np.testing.assert_array_equal(m.knots,old)
