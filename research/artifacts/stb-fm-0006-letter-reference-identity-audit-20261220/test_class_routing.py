import unittest,itertools,numpy as np
from class_routing import select,mix
class Test(unittest.TestCase):
    def test_gate_oracle(self):
        for a,b,c,d,l,m in itertools.product(range(3),repeat=6):
            x=[(0,2,1,1),(.3,l,a,b),(.6,m,c,d)]
            y=next(v for v in sorted(x,key=lambda t:(t[1],t[0])) if v[2]>=1 and v[3]<=1)
            self.assertEqual(select(x,1,1),y)
    def test_routes_from_control_prediction(self):
        p=np.array([[.6,.4],[.4,.6],[.5,.5]]);q=p[:,::-1]
        np.testing.assert_allclose(mix(p,q,[0,1]),[[.6,.4],[.6,.4],[.5,.5]])
