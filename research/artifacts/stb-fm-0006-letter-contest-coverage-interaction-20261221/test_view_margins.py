import unittest,numpy as np
from view_margins import score
class Check(unittest.TestCase):
    def test_veto(self):
        k=np.array([0,1,0,2]);m=np.ones(4);v=np.array([True]*4)
        a=np.array([[40,7,1],[5,30,13],[24,24,0],[0,5,43]])
        b=np.array([[30,10,8],[3,40,5],[33,15,0],[20,20,8]])
        g,ok=score(k,m,v,a,b)
        self.assertEqual(ok.tolist(),[True,True,False,False])
        np.testing.assert_allclose(g[:2],[20/48,17/48])
