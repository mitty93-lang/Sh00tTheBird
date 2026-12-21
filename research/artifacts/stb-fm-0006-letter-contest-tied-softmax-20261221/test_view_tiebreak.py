import unittest,numpy as np
from view_tiebreak import rank
class Check(unittest.TestCase):
    def test_weak_or_conflicting_views(self):
        p=np.array([0,0,0]);o=np.array([.25,.25,.25]);v=np.array([True]*3)
        a=np.array([[26,22],[35,13],[24,24]]);b=np.array([[31,17],[37,11],[46,2]])
        s,k=rank(p,o,v,a,b)
        np.testing.assert_allclose(s,.8*o+.2*(a[:,0]+b[:,0])/96)
        self.assertEqual(k.tolist(),[True,True,False])
