import itertools,unittest,numpy as np
from spline_confirm import rank
class Check(unittest.TestCase):
    def test_exhaustive_labels(self):
        for q in itertools.product(range(3),repeat=6):
            a=np.array([q[:3]],float);b=np.array([q[3:]],float);p,m,k=rank(a,b)
            hit={i for i,x in enumerate(q[:3]) if x==max(q[:3])}
            hit2={i for i,x in enumerate(q[3:]) if x==max(q[3:])}
            self.assertEqual(bool(k[0]),hit==hit2 and len(hit)==1)
            v=sorted((a[0]+b[0])/2)
            self.assertEqual(m[0],v[-1]-v[-2])
            if k[0]:self.assertIn(p[0],hit)
