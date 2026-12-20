import itertools,unittest,numpy as np
from view_b_rescue import eligible
class Test(unittest.TestCase):
    def test_acceptance_oracle(self):
        for x,y,z in itertools.product(range(9),repeat=3):
            c,r,b=[np.array([[v/8,1-v/8]]) for v in (x,y,z)]
            p,g,ok=eligible(c,r,b,.25)
            self.assertEqual(bool(ok[0]),abs(2*x-8)<2 and (y>=4)==(z>=4))
            self.assertEqual(float(g[0]),min(abs(2*y-8),abs(2*z-8))/8)
