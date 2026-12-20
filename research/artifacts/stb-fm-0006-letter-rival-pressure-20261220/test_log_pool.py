import math
import unittest
import numpy as np
from log_pool import log_pool
class Compare(unittest.TestCase):
    def test_oracle(self):
        rng=np.random.default_rng(1934)
        for _ in range(64):
            a,b=(rng.dirichlet([1,1,1,1],size=12) for _ in range(2))
            q=log_pool(a,b)
            for u,v,w in zip(a,b,q):
                e=[math.exp((math.log(x+.001)+math.log(y+.001))*.5) for x,y in zip(u,v)]
                np.testing.assert_allclose(w,[p/sum(e) for p in e],rtol=1e-13)
    def test_missing_and_symmetry(self):
        a=[[1,0,0]];b=[[0,1,0]]
        np.testing.assert_equal(log_pool(a,b),log_pool(b,a))
        self.assertGreater(log_pool(a,b)[0,2],0)
        self.assertAlmostEqual(float(log_pool(a,b).sum()),1)
