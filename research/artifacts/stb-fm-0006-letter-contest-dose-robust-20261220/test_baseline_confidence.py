import unittest,itertools,numpy as np
from baseline_confidence import blend
class Test(unittest.TestCase):
    def test_independent_pair_oracle(self):
        for a,b in itertools.product(range(9),repeat=2):
            self.assertEqual(blend(np.array([a/8]),np.array([b/8]),.5)[0],min(a/8,b/4,1))
