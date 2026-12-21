import itertools
import unittest
import numpy as np
from contested_directed_features import directed
class DirectedFeatureTest(unittest.TestCase):
    def test_oriented_pair_is_antisymmetric(self):
        p,r=np.array(list(itertools.product(range(26),repeat=2))).T
        a=np.eye(26)[r]; b=np.eye(26)[p]
        x=directed(a,b,b,p)
        self.assertEqual(x.shape,(676,758))
        for i,(q,t) in enumerate(zip(p,r)):
            np.testing.assert_array_equal(x[i,407:],-x[26*t+q,407:])
            self.assertEqual(int(np.count_nonzero(x[i,407:])),int(q!=t))
