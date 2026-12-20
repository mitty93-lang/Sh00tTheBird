import itertools
import unittest
from collections import Counter
from fractions import Fraction
import numpy as np
from contest_identity_weight import weights
class IdentityWeightTest(unittest.TestCase):
    def test_exhaustive_profiles_against_fraction_oracle(self):
        for n in range(1,7):
            for ids in itertools.product(range(3),repeat=n):
                c=Counter(ids)
                a=weights(ids)
                np.testing.assert_array_equal(a,[float(Fraction(1,c[i])) for i in ids])
                for i in c:self.assertAlmostEqual(sum(w for k,w in zip(ids,a) if k==i),1)
    def test_no_rows(self):
        self.assertEqual(len(weights(np.array([],dtype=int))),0)
