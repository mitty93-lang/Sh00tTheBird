import unittest,itertools,numpy as np
from fractions import Fraction
from reference_envelope import envelope
class Test(unittest.TestCase):
    def test_exhaustive_oracle(self):
        a=[np.array([[j,0,2],[0,j,1],[2,3,j]]) for j in range(3)]
        for v in itertools.product(range(5),repeat=3):
            want=min(Fraction(sum(x[k]<=v[k] for x in z),len(z)) for z in a for k in range(3))
            self.assertEqual(envelope(a,np.array([v]))[0],float(want))
