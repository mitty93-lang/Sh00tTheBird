import unittest,itertools,numpy as np
from fractions import Fraction as F
from source_percentile import percentile
class Test(unittest.TestCase):
    def test_independent_exact_percentile_oracle(self):
        s=np.array([[0,1,0],[1,1,2],[2,3,3]])
        for x in itertools.product(range(5),repeat=3):
            r=sorted(F(sum(a[i]<=x[i] for a in s),len(s)) for i in range(3))
            self.assertAlmostEqual(percentile(s,np.array([x]),True)[0],float(r[0]/(1+r[-1]-r[0])))
