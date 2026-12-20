import unittest
import itertools
import numpy as np
from set_intersect import fit,select
class Check(unittest.TestCase):
    def test_boolean_matrix(self):
        for x in itertools.product(range(3),repeat=6):
            a,b=np.array([x[:3]]),np.array([x[3:]])
            r,ok=select(a,b,(1,2))
            expected=set(i for i,z in enumerate(x[:3]) if z>=1)&set(i for i,z in enumerate(x[3:]) if z>=2)
            self.assertEqual(bool(ok[0]),len(expected)==1)
            if ok[0]:self.assertEqual(r[0],expected.pop())
    def test_exact_calibration(self):
        a=np.arange(10).reshape(-1,1);self.assertEqual(fit(a,a*2,[0]*10),(1,2))
