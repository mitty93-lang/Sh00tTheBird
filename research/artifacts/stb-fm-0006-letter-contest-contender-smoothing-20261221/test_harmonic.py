import unittest
import itertools
from harmonic import harmonic
class Check(unittest.TestCase):
    def test_oracle(self):
        p=list(itertools.product(range(1,65),repeat=2))
        _,q,ok=harmonic([[a,0] for a,b in p],[[b,0] for a,b in p])
        for (a,b),r,k in zip(p,q,ok):
            self.assertTrue(k)
            self.assertAlmostEqual(r,2/(1/a+1/b))
    def test_disagree(self):
        _,_,ok=harmonic([[3,1]],[[1,3]])
        self.assertFalse(ok[0])
