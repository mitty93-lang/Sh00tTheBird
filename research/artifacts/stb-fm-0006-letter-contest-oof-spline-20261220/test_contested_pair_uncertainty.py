import itertools
import math
import unittest
import numpy as np
from contested_pair_uncertainty import lower_beta
class UncertaintyTest(unittest.TestCase):
    def test_integer_beta_against_independent_binomial_tail(self):
        for g in itertools.product(range(3),repeat=3):
            for y in itertools.product(range(2),repeat=3):
                a=lower_beta(np.array(g),y,4,.5,12)
                for i,q in enumerate(a):
                    win=sum(z for key,z in zip(g,y) if key==i); n=g.count(i)+11
                    cdf=sum(math.comb(n,k)*q**k*(1-q)**(n-k) for k in range(win+6,n+1))
                    self.assertAlmostEqual(cdf,.1,places=12)
    def test_unknown_falls_back_and_scale_narrows(self):
        g=np.array([0,0]+[1]*20);z=np.array([0,1]*11)
        a=lower_beta(g,z,3,.5,12)
        self.assertLess(a[2],a[0]);self.assertLess(a[0],a[1]);self.assertLess(a[1],.5)
