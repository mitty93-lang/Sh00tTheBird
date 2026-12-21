import unittest
from fractions import Fraction
import numpy as np
from scipy.special import betainc
from contested_pair_hierarchy import table
class HierarchyTest(unittest.TestCase):
    def test_parent_excludes_same_pair_in_correct_role(self):
        rows=[(0,1,1),(0,1,0),(1,0,0),(0,2,1),(2,1,0),(2,3,1),(3,0,0)]
        p,r,y=np.asarray(rows).T
        t=table(p,r,y);g=Fraction(sum(y),len(y))
        for a in range(26):
            for b in range(26):
                L=[z for n,m,z in rows if n==a and m!=b];R=[z for n,m,z in rows if m==b and n!=a]
                q=[z for n,m,z in rows if sorted((n,m))==sorted((a,b))]
                center=((sum(L)+12*g)/(len(L)+12)+(sum(R)+12*g)/(len(R)+12))/2
                alpha=sum(q)+12*center; beta=len(q)-sum(q)+12*(1-center)
                self.assertAlmostEqual(betainc(float(alpha),float(beta),t[a,b]),.1,places=12)
        self.assertNotEqual(t[0,1],t[1,0])
