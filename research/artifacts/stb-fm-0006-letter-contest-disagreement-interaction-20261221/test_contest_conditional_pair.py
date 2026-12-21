import itertools
import unittest
import numpy as np
from contest_conditional_pair import exclusive,contrast

class ConditionalPairTest(unittest.TestCase):
    def test_exhaustive_three_letters_and_eligibility(self):
        grid=list(itertools.product(range(3),range(3),range(3),(False,True)))
        p,r,y,e=map(np.asarray,zip(*grid))
        ids=np.arange(len(grid))
        f=np.column_stack((p,r,p+r))
        b=np.column_stack((r,p,p+r))
        x,z,i=exclusive(f,b,e,p,r,y,ids)
        retained=[n for n,(a,c,l,ok) in enumerate(grid) if ok and a!=c and l in (a,c)]
        n=len(retained)
        self.assertEqual(n,12)
        np.testing.assert_array_equal(i,retained*2)
        np.testing.assert_array_equal(x[n:],-x[:n])
        np.testing.assert_array_equal(x[:,2],0)
        self.assertEqual(z.tolist(),[int(grid[j][0]==grid[j][2]) for j in retained]+[int(grid[j][1]==grid[j][2]) for j in retained])
    def test_common_feature_offsets_cancel(self):
        f=np.array([[2.,7.,3.],[8.,4.,2.]])
        b=np.array([[3.,2.,4.],[7.,6.,2.]])
        d=np.array([[666.,2.,0.],[-45.,7.,3.]])
        np.testing.assert_array_equal(contrast(f+d,b+d),contrast(f,b))
