import unittest,itertools
import numpy as np
from tree_spline_recovery import assess
class Check(unittest.TestCase):
    def test_unique_all_models(self):
        x=np.array(list(itertools.product(range(2),repeat=9))).reshape(-1,3,3)
        a,b,c=x[:,0],x[:,1],x[:,2]
        k,g,ok=assess(a,b,c)
        for r,p,m,accept in zip(x,k,g,ok):
            arg=[set(np.where(v==max(v))[0]) for v in r]
            self.assertEqual(bool(accept),arg[0]==arg[1]==arg[2] and len(arg[0])==1)
            if accept:self.assertEqual(m,1)
