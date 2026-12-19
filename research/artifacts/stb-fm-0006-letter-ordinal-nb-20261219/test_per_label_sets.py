import unittest
import numpy as np
from per_label_sets import fit
class Check(unittest.TestCase):
    def test_independent_order_statistic(self):
        rng=np.random.default_rng(113)
        for _ in range(64):
            x,y=rng.integers(0,17,(2,100,3)); c=[0]*39+[1]*45+[2]*16
            oracle=[]
            for a,f in ((x,8),(y,9)):
                out=[]
                for k in range(3):
                    q=[int(r[k]) for r,l in zip(a,c) if l==k]
                    idx=len(q)//10
                    out.append(min(v for v in set(q) if sum(t<=v for t in q)>idx) if len(q)>=20 else f)
                oracle.append(out)
            self.assertEqual(fit(x,y,c,(8,9)),oracle)
