import itertools,unittest,numpy as np
from fractions import Fraction
from specialist_rescue import fit_rescue,features
class Test(unittest.TestCase):
    def test_exact_rank(self):
        s=[.1,.2,.2,.3,.4]
        for c,e in itertools.product(itertools.product([0,1],repeat=5),repeat=2):
            valid=[]
            for q in {s[i] for i in range(5) if e[i]}:
                x=[c[i] for i in range(5) if e[i] and s[i]>=q]
                if len(x)>=2 and Fraction(sum(x),len(x))>=Fraction(2,3):valid.append(q)
            self.assertEqual(fit_rescue(s,e,c,2,Fraction(2,3)),min(valid,default=None))
    def test_never_override(self):
        a,b=features(np.array([0,1,2]),np.array([0,0,2]),np.array([.3,.1,.1]),np.array([.1,.3,.2]),.2)
        self.assertEqual(a.tolist(),[False,False,True])
        self.assertEqual(b.tolist(),[.1,.1,.1])
