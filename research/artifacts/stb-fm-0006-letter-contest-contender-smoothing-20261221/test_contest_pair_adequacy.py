import itertools
import unittest
import numpy as np
from contest_pair_adequacy import Candidate, coverage_batch, coverage_features

class Stub:
    def __init__(self,p): self.p=np.asarray(p)
    def predict_proba(self,x):
        assert x.shape==(3,2)
        return np.column_stack((1-self.p,self.p))

class CoverageTest(unittest.TestCase):
    def test_coverage_is_role_invariant_and_includes_neither(self):
        vals=list(itertools.product(range(3),repeat=3))
        p,r,y=map(np.asarray,zip(*vals))
        f=np.column_stack((p,r));b=f[:,::-1]
        ok=p!=r;ids=np.arange(len(p))
        got=coverage_batch(f,b,ok,p,r,y,ids)
        expected=[(k,int(a==l or c==l)) for k,(a,c,l) in enumerate(vals) if a!=c]
        self.assertEqual(list(zip(got[2],got[1])),expected)
        self.assertEqual(sum(got[1]==0),6)
        np.testing.assert_array_equal(coverage_features(f,b),coverage_features(b,f))

    def test_product_probabilities_and_column_routing(self):
        m=object.__new__(Candidate)
        m.width=2;m.conditional=Stub([1,.5,.1]);m.coverage=Stub([0,.5,1])
        np.testing.assert_allclose(m.predict_proba(np.zeros((3,4))),[[1,0],[.75,.25],[.9,.1]])
