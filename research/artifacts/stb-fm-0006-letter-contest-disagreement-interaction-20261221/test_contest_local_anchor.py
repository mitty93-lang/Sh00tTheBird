import unittest
import numpy as np
from contest_local_anchor import anchor,align
class LocalAnchorTest(unittest.TestCase):
    def test_literal_rank_boundary_and_ties(self):
        rng=np.random.default_rng(8)
        for n in range(2,160):
            a=rng.integers(0,11,(n,4))/10
            b=rng.integers(0,11,(n,4))/10
            z=[sorted(map(lambda ab:(ab[0]+ab[1])/2,zip(u,v))) for u,v in zip(a,b)]
            target=n*85//100
            self.assertEqual(anchor(a,b),sorted([q[-1]-q[-2] for q in z],reverse=True)[target-1])
    def test_uses_only_nominal_excluded_ids(self):
        class Head:
            def predict_proba(self,x):return np.asarray([[.7,.3] for _ in x])
        requests=[]
        def matrix(rows,ids,cols,dose):
            requests.append((tuple(ids),cols,dose));return ids
        v=list(align(None,[([7,11,13],(Head(),None,Head()))],(1,),(2,),matrix))
        self.assertAlmostEqual(v[0][2],.4)
        self.assertEqual(requests,[((7,11,13),(1,),0),((7,11,13),(2,),0)])
