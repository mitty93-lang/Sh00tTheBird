import itertools,unittest
from spline_recovery import cutoff
class Check(unittest.TestCase):
    def test_brute_ties(self):
        scores=[.75,.75,.5,.4,.4,.2]
        for v in itertools.product((0,1),repeat=6):
            for e in ((1,1,1,1,1,1),(0,1,1,0,1,1)):
                candidates=[]
                for t in set(scores):
                    a=[h for s,h,k in zip(scores,v,e) if k and s>=t]
                    if len(a)>=2 and sum(a)*10>=9*len(a):candidates.append(t)
                self.assertEqual(cutoff(scores,v,e,2),min(candidates,default=None))
    def test_no_evidence(self):
        self.assertIsNone(cutoff([1],[True],[True]))
