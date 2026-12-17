import itertools,unittest
from class_gate import accept,select,thresholds
class Selection(unittest.TestCase):
    def test_exhaustive_oracle_with_ties(self):
        checks=0
        for scores in itertools.product((.1,.4,.9),repeat=4):
            for mask in itertools.product((False,True),repeat=4):
                obs=list(zip(scores,mask))
                for m in range(1,5):
                    valid=[]
                    for t in set(scores):
                        chosen=[good for score,good in obs if score>=t]
                        if len(chosen)>=m and sum(chosen)/len(chosen)>=.98:valid.append(t)
                    self.assertEqual(select(obs,m),min(valid) if valid else None)
                    checks+=1
        self.assertEqual(checks,5184)
    def test_exact_boundary_order_absence_and_agreement(self):
        obs=[(0,.9,True)]*49+[(0,.8,False)]+[(1,.3,True)]*19+[(2,.7,True)]*20
        q=thresholds(obs)
        self.assertEqual(q,thresholds(reversed(obs)))
        self.assertEqual(q[:4],[.8,None,.7,None])
        self.assertTrue(accept(0,.8,True,q))
        self.assertFalse(accept(0,.8,False,q))
        self.assertFalse(accept(1,1,True,q))
