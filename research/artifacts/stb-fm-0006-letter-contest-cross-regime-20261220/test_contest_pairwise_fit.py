import itertools
import math
import unittest
import numpy as np
from contest_pairwise_fit import objective,pairs,PairRank
class PairwiseTest(unittest.TestCase):
    def test_literal_pair_expansion_and_gradient(self):
        rng=np.random.default_rng(20)
        for _ in range(32):
            g=np.arange(18)%3
            x=rng.normal(size=(18,5));y=np.arange(18)%2;q=rng.uniform(.1,2,18);w=rng.normal(size=5)
            blocks=list(pairs(x,y,g,q))
            val,grad=objective(w,x,blocks,q.sum())
            expected=[]
            for k in range(3):
                obs=[(x[i]-x[j],q[i]*q[j]) for i,j in itertools.product(range(18),repeat=2)
                     if g[i]==g[j]==k and y[i]==1 and y[j]==0]
                expected.append(sum(m*math.log1p(math.exp(-float(v@w))) for v,m in obs)/sum(m for _,m in obs))
            self.assertAlmostEqual(val,sum(expected)/3+(w@w)/2/q.sum())
            dif=[(objective(w+d,x,blocks,q.sum())[0]-objective(w-d,x,blocks,q.sum())[0])/2e-6 for d in np.eye(5)*1e-6]
            np.testing.assert_allclose(grad,dif,rtol=0,atol=1e-8)
    def test_opposite_scores_order_true_training_pairs(self):
        g=np.arange(18)%3;y=np.arange(18)%2;x=y[:,None].astype(float)
        fit=PairRank().fit(x,y,g,np.ones(18))
        self.assertGreater(fit.predict_proba(np.array([[1.]])).item(1),.5)
