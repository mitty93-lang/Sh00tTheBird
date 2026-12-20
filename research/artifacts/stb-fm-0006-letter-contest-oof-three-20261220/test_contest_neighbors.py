import itertools
import random
import unittest
import numpy as np
from contest_neighbors import build,rank,calibrate
class NeighborsTest(unittest.TestCase):
    def test_fixed_tie_and_scalar_oracle(self):
        rng=random.Random(9)
        for _ in range(48):
            ids=np.array([4,2,8,3,5,1,0,6,4,6,1])
            labels=np.array([rng.randrange(2) for j in ids])
            x=np.array([rng.choices(range(4),k=4) for j in ids],dtype=float)
            model=build(x,labels,ids)
            c,y,s,g=model
            q=np.array(list(itertools.product(range(2),repeat=4)))
            expected=[sum(y[k] for k in sorted(range(len(g)),key=lambda k:(sum(((a-b)/z)**2 for a,b,z in zip(row,c[k],s)),g[k]))[:5])/5 for row in q]
            np.testing.assert_array_equal(rank(model,q),expected)
    def test_short_dev_fit_fails(self):
        ids=np.arange(8);x=np.zeros((8,4));y=ids%2
        self.assertEqual(calibrate([(x,y,ids)])[:2],(None,None))
