import itertools
import unittest
import numpy as np
from fractions import Fraction
from contest_rank_fit import agreement,calibrate,ordinal,WEIGHTS
class RankTest(unittest.TestCase):
    def test_pair_order_independent_literal(self):
        y=np.array([0,1,0,1])
        for xx in itertools.product(range(3),repeat=4):
            p=[xx[i] for i in (1,3)];n=[xx[i] for i in (0,2)]
            self.assertEqual(agreement(np.array(xx),y),sum(Fraction((a>b)*2+(a==b),8) for a in p for b in n))
    def test_cut_fold_cannot_change_weights(self):
        ids=np.arange(36);y=ids%2
        x=np.column_stack([y,1-y,y,np.zeros(len(y))]).astype(float)
        cells=[(x,y,ids)]*3
        before=calibrate(cells)[1]
        swapped=x.copy();swapped[ids%3!=1]=-swapped[ids%3!=1]
        after=calibrate([(swapped,y,ids)]*3)[1]
        self.assertEqual(before,after)
        self.assertEqual(before,(0,0,4))
        self.assertIn(before,WEIGHTS)
