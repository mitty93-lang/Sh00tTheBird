import itertools
import unittest
import numpy as np
from widened_rank import score,support
class TopThreeTest(unittest.TestCase):
    def test_worst_tied_rank_against_permutations(self):
        for a in itertools.product((0.,1.,2.),repeat=4):
            orders=[p for p in itertools.permutations(range(4)) if [a[i] for i in p]==sorted(a,reverse=True)]
            for i in range(4):
                ranks=[p.index(i) for p in orders]
                self.assertEqual(bool(score(np.array([a]),np.array([i]))[0][0]),min(ranks)>0 and max(ranks)<3)
    def test_common_support_not_independent_support(self):
        self.assertEqual(support([[(2,1)]*9+[(1,0)],[(3,1)]*8+[(1,0)]*2]),8)
        self.assertEqual(support([[(2,0)],[(3,1)]]),0)
