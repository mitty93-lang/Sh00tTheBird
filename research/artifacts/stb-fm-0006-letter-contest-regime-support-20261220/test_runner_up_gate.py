import itertools
import unittest
import numpy as np
from runner_up_gate import score
class GateTest(unittest.TestCase):
    def test_discrete_profiles_against_sorted_oracle(self):
        for a in itertools.product((0.,1.,2.),repeat=4):
            for j in range(4):
                top,second=sorted(a,reverse=True)[:2]
                ok=top>second and a[j]==second and a.count(second)==1
                got,r=score(np.array([a]),np.array([j]))
                self.assertEqual(bool(got[0]),ok)
                self.assertEqual(r[0],a[j]/top if top else 0)
