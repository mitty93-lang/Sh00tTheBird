import unittest,itertools,numpy as np
from rival_pressure import rival_pressure
class Test(unittest.TestCase):
    def test_sort_oracle_and_ties(self):
        for x in itertools.product(range(4),repeat=4):
            a=list(x);p=max(a);a.remove(p);q=max(a);a.remove(q);r=max(a)
            self.assertEqual(rival_pressure(np.array([x]))[0],p-(q+r)/2)
