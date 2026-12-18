from itertools import combinations,product
import unittest
import numpy as np
from cross_layout import route,project,LAYOUTS
class Matrix(unittest.TestCase):
 def test_full_route_domain(self):
    count=0
    for k in range(17):
        for a in combinations(range(16),k):
            want='hold' if a not in ((0,5,10,15),(11,12,13,14)) else 'A' if a[0]==11 else 'B'
            self.assertEqual(route(a),want);count+=1
    self.assertEqual(count,65536)
 def test_independent_projection(self):
    n=0;base=np.arange(1,17)[None,:]
    for m,r in product(LAYOUTS.values(),repeat=2):
        got=project(base,m,r).ravel().tolist()
        expect=[v if v-1 not in m else 0 for v in range(1,17) if v-1 not in r]
        self.assertEqual(got,expect);n+=len(got)
    self.assertEqual(n,48)
