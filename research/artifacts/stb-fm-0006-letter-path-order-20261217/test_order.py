from itertools import product
import unittest
from path_order import flipped,intersection
from ladder_gate import ladder
from stress_gate import reserve_grid
class Tests(unittest.TestCase):
 def test_alternative_nesting(self):
    for mask in reserve_grid():
        a,b=ladder(mask),flipped(mask)
        self.assertEqual([a[i] for i in (0,2,4)],[b[i] for i in (0,2,4)])
        self.assertTrue(all(set(x)<set(y) for x,y in zip(b,b[1:])))
        self.assertNotEqual(a[1],b[1]);self.assertNotEqual(a[3],b[3])
 def test_independent_intersection(self):
    for a,b in product((None,0,1,2),repeat=2):
        self.assertEqual(intersection(a,b),next(iter({a}&{b}),None))
