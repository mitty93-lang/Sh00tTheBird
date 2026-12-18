from itertools import combinations,permutations
import unittest
from specialist import choose,OBS
class Checks(unittest.TestCase):
 def test_exhaustive_availability_contract(self):
    n=0
    for k in range(17):
        for s in combinations(range(16),k):
            self.assertEqual(choose(s),'clean' if k==0 else 'specialist' if len(set(s)&set(OBS))==0 and k==4 else 'hold')
            n+=1
    self.assertEqual(n,65536)
 def test_reorder_and_invalid(self):
    for s in permutations([11,12,13,14]):self.assertEqual(choose(s),'specialist')
    with self.assertRaises(ValueError):choose([11,11])
