import unittest
from itertools import product
from pairing import cyclic_groups,union
class Checks(unittest.TestCase):
 def test_all_synthetic_collisions(self):
    n=0
    for keys in product(range(3),repeat=5):
        route=cyclic_groups(keys)
        self.assertEqual(sorted(route),list(range(5)))
        for i,j in enumerate(route):
            self.assertEqual(keys[i],keys[j])
            self.assertEqual(i==j,keys.count(keys[i])==1)
            self.assertEqual(union([1],[1],'identity',i,j),[1] if i==j else None)
        n+=1
    self.assertEqual(n,243)
 def test_overlap_conflict(self):
    self.assertIsNone(union([1,None],[2,3],'strict',0,0))
    self.assertEqual(union([1,None],[2,3],'trust_left_overlap',0,0),[1,3])
