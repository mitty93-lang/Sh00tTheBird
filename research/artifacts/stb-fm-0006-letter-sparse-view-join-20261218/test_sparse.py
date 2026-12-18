import unittest
from itertools import product
from sparse_join import unique_pairs
class Checks(unittest.TestCase):
 def test_set_oracle_over_all_dropout_patterns(self):
    n=0
    for keys in product((0,1),repeat=4):
        for l,r in product(range(16),repeat=2):
            left=[(i,k) for i,k in enumerate(keys) if l>>i&1]
            right=[(i,k) for i,k in reversed(list(enumerate(keys))) if r>>i&1]
            expected={(i,j) for i,k in left for j,m in right if k==m and sum(x==k for _,x in left)==sum(x==k for _,x in right)==1}
            self.assertEqual(unique_pairs(left,right),sorted(expected));n+=1
    self.assertEqual(n,4096)
 def test_ambiguity_can_become_false_uniqueness(self):
    self.assertEqual(unique_pairs([(1,'K'),(2,'K')],[(1,'K'),(2,'K')]),[])
    self.assertEqual(unique_pairs([(1,'K')],[(2,'K')]),[(1,2)])
