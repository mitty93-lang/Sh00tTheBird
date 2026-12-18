import unittest
from itertools import product
from merge_gate import merge
class Tests(unittest.TestCase):
 def test_complete_independent_two_coordinate_oracle(self):
    n=0
    for a,b in product(list(product((None,0,1),repeat=2)),repeat=2):
        valid=[set(x for x in t if x is not None) for t in zip(a,b)]
        if max(map(len,valid))>1:
            with self.assertRaises(ValueError):merge(a,b)
        else:
            self.assertEqual(merge(a,b),[next(iter(x),None) for x in valid])
            self.assertEqual(merge(a,b),merge(b,a))
        n+=1
    self.assertEqual(n,81)
 def test_mismatched_lengths(self):
    with self.assertRaises(ValueError):merge([1],[])
