from itertools import product
from collections import Counter
import unittest
from stress_gate import reserve_grid,paired
class IndependentOracle(unittest.TestCase):
 def test_two_balanced_distinct_partitions(self):
    masks=reserve_grid();self.assertEqual(len(set(masks)),8)
    self.assertEqual(Counter(x for mask in masks for x in mask),dict.fromkeys(range(16),2))
    self.assertTrue(all(len(m)==4 and len({i//4 for i in m})==4 for m in masks))
 def test_independent_frozen_paired_table(self):
    paths=list(product((False,True),repeat=4));count=0
    for a,b in product(paths,repeat=2):
        got=paired(a,b)
        self.assertEqual(list(got.values()),[len([i for i in range(4) if (a[i],b[i])==k]) for k in ((True,True),(True,False),(False,True),(False,False))]);count+=1
    self.assertEqual(count,256)
