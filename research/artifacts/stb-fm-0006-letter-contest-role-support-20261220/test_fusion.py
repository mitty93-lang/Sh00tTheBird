import itertools
import unittest
from fusion import fused,threshold
class Tests(unittest.TestCase):
 def test_integer_vote_oracle(self):
  opts=list(itertools.product(range(3),repeat=2))
  for triplet in itertools.product(opts,repeat=3):
   seq=[k for v in triplet for k,n in enumerate(v) for _ in range(n)]
   expected=max(range(2),key=seq.count)
   self.assertEqual(fused(triplet),(expected,seq.count(expected)))
 def test_threshold_coverage_and_ties(self):
  self.assertEqual(threshold([1,7,3,3,9],3),3)
  for n in range(1,6):
   c=[7,7,6,5,1];q=threshold(c,n)
   self.assertGreaterEqual(sum(x>=q for x in c),n)
   self.assertLess(sum(x>q for x in c),n)
