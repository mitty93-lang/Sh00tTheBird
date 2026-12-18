import itertools
import unittest
from floor_vote import floor_vote
class Tests(unittest.TestCase):
 def test_exact_weakest_branch_oracle(self):
  for x,y,z in itertools.product(itertools.product(range(2),repeat=3),repeat=3):
   v=[x,y,z];w=(3,1,2)
   stream=[i for row,m in zip(v,w) for i,n in enumerate(row) for _ in range(n*m)]
   k=max(range(3),key=stream.count)
   counts=[[i for i,n in enumerate(a) for _ in range(n)].count(k) for a in v]
   self.assertEqual(floor_vote(v,w),(k,sorted(counts)[0]))
