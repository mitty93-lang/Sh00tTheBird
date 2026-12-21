import itertools
import unittest
from rival import rival_gap
class Tests(unittest.TestCase):
 def test_independent_weighted_rank_and_signed_support(self):
  for x,y,z in itertools.product(itertools.product(range(2),repeat=3),repeat=3):
   v=[x,y,z];w=(3,1,2)
   stream=[i for row,m in zip(v,w) for i,n in enumerate(row) for _ in range(n*m)]
   first=sorted(range(3),key=lambda j:(-stream.count(j),j))
   a,b=first[:2]
   self.assertEqual(rival_gap(v,w),(a,sorted(row[a]-row[b] for row in v)[0]))
