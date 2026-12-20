import itertools
import unittest
from margin import margin
from weighted import infer
class Tests(unittest.TestCase):
 def test_vote_and_runoff_oracle(self):
  for first,second,third in itertools.product(itertools.product(range(2),repeat=3),repeat=3):
   vs=[first,second,third];weights=(3,1,2)
   possible=[k for v,w in zip(vs,weights) for k,n in enumerate(v) for _ in range(w*n)]
   k=max(range(3),key=possible.count)
   actual=margin(vs,weights)
   self.assertEqual(actual,(k,possible.count(k)-max(possible.count(j) for j in range(3) if k!=j)))
   self.assertEqual(k,infer(vs,weights)[0])
 def test_zero_margin_on_tie(self):
  self.assertEqual(margin([(0,1),(1,0),(1,0)],(3,1,2)),(0,0))
