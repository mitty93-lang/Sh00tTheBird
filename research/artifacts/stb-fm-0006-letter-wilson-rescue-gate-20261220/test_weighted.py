import itertools
import unittest
from weighted import choose, infer, GRID
class Tests(unittest.TestCase):
 def test_integer_score_oracle(self):
  opts=[(0,48),(24,24),(48,0)]
  for cols,w in itertools.product(itertools.product(opts,repeat=3),GRID):
   normalized=[sum(w[j]*cols[j][k] for j in range(3))/288 for k in range(2)]
   k=max(range(2),key=normalized.__getitem__)
   self.assertEqual(infer(cols,w),(k,round(normalized[k]*288)))
 def test_exact_objective_and_equal_tie(self):
  rows=[[(48,0),(0,48),(0,48)],[(0,48),(48,0),(48,0)]]
  w,loss=choose(rows,[0,1])
  self.assertEqual(w,(4,1,1))
  self.assertEqual(loss[w],4*96**2)
  self.assertEqual(choose([[(48,0)]*3],[0])[0],(2,2,2))
