import itertools
import unittest
import numpy as np
from forest import make_forest,gaps
class Tests(unittest.TestCase):
 def test_gap_against_independent_pair_oracle(self):
  for row in itertools.product(range(4),repeat=3):
   k,score=gaps(np.asarray([row],dtype=float))
   expect=max(range(3),key=row.__getitem__)
   self.assertEqual(int(k[0]),expect)
   self.assertEqual(score[0],row[expect]-max(row[j] for j in range(3) if j!=expect))
 def test_actual_forest_retrains_deterministically(self):
  x=np.array([[i,i%3] for i in range(40)])
  y=np.array([i//20 for i in range(40)])
  a=make_forest(x,y);b=make_forest(x,y)
  np.testing.assert_array_equal(a.predict_proba(x),b.predict_proba(x))
  np.testing.assert_array_equal(a.predict(x),y)
