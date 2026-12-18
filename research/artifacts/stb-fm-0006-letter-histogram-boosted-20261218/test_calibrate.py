import itertools
import unittest
from calibrate import infer, GRID
class Tests(unittest.TestCase):
 def test_exact_skew_with_lost_and_reordered_rows(self):
  for shift, lost_a, lost_b in itertools.product(GRID,range(4),range(4)):
   left=[(i,str(i),i*11) for i in range(7) if i!=lost_a]
   right=[(j,str(j),j*11+shift) for j in reversed(range(7)) if j!=lost_b]
   self.assertEqual(infer(left,right),(shift,[(i,i) for i in range(7) if i not in (lost_a,lost_b)]))
 def test_tie_small_support_and_off_grid(self):
  a=[(i,str(i),i) for i in range(4)]
  for b in ([(i,str(i),i+17) for i in range(4)],a[:2],
   [(i+10*j,str(i),i+8*j) for i,j in itertools.product(range(4),range(2))]):
   self.assertEqual(infer(a,b),(None,[]))
