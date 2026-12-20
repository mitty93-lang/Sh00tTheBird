import itertools
import unittest
from mixed import propose
class TestMixed(unittest.TestCase):
 def test_disjoint_regimes_simple_oracle(self):
  for a,b in itertools.product(range(-5,6),repeat=2):
   left=[(i,str(i),i*13) for i in range(8)]
   right=[(i,str(i),i*13+(a if i<4 else b)) for i in reversed(range(8))]
   self.assertEqual(propose(left,right),[(i,i) for i in range(8)])
 def test_tied_third_offset_refuses_arbitrary_choice(self):
  left=[(i,str(i),i*13) for i in range(9)]
  right=[(i,str(i),i*13+17*(i//3)) for i in range(9)]
  self.assertEqual(propose(left,right),[])
 def test_cross_offset_mispair_is_discarded(self):
  left=[(i,str(i),i*13) for i in range(6)]+[(6,'shared',100)]
  right=[(i,str(i),i*13+17*(i//3)) for i in range(6)]+[(6,'shared',100),(7,'shared',117)]
  self.assertEqual(propose(left,right),[(i,i) for i in range(6)])
