import unittest
from adaptive import propose
class Tests(unittest.TestCase):
 def test_all_201_bounded_offsets_exact(self):
  a=[(i,str(i),i*7) for i in range(6)]
  for shift in range(-100,101):
   b=[(i,str(i),i*7+shift) for i in reversed(range(1,6))]
   self.assertEqual(propose(a,b),(shift,[(i,i) for i in range(1,6)]))
 def test_bounds_ties_and_missing_support(self):
  a=[(i,str(i),i) for i in range(4)]
  for b in ([(i,str(i),i+101) for i in range(4)],a[:2],
            [(i+j*4,str(i),i+j*17) for i in range(4) for j in range(2)]):
   self.assertEqual(propose(a,b),(None,[]))
