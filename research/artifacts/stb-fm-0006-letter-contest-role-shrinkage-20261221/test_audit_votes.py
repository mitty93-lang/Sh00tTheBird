import itertools
import unittest
from audit_votes import accepts
class Tests(unittest.TestCase):
 def test_exhaustive_support_oracle(self):
  for v,a,b,m in itertools.product(range(4),range(4),range(4),(1,2,3)):
   self.assertEqual(accepts(v,a,b,m),[v,a,b].count(v)>=m)
 def test_invalid_support(self):
  with self.assertRaises(ValueError):accepts(0,0,0,4)
