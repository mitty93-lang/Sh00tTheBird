import itertools
import unittest
from fractions import Fraction
from normalized import normalized
from margin import margin
class Tests(unittest.TestCase):
 def test_exhaustive_independent_vote_mass_oracle(self):
  for x,y,z in itertools.product(itertools.product(range(2),repeat=3),repeat=3):
   v=[x,y,z];w=(3,1,2)
   stream=[i for row,m in zip(v,w) for i,n in enumerate(row) for _ in range(n*m)]
   freq=sorted((stream.count(i) for i in range(3)),reverse=True)
   a,b=freq[:2]
   label,value=normalized(v,w)
   self.assertEqual(value,Fraction(a-b,a+b) if a+b else 0)
   self.assertEqual(label,margin(v,w)[0])
 def test_zero_mass(self):
  self.assertEqual(normalized([(0,0)]*3,(3,1,2)),(0,Fraction(0)))
