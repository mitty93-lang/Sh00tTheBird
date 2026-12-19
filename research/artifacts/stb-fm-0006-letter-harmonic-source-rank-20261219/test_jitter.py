import itertools
import unittest
from jitter import repair
class Tests(unittest.TestCase):
 def test_bounded_jitter_separate_distinct_descriptors(self):
  for j,k in itertools.product(range(-2,3),repeat=2):
   left=[(i,str(i),i*31) for i in range(9)]
   right=[(i,str(i),t+(17+j if i<5 else -24+k)) for i,_,t in left]
   self.assertEqual(repair(left,right),[(i,i) for i in range(9)])
 def test_equal_regimes_abstain(self):
  a=[(i,str(i),i*31) for i in range(8)]
  b=[(i,k,t+(17 if i<4 else -24)) for i,k,t in a]
  self.assertEqual(repair(a,b),[])
 def test_minimum_support(self):
  self.assertEqual(repair([(1,'a',0),(2,'b',2)],[(1,'a',1),(2,'b',3)]),[])
