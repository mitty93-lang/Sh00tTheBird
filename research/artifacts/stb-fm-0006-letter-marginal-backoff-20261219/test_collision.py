import itertools
import unittest
from collision import guarded
class Tests(unittest.TestCase):
 def test_exhaustive_pair_and_key_patterns(self):
  edges=list(itertools.product(range(2),repeat=2))
  subsets=[{p for i,p in enumerate(edges) if b>>i&1} for b in range(16)]
  for exact,tolerant,a,b in itertools.product(subsets,subsets,
      itertools.product('ab',repeat=2),itertools.product('ab',repeat=2)):
   m=exact|tolerant
   expected=sorted((i,j) for i,j in m
       if not any((x,y)!=(i,j) and (x==i or y==j) for x,y in m)
       and ((i,j) in exact&tolerant or (a[i]!=a[1-i] and b[j]!=b[1-j])))
   self.assertEqual(guarded(exact,tolerant,list(enumerate(a)),list(enumerate(b))),expected)
