import itertools
import unittest
from reconcile import reconcile
class Tests(unittest.TestCase):
 def test_all_two_by_two_unions(self):
  edges=list(itertools.product(range(2),range(2)))
  sub=[{p for i,p in enumerate(edges) if b>>i&1} for b in range(16)]
  for a,b in itertools.product(sub,repeat=2):
   rows=a|b
   expected=sorted(p for p in rows if all(p==q or (p[0]!=q[0] and p[1]!=q[1]) for q in rows))
   self.assertEqual(reconcile(a,b),expected)
 def test_deduplicates_and_removes_conflicting_edges(self):
  self.assertEqual(reconcile([(0,0),(1,1)],[(0,0),(1,3),(2,2)]),[(0,0),(2,2)])
