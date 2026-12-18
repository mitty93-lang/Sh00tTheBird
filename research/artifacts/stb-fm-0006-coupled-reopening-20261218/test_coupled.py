from itertools import product
import unittest
from coupled import reachable
from reopen_gate import guards
class Test(unittest.TestCase):
 def test_exhaustive_coupled_paths(self):
    names=('a','b');arcs=list(product(names,repeat=2))
    layers=[dict(a=None,b=1) for _ in range(4)]
    subsets=[{a for i,a in enumerate(arcs) if m>>i&1} for m in range(16)]
    n=0
    for edges in product(subsets,repeat=3):
        expected={}
        for route in product(names,repeat=4):
            if all((a,b) in e for (a,b),e in zip(zip(route,route[1:]),edges)):
                out=guards([layers[i][k] for i,k in enumerate(route)])[1][-1]
                expected.setdefault(out,route)
        self.assertEqual(reachable(layers,edges),expected);n+=1
    self.assertEqual(n,4096)
 def test_infeasible_and_duplicate_edges(self):
    self.assertEqual(reachable([{'a':None},{'b':1}],[[]]),{})
    with self.assertRaises(ValueError):reachable([{'a':None},{'b':1}],[[('a','b')]*2])
