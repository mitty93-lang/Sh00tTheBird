from itertools import product
import unittest
from reopen_gate import guards
class PrefixTests(unittest.TestCase):
 def test_independent_exhaustive_oracle(self):
    controls=0
    for labels in product((None,0,1),repeat=5):
        a,b=guards(labels)
        for j,value in enumerate(labels):
            lost=any(labels[k] is not None and labels[k+1] is None for k in range(j))
            self.assertEqual(a[j],None if lost else value)
            self.assertEqual(b[j],value if not lost or (j and labels[j-1]==value) else None)
            self.assertEqual(guards(labels[:j+1]),(a[:j+1],b[:j+1]))
            controls+=1
    self.assertEqual(controls,1215)
