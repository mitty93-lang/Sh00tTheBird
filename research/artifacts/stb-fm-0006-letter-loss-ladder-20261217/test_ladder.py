from itertools import product
import unittest
from ladder_gate import ladder,audit
from stress_gate import reserve_grid
class Tests(unittest.TestCase):
 def test_nested(self):
    for mask in reserve_grid():
        stages=ladder(mask);self.assertEqual(tuple(map(len,stages)),(0,2,4,6,8))
        self.assertEqual(stages[2],mask)
        for a,b in zip(stages,stages[1:]):self.assertTrue(set(a)<set(b))
 def test_independent_transition_oracle(self):
    n=0
    for seq in product((None,0,1),repeat=5):
        on=[i for i,v in enumerate(seq) if v is not None]
        reopen=sum(b-a>1 for a,b in zip(on,on[1:]))
        flip=sum(b-a==1 and seq[a]!=seq[b] for a,b in zip(on,on[1:]))
        drop=sum(i<4 and seq[i+1] is None for i in on)
        self.assertEqual(audit(seq),(reopen,flip,drop));n+=1
    self.assertEqual(n,243)
