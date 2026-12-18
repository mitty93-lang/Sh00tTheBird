from itertools import product
import unittest
from abstain import select
class Oracle(unittest.TestCase):
 def test_exhaustive_tied_thresholds(self):
    n=0
    for x in product(list(product((0,24,48),(False,True))),repeat=4):
        for minimum in range(1,5):
            okay=[]
            for cut in {s for s,_ in x}:
                labels=[v for s,v in x if s>=cut]
                if len(labels)>=minimum and sum(labels)/len(labels)>=.95:okay.append(cut)
            self.assertEqual(select(x,minimum),min(okay) if okay else None)
            n+=1
    self.assertEqual(n,5184)
 def test_pooled_can_hide_one_failed_layout(self):
    a=[(48,True)]*100
    b=[(48,True)]*90+[(48,False)]*10
    self.assertEqual(select(a+b,200),48);self.assertIsNone(select(b))
