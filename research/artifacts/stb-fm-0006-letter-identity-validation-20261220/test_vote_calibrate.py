import itertools
import unittest
from vote_calibrate import threshold,calibrate
class Tests(unittest.TestCase):
 def test_independent_support_oracle(self):
  opts=list(itertools.product((1,2,3),(False,True)))
  for rows in itertools.product(opts,repeat=4):
   hits=[]
   for q in (1,2,3):
    select=[c for s,c in rows if s>=q]
    if len(select)>=2 and select.count(True)/len(select)>=.75:hits.append(q)
   self.assertEqual(threshold(rows,75,2),min(hits,default=4))
 def test_underpowered_class_uses_global_and_adequate_bad_class_abstains(self):
  records=[(0,3,True)]*100+[(1,1,False)]*40+[(2,1,False)]
  self.assertEqual(calibrate(records,[0,1,2]),(2,{0:1,1:4,2:2}))
