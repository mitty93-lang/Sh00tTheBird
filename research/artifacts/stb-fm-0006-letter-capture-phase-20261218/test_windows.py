import unittest
from itertools import product
from window import window_rows
from sparse_join import unique_pairs
class Cases(unittest.TestCase):
 def test_independent_pairing_oracle(self):
    n=0;keys=['a','b','a','a'];ticks=[0,2,5,6]
    for a,b,width,shift in product(range(16),range(16),(2,4,8),(-1,0,1)):
        left=[i for i in range(4) if a>>i&1];right=[i for i in range(4) if b>>i&1]
        def same(u,v,du,dv):
            return keys[u]==keys[v] and (ticks[u]+du)//width==(ticks[v]+dv)//width
        expect=[(i,j) for i in left for j in right if same(i,j,0,shift) and sum(same(i,k,0,0) for k in left)==1 and sum(same(j,k,shift,shift) for k in right)==1]
        self.assertEqual(unique_pairs(window_rows(left,keys,ticks,width),window_rows(right,keys,ticks,width,shift)),expect);n+=1
    self.assertEqual(n,2304)
