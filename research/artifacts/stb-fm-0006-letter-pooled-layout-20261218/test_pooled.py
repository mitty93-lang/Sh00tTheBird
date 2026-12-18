from itertools import product
import unittest
import numpy as np
from pooled import indicators,LAYOUTS,route
class Proof(unittest.TestCase):
 def test_encoding_independent_cell_oracle(self):
    checks=0
    a=np.arange(1,17,dtype=np.float32)[None,:]
    for key,mask in LAYOUTS.items():
        self.assertEqual(route(mask),key)
        out=indicators(a,mask)
        for j in range(32):
            v=0 if j%16 in mask else j+1 if j<16 else 1
            self.assertEqual(out[0,j],v);checks+=1
    self.assertEqual(checks,64)
 def test_distinct_indicators_for_equal_feature_values(self):
    zero=np.zeros((3,16))
    a,b=[indicators(zero,k) for k in LAYOUTS.values()]
    self.assertTrue((a[:,:16]==b[:,:16]).all())
    self.assertTrue((a[:,16:]!=b[:,16:]).any())
