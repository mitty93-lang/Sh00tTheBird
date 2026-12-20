import itertools
import unittest
import numpy as np
from blend import blend
class Tests(unittest.TestCase):
 def test_independent_quarter_mixture_arithmetic(self):
  for u,v in itertools.product(range(17),repeat=2):
   got=blend([[u/16,(16-u)/16]], [[v/16,(16-v)/16]],[0,1])[0]
   self.assertEqual(got.tolist(),[(3*u+v)/64,(64-3*u-v)/64])
 def test_sparse_order_and_input_immutable(self):
  a=np.array([[.25,.25,.5]])
  out=blend(a,[[.75,.25]],[2,0])
  self.assertEqual(out.tolist(),[[.25,.1875,.5625]])
  self.assertEqual(a.tolist(),[[.25,.25,.5]])
