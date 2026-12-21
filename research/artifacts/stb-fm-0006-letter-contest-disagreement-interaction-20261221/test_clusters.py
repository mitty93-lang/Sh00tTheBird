import unittest
import numpy as np
from clusters import fit
class Test(unittest.TestCase):
 def test_multimodal_class_fixture_and_repeat(self):
  x=np.array([[v,d] for v in (-12,-9,-6,-3,3,6,9,12) for d in (-.1,0,.1)])
  y=np.repeat([0,1,0,1,0,1,0,1],3)
  a,b=fit(x,y),fit(x,y)
  inp=np.array([[-12,0],[-9,0],[9,0],[12,0]])
  np.testing.assert_array_equal(a.predict_proba(inp).argmax(axis=1),[0,1,0,1])
  np.testing.assert_array_equal(a.predict_proba(inp),b.predict_proba(inp))
