import unittest
import numpy as np
from full_mix import fit
class Test(unittest.TestCase):
 def test_independent_likelihoods_and_refit(self):
  x=np.array([[v,d] for v in (-12,-9,-6,-3,3,6,9,12) for d in (-.1,0,.1)])
  y=np.repeat([0,1,0,1,0,1,0,1],3)
  a,b=fit(x,y),fit(x,y)
  self.assertTrue(all(m.covariances_.shape==(4,2,2) for m in a.models))
  q=np.array([[-12,0],[-9,0],[9,0],[12,0]])
  p=a.predict_proba(q)
  np.testing.assert_array_equal(p.argmax(axis=1),[0,1,0,1])
  np.testing.assert_allclose(p.sum(axis=1),1)
  np.testing.assert_array_equal(p,b.predict_proba(q))
