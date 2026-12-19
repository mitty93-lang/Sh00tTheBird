import unittest
import numpy as np
from histogram import fit

class Tests(unittest.TestCase):
 def test_fit_expected_separable_held_synthetic(self):
  x=np.array([[i,k%2] for i in range(150) for k in range(2)])
  y=x[:,0]//50
  a=fit(x,y);b=fit(x,y)
  sample=np.array([[15,0],[75,1],[135,0]])
  self.assertEqual(a.n_iter_,16)
  np.testing.assert_array_equal(a.predict(sample),[0,1,2])
  np.testing.assert_array_equal(a.predict_proba(sample),b.predict_proba(sample))
