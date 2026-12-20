import itertools
import unittest
import numpy as np
from polynomial import fit
class Tests(unittest.TestCase):
 def test_xor_based_held_fixture_and_fit_determinism(self):
  x=np.array(list(itertools.product((-3.,-2.,2.,3.),repeat=2)))
  y=np.array([int(a*b>0) for a,b in x])
  held=np.array([[-2.5,-2.5],[-2.5,2.5],[2.5,-2.5],[2.5,2.5]])
  a,b=fit(x,y),fit(x,y)
  np.testing.assert_array_equal(a.predict(held),[1,0,0,1])
  np.testing.assert_array_equal(a.predict_proba(held),b.predict_proba(held))
