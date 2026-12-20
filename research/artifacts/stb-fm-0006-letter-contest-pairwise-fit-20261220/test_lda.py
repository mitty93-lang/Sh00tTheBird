import unittest
import numpy as np
from lda import fit
class Tests(unittest.TestCase):
 def test_fresh_fit_and_known_shifted_centers(self):
  x=np.asarray([[i/20,j/10] for i in (1,2,3,17,18,19) for j in range(6)])
  y=np.asarray([0]*18+[1]*18)
  held=np.asarray([[.12,.31],[.91,.29],[.22,.13],[.78,.44]])
  a,b=fit(x,y),fit(x,y)
  np.testing.assert_array_equal(a.predict(held),[0,1,0,1])
  np.testing.assert_array_equal(a.predict_proba(held),b.predict_proba(held))
