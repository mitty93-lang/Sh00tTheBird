import unittest
import numpy as np
from qda import fit
class Tests(unittest.TestCase):
 def test_exact_independent_shifted_centres_and_repeated_fit(self):
  x=np.array([[c+i,j] for c in (-8,8) for i in (-1,0,1) for j in (-1,0,1)])
  y=np.repeat([0,1],9)
  a,b=fit(x,y),fit(x,y)
  h=np.array([[-7,0],[8,0],[-9,1],[9,-1]])
  np.testing.assert_array_equal(a.predict(h),[0,1,0,1])
  np.testing.assert_array_equal(a.predict_proba(h),b.predict_proba(h))
