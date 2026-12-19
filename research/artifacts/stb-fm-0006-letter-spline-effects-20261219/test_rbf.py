import unittest
import numpy as np
from rbf import fit
class Tests(unittest.TestCase):
 def test_independent_xor_and_seeded_lift(self):
  x=np.array([[a,b] for a in (-1.,-.8,.8,1.) for b in (-1.,-.8,.8,1.)])
  y=(x[:,0]*x[:,1]>0).astype(int)
  v=np.array([[-.9,-.9],[-.9,.9],[.9,-.9],[.9,.9]])
  a,b=fit(x,y),fit(x,y)
  np.testing.assert_array_equal(a.predict(v),[1,0,0,1])
  np.testing.assert_array_equal(a.predict_proba(v),b.predict_proba(v))
