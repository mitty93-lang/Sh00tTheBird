import warnings,unittest
import numpy as np
from sklearn.exceptions import ConvergenceWarning
from mlp import fit
class Tests(unittest.TestCase):
 def test_real_repeat_and_held_simple_split(self):
  x=np.array([[i/20,j/10] for i in (1,2,3,17,18,19) for j in range(10)])
  y=np.array([0]*30+[1]*30)
  with warnings.catch_warnings():
   warnings.simplefilter('ignore',ConvergenceWarning)
   a,b=fit(x,y),fit(x,y)
  h=np.array([[.1,.15],[.95,.75]])
  np.testing.assert_array_equal(a.predict(h),[0,1])
  np.testing.assert_array_equal(a.predict_proba(h),b.predict_proba(h))
  self.assertLessEqual(a.n_iter_,110)
