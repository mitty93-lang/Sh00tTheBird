import unittest
import numpy as np
from forest_full import full_forest
from forest import make_forest
class Tests(unittest.TestCase):
 def test_root_counts_and_deterministic_fit(self):
  x=np.array([[i,i%3] for i in range(48)])
  y=np.array([i//24 for i in range(48)])
  a=full_forest(x,y);b=full_forest(x,y);bootstrap=make_forest(x,y)
  self.assertTrue(all(e.tree_.n_node_samples[0]==48 for e in a.estimators_))
  self.assertTrue(any(e.tree_.n_node_samples[0]<48 for e in bootstrap.estimators_))
  np.testing.assert_array_equal(a.predict_proba(x),b.predict_proba(x))
  np.testing.assert_array_equal(a.predict(x),y)
