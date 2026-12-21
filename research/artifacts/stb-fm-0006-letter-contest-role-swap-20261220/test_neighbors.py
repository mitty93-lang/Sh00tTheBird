import unittest
import numpy as np
from neighbors import fit
class Tests(unittest.TestCase):
 def test_independent_distance_votes_and_order(self):
  x=np.arange(16,dtype=float).reshape(-1,1);y=np.arange(16)%3
  model=fit(x,y);q=np.array([[0.1],[5.3],[8.4],[14.7]])
  expected=[]
  for (a,) in q:
   near=sorted(range(16),key=lambda i:abs(i-a))[:7];w=[0.,0.,0.]
   for i in near:w[y[i]]+=1/abs(i-a)
   expected.append(np.array(w)/sum(w))
  np.testing.assert_allclose(model.predict_proba(q),expected,rtol=1e-12)
 def test_label_on_exact_match(self):
  x=np.arange(9,dtype=float).reshape(-1,1)
  m=fit(x,np.arange(9)%2)
  np.testing.assert_array_equal(m.predict(x),np.arange(9)%2)
