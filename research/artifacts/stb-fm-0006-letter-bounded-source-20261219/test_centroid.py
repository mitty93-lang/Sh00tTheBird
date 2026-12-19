import unittest
import numpy as np
from centroid import fit
class Tests(unittest.TestCase):
 def test_known_centers_and_relative_scores(self):
  x=np.array([[0.,0.],[2.,2.],[100.,100.],[8.,8.],[10.,10.],[12.,12.]])
  m=fit(x,[0,0,0,1,1,1]);np.testing.assert_array_equal(m.centers,[[2.,2.],[10.,10.]])
  q=np.array([[3.,4.],[10.,11.]])
  dist=np.array([[sum(abs(a-b)/s for a,b,s in zip(v,h,m.scale)) for h in m.centers] for v in q])
  e=np.exp(-dist/2);np.testing.assert_allclose(m.predict_proba(q),e/e.sum(axis=1)[:,None])
