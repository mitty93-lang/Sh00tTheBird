import hashlib
import unittest
import numpy as np
from stacking import folds,features,fit
class Tests(unittest.TestCase):
 def test_partition_from_independent_hash_encoding(self):
  ids=list(range(200))
  a,b=folds(ids)
  want=[i for i in ids if int(hashlib.sha256(('stb-dev-stack:%d'%i).encode()).hexdigest()[:2],16)%3==0]
  self.assertEqual(b,want)
  self.assertEqual(a,sorted(set(ids)-set(want)))
  with self.assertRaises(ValueError):folds([0,0])
 def test_feature_alignment_and_fitted_class(self):
  x=np.array([[48,0],[0,48],[48,0],[0,48]])
  z=np.array([[12,36],[36,12],[12,36],[36,12]])
  self.assertEqual(features([x,z,x])[0].tolist(),[1,0,.25,.75,1,0])
  model=fit([x,z,x],[0,1,0,1],[0,1,2,3])
  self.assertEqual(model.predict(features([x,z,x])).tolist(),[0,1,0,1])
