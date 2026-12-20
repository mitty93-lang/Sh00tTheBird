import itertools
import unittest
import numpy as np
from contested_class_features import labelled
class ClassFeatureTest(unittest.TestCase):
    def test_all_contender_rival_indices(self):
        r,p=np.array(list(itertools.product(range(26),repeat=2))).T
        a=np.eye(26)[r]; b=np.eye(26)[p]
        out=labelled(a,b,b,p)
        for i,(r0,p0) in enumerate(zip(r,p)):
            self.assertEqual(set(np.flatnonzero(out[i,4:])),{p0,r0+26})
            np.testing.assert_array_equal(out[i,:4], [0,0,0,0] if r0==p0 else [1,1,1,0])
    def test_bad_cardinalities_rejected(self):
        a=np.zeros((2,25))
        with self.assertRaises(ValueError):labelled(a,a,a,np.array([1,2]))
