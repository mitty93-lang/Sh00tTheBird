import itertools
import unittest
import numpy as np
from contested_pair_features import pair_index,paired
class PairFeatureTest(unittest.TestCase):
    def test_bijection_and_symmetry_of_unordered_pairs(self):
        refs={tuple(sorted((a,b))):i for i,(b,a) in enumerate((b,a) for b in range(26) for a in range(b+1))}
        p,r=np.array(list(itertools.product(range(26),repeat=2))).T
        idx=pair_index(p,r)
        self.assertEqual(len(set(idx)),351)
        np.testing.assert_array_equal(idx,pair_index(r,p))
        np.testing.assert_array_equal(idx,[refs[tuple(sorted((a,b)))] for a,b in zip(p,r)])
        with self.assertRaises(ValueError):pair_index(np.array([26]),np.array([0]))
    def test_exact_one_hot_pair_block(self):
        p=np.array([2,7,3]);r=np.array([7,2,3]);a=np.eye(26)[r];b=np.eye(26)[p]
        x=paired(a,b,b,p)
        self.assertEqual(x.shape,(3,407))
        np.testing.assert_array_equal(x[0,56:],x[1,56:])
        np.testing.assert_array_equal(x[:,56:].sum(axis=1),np.ones(3))
