import itertools
import unittest
import numpy as np
from contest_counter_roles import swapped
from contested_pair_features import paired
class SwapTest(unittest.TestCase):
    def test_all_role_pairs_and_reversed_evidence_signs(self):
        p,r=np.array(list(itertools.product(range(26),repeat=2))).T
        A=np.eye(26)[r]
        S=np.eye(26)[p]*.6+.4/26;B=np.eye(26)[p]*.8+.2/26
        alt,rev=swapped(A,S,B,p);forward=paired(A,S,B,p)
        np.testing.assert_array_equal(alt,r)
        np.testing.assert_allclose(rev[:,:3],-forward[:,:3])
        np.testing.assert_array_equal(rev[:,4:30],forward[:,30:56])
        np.testing.assert_array_equal(rev[:,30:56],forward[:,4:30])
        np.testing.assert_array_equal(rev[:,56:],forward[:,56:])
    def test_absolute_head_disagreement_uses_swapped_nominee(self):
        A=np.zeros((1,26));A[0,2]=1
        S=np.zeros((1,26));S[0,2]=.45;S[0,3]=.55
        B=np.zeros((1,26));B[0,2]=.1;B[0,3]=.8;B[0,4]=.1
        _,x=swapped(A,S,B,np.array([3]))
        self.assertAlmostEqual(x[0,3],.35)
