import unittest
import itertools
import numpy as np
from contest_consistency import penalty_matrix
def row(q,p,r):
    x=np.zeros(407);x[:4]=q;x[4+p]=1;x[30+r]=1;return x
class ConsistencyTest(unittest.TestCase):
    def test_literal_pairs_equivalence_and_no_different_rival_link(self):
        a=np.array([row([0,1,0,1],2,3),row([3,0,1,0],2,3),row([0,0,1,1],2,3),
                    row([100]*4,2,5),row([0,0,0,0],2,3),row([100]*4,2,3)])
        ids=np.array([7,7,7,7,4,4]);dose=np.array([0,1,2,1,0,0])
        cov,n=penalty_matrix(a,ids,dose)
        literal=sum(np.outer(a[i,:4]-a[j,:4],a[i,:4]-a[j,:4]) for i,j in itertools.combinations(range(3),2))/9
        self.assertEqual(n,1);np.testing.assert_allclose(cov,literal)
    def test_unobserved_joint_identity_has_zero_penalty(self):
        x=np.array([row([1,2,3,4],2,3),row([4,3,2,1],2,4)])
        cov,n=penalty_matrix(x,np.array([1,1]),np.array([0,1]))
        self.assertEqual(n,0);np.testing.assert_array_equal(cov,np.zeros((4,4)))
