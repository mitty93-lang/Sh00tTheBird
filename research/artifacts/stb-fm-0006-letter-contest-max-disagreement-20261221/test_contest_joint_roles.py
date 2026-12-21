import itertools
import unittest
import numpy as np
from contest_joint_roles import JointRoles,batch,reverse

class JointTests(unittest.TestCase):
    def test_all_truth_outcomes_and_mirrored_ids(self):
        cases=list(itertools.product(range(3),repeat=3))
        p,r,y=map(np.asarray,zip(*cases))
        f=np.column_stack((p,r)); alt=f[:,::-1]; ids=np.arange(len(p))
        x,z,i=batch(f,alt,np.ones(len(ids),dtype=bool),p,r,y,ids)
        exp=[(k,1 if a==l else 2 if c==l else 0) for k,(a,c,l) in enumerate(cases) if a!=c]
        n=len(exp)
        self.assertEqual(list(zip(i[:n],z[:n])),exp)
        self.assertEqual(list(zip(i[n:],z[n:])),[(k,{0:0,1:2,2:1}[v]) for k,v in exp])
        np.testing.assert_array_equal(x[n:],reverse(x[:n]))
        self.assertEqual(np.bincount(z).tolist(),[12,12,12])

    def test_actual_softmax_reversal_and_binary_view(self):
        f=np.array([[0,2],[1,1],[3,4],[5,1],[1,4],[3,2]])
        a=f[:,::-1]; p=np.ones(6);r=np.zeros(6); truth=np.array([1,0,2,2,0,1])
        x,y,i=batch(f,a,np.ones(6,dtype=bool),p,r,truth,np.arange(6))
        m=JointRoles().fit(x,y,i)
        v=m.outcome_proba(x)
        np.testing.assert_array_equal(v,m.outcome_proba(reverse(x))[:,[0,2,1]])
        np.testing.assert_allclose(v.sum(axis=1),1)
        np.testing.assert_array_equal(v[:,1],m.predict_proba(x)[:,1])
