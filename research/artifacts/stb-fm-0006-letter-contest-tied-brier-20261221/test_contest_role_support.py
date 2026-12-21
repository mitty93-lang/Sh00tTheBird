import itertools
import unittest
import numpy as np
from math import sqrt
from contest_role_support import scales,RoleSupport
class RoleSupportTest(unittest.TestCase):
    def test_literal_counts_all_four_row_identity_patterns(self):
        for ids in itertools.product(range(3),repeat=4):
            x=np.column_stack([np.ones((4,4)),np.array(list(itertools.product([0,1],repeat=4))).T])
            s,n=scales(x,np.asarray(ids))
            counts=[len({id for id,b in zip(ids,col) if b}) for col in x[:,4:].T]
            np.testing.assert_array_equal(n,counts)
            np.testing.assert_allclose(s,[1]*4+[sqrt(v/(v+8)) for v in counts])
    def test_unseen_group_cannot_change_inference(self):
        x=np.array([[0,0,0,0,0],[1,1,1,1,0]]*4)
        m=RoleSupport().fit(x,np.array([0,1]*4),np.arange(8),np.ones(8))
        self.assertEqual(m.counts.tolist(),[0])
        np.testing.assert_array_equal(m.predict_proba(np.array([[0,0,0,0,0]])),m.predict_proba(np.array([[0,0,0,0,1]])))
