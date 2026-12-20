import unittest
import numpy as np
from contest_oof_coalesce import coalesce
def row(p,r,v):
    a=np.zeros(407);a[4+p]=1;a[30+r]=1;a[0]=v
    return a
def batch(*rows):
    return np.asarray([r for r,_,_ in rows]).reshape(-1,407),np.asarray([y for _,y,_ in rows]),np.asarray([i for _,_,i in rows])
class CoalesceTest(unittest.TestCase):
    def test_numeric_average_only_for_exact_matched_roles_and_dose(self):
        first=batch((row(2,3,2),1,9))
        shifted=batch((row(2,3,6),1,9))
        other=batch((row(2,4,10),1,9))
        second=batch((row(2,3,4),1,9),(row(2,4,8),1,10))
        records,m=coalesce([first,shifted,other,second,batch(),batch()])
        self.assertEqual(m,{'before':5,'after':4,'matched_groups':1})
        np.testing.assert_array_equal(records[0][0][:,0],[3,6,10,8])
        np.testing.assert_array_equal(records[0][2],[9,9,9,10])
    def test_rejects_same_candidate_with_conflicting_truth(self):
        a=batch((row(2,3,1),0,9));b=batch((row(2,3,2),1,9))
        with self.assertRaises(ValueError):coalesce([a,batch(),batch(),b,batch(),batch()])
        with self.assertRaises(ValueError):coalesce([a])
