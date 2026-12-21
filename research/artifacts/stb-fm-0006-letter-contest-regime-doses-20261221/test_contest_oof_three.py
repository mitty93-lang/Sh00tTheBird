import itertools
import unittest
from unittest.mock import patch
import numpy as np
from contest_oof import folds,prepare
class ThreeFoldTest(unittest.TestCase):
    def test_every_small_identity_set(self):
        for used in itertools.product([False,True],repeat=8):
            ids=[i for i,u in enumerate(used) if u]
            seen=[]
            for fit,test in folds(ids,3):
                self.assertFalse(set(fit).intersection(test))
                self.assertEqual(set(fit).union(test),set(ids))
                seen.extend(test)
            self.assertEqual(sorted(seen),ids)
    def test_all_nine_head_fits_exclude_their_separate_ids(self):
        calls=[]
        class Spy:
            def __init__(self,**_):pass
            def fit(self,x,y):calls.append(set(x[:,0]));return self
        ids=[0,1,2,9,10,11];rows=[(j%2,) for j in range(12)]
        with patch('contest_oof.ExtraTreesClassifier',Spy):
            observed=list(prepare(rows,ids,(0,),(1,),lambda rows,q,c,d:np.asarray(q)[:,None],3))
        self.assertEqual(len(calls),9)
        for j,(omitted,_) in enumerate(observed):
            self.assertEqual(calls[3*j:3*j+3],[set(ids)-set(omitted)]*3)
