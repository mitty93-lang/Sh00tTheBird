import unittest
from unittest.mock import patch
import numpy as np
from contest_oof import folds,prepare
class OutOfFoldTest(unittest.TestCase):
    def test_all_training_identities_scored_out_of_fold_once(self):
        ids=[2,7,4,11,8,13]
        self.assertEqual(list(folds(ids)),[([7,11,13],[2,4,8]),([2,4,8],[7,11,13])])
    def test_never_train_heads_on_omitted_rows(self):
        notes=[]
        class Spy:
            def __init__(self, **_):pass
            def fit(self,x,y):notes.append(set(x[:,0]));return self
        rows=[(i%2,) for i in range(8)]
        ids=[0,1,4,7]
        with patch('contest_oof.ExtraTreesClassifier',Spy):
            parts=list(prepare(rows,ids,(0,),(1,),lambda rows,q,c,d:np.asarray(q)[:,None]))
        self.assertEqual(notes,[{1,7}]*3+[{0,4}]*3)
        self.assertEqual([part[0] for part in parts],[[0,4],[1,7]])
