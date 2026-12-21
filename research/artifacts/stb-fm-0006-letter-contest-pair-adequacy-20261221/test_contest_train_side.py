import unittest
from unittest.mock import patch
import numpy as np
from contest_train_side import calibrate
class TrainSideTest(unittest.TestCase):
    def test_overlap_rejected(self):
        x=np.zeros((2,4));y=np.arange(2);ids=np.arange(2)
        with self.assertRaises(ValueError):calibrate([(x,y,ids)],[(x,y,ids)])
    def test_disjoint_gate_uses_development_and_never_refits(self):
        x=np.array([[0,0,0,0],[1,1,1,1]])
        y=np.array([0,1]);ids=np.arange(2)
        calls=[]
        class Spy:
            def fit(self, a,b):
                calls.append((a.tolist(),b.tolist()));return self
            def predict_proba(self,a):
                return np.column_stack([1-a[:,0],a[:,0]])
        dx=np.repeat(x,20,axis=0);dy=np.repeat(y,20)
        with patch('contest_train_side.LogisticRegression',return_value=Spy()):
            cut,model,audit=calibrate([(x,y,ids)],[(dx,dy,np.arange(100,140))]*3)
        self.assertEqual(calls,[(x.tolist(),y.tolist())])
        self.assertEqual(cut,1)
        self.assertEqual(audit['support_ceiling'],20)
