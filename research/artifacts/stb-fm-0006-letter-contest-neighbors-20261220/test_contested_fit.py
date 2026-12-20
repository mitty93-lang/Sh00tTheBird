import unittest
from unittest.mock import patch
import numpy as np
from contested_fit import features,calibrate
class ContestedFitTest(unittest.TestCase):
    def test_distinguishes_rival_specific_columns(self):
        a=np.array([[.2,.5,.3]])
        s=np.array([[.3,.1,.6]])
        b=np.array([[.2,.1,.7]])
        np.testing.assert_allclose(features(a,s,b,np.array([2])),[[.2,.5,.6,.1]])
    def test_never_fits_calibration_identities(self):
        ids=np.arange(60)
        f=np.column_stack([ids]*4)
        labels=ids%2
        seen=[]
        class Probe:
            def fit(self,x,y):
                seen.extend(x[:,0]);return self
            def predict_proba(self,x):
                q=np.ones(len(x))*.95
                return np.column_stack([1-q,q])
        with patch('contested_fit.LogisticRegression',return_value=Probe()):
            cut,_,audit=calibrate([(f,labels,ids)]*3)
        self.assertTrue(all(i%3==1 for i in seen))
        self.assertEqual(len(set(seen)),20)
        self.assertEqual(audit['calibration_rows_by_dose'],[40]*3)
        self.assertIsNone(cut)
    def test_one_class_disables_candidate(self):
        f=np.zeros((6,4));ids=np.arange(6); y=np.zeros(6,dtype=int)
        self.assertEqual(calibrate([(f,y,ids)])[:2],(None,None))
