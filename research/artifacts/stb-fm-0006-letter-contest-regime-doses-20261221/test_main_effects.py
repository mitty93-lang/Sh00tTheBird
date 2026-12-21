import unittest,numpy as np
from main_effects import design,fit
class Check(unittest.TestCase):
    def test_independent_columns(self):
        q=design([[0,1],[1,0]],[(0,1)])
        self.assertEqual(q.shape,(2,304))
        self.assertEqual(q.indices.tolist(),[15,259,272,303,240,268,287,288])
    def test_fit_repeats_and_generalizes(self):
        x=np.array([[0,0],[1,1]]*50,float); y=[0,1]*50;o=[(0,1)]
        a,b=fit(x,y,o),fit(x,y,o)
        test=design([[0,1/15],[1,14/15]],o)
        np.testing.assert_equal(a.predict(test),[0,1])
        np.testing.assert_equal(a.predict_proba(test),b.predict_proba(test))
