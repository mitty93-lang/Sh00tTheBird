import unittest,numpy as np
from pair_discriminative import fit,matrix
class Check(unittest.TestCase):
    def test_distinct_columns(self):
        a=matrix(np.array([[0,1,1,0],[1,0,0,1]],float),[(0,1),(2,3)])
        self.assertEqual(a.shape,(2,512))
        self.assertEqual(a.indices.tolist(),[15,496,240,271])
    def test_fit(self):
        x=np.array([[0,0],[1,1]]*40,float);y=[0,1]*40;o=[(0,1)]
        a,b=fit(x,y,o),fit(x,y,o)
        p=a.predict_proba(matrix(x,o))
        np.testing.assert_array_equal(p,b.predict_proba(matrix(x,o)))
        np.testing.assert_equal(p.argmax(axis=1),y)
