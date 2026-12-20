import unittest,numpy as np
from pair_backoff import table,fit,predict
class Check(unittest.TestCase):
    def test_independent_product(self):
        q=np.zeros((1,16,16));q[0,0,1]=2;q[0,1,0]=1
        t=table(q)[0]
        for i,j in ((0,0),(0,1),(1,0),(2,2)):
            p=(q[0,i,j]+32*(1+q[0,i,:].sum())*(1+q[0,:,j].sum())/361)/35
            self.assertAlmostEqual(t[i,j],p)
        self.assertAlmostEqual(t.sum(),1)
    def test_nonzero_normalized(self):
        p=[(0,1),(2,3)];x=np.array([[0,1,0,0],[0,1,0,1],[1,1,0,0],[1,1,1,1]],float)
        q=predict(fit(x,[0,0,1,1],p),x,p)
        np.testing.assert_allclose(q.sum(axis=1),[1]*4)
        np.testing.assert_equal(q.argmax(axis=1),[0,0,1,1])
