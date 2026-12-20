import unittest,numpy as np
from uncertainty_mass import concentration
class Test(unittest.TestCase):
    def test_uniform_and_certain(self):
        for n in range(2,27):
            self.assertAlmostEqual(concentration(np.ones((1,n))/n)[0],0)
            self.assertEqual(concentration(np.eye(n)[:1])[0],1)
    def test_class_permutation(self):
        p=np.array([[.1,.2,.3,.4]])
        self.assertAlmostEqual(concentration(p)[0],concentration(p[:,[3,0,1,2]])[0])
