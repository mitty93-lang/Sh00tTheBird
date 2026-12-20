import unittest,math,numpy as np
from entropy_rank import entropy_rank
class Test(unittest.TestCase):
    def test_scalar_oracle(self):
        for i in range(9):
            for j in range(9-i):
                p=[i/8,j/8,(8-i-j)/8]
                self.assertAlmostEqual(entropy_rank(np.array([p]))[0],1+sum(x*math.log(x) for x in p if x)/math.log(3))
    def test_zero_safe(self):
        self.assertEqual(entropy_rank(np.array([[0,1,0]]))[0],1)
