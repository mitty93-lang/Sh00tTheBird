import unittest,numpy as np
from b_rank import b_rank
class Test(unittest.TestCase):
    def test_existing_eligibility_is_binding(self):
        s,a=b_rank(np.array([False,True,False]),np.array([1.,.2,.8]))
        self.assertEqual((a&(s>=.15)).tolist(),[False,True,False])
        with self.assertRaises(ValueError):b_rank(np.zeros(2),np.zeros(3))
