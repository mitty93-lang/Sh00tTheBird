import itertools,unittest,numpy as np
from margin_pool import pool
class Test(unittest.TestCase):
    def test_exact_product(self):
        for x,y,z in itertools.product(range(9),repeat=3):
            a,b,c=(np.array([t/8]) for t in (x,y,z))
            self.assertAlmostEqual(float(pool(a,b,c)[0]**3),x*y*z/512)
            self.assertEqual(float(pool(a,b,c)[0]),float(pool(b,a,c)[0]))
        with self.assertRaises(ValueError):pool(np.zeros(3),np.zeros(2),np.zeros(3))
