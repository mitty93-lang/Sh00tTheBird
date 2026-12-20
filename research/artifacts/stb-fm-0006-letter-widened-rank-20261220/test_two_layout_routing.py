import itertools,unittest,numpy as np
from two_layout_routing import fuse
class Test(unittest.TestCase):
    def test_fuse_exact_exhaustive(self):
        for a,b in itertools.product(range(9),repeat=2):
            x=np.array([[a/8,1-a/8]]);y=np.array([[b/8,1-b/8]])
            np.testing.assert_array_equal(fuse(x,y),[[(a+b)/16,1-(a+b)/16]])
    def test_wrong_shape(self):
        with self.assertRaises(ValueError):fuse(np.zeros((1,2)),np.zeros((2,2)))
