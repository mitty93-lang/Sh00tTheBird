import unittest
import numpy as np
from rank_pool import fuse
class Check(unittest.TestCase):
    def test_exact_ordering(self):
        rng=np.random.default_rng(542)
        for _ in range(256):
            a,b=rng.integers(0,8,(2,6))
            rank=lambda r,x: 1+sum(y>x for y in r)+.5*(sum(y==x for y in r)-1)
            target=[.5/rank(a,x)+.5/rank(b,y) for x,y in zip(a,b)]
            np.testing.assert_array_equal(fuse([a],[b])[0],target)
            np.testing.assert_array_equal(fuse([a],[b]),fuse([a**3+7],[2*b-17]))
    def test_tie_permutation(self):
        a=[[7,7,2]]; b=[[4,4,6]]
        q=fuse(a,b)[0]
        self.assertEqual(q[0],q[1])
        np.testing.assert_equal(fuse([[2,7,7]],[[6,4,4]])[0],q[[2,0,1]])
