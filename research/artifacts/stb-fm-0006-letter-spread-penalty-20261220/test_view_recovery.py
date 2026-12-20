import unittest,itertools
from view_recovery import eligible
class Check(unittest.TestCase):
    def test_exhaustive(self):
        z=list(itertools.product(range(3),[False,True],range(3),range(3)))
        p,b,a,c=zip(*z)
        self.assertEqual(eligible(p,b,a,c).tolist(),[v and x==y==k for x,v,y,k in z])
