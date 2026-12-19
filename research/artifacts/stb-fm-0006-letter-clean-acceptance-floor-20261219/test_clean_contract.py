import itertools,unittest
from clean_contract import select
class Test(unittest.TestCase):
    def test_exhaustive_candidate_contract(self):
        for c1,w1,c2,w2,l1,l2 in itertools.product(range(3),repeat=6):
            g=[(0,2,1,1,0),(.4,l1,c1,w1,1),(.9,l2,c2,w2,2)]
            x=select(g,1,1)
            expected=next(z for z in sorted(g,key=lambda x:(x[1],x[0])) if z[2]>=1 and z[3]<=1)
            self.assertEqual(x,expected)
    def test_invalid(self):
        with self.assertRaises(ValueError): select([],1,1)
