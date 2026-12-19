import itertools,math,unittest
from geometric import geometric
class Check(unittest.TestCase):
    def test_exact(self):
        p=list(itertools.product(range(64),repeat=2))
        _,q,ok=geometric([[a,0] for a,b in p],[[b,0] for a,b in p])
        for (a,b),r,k in zip(p,q,ok):
            self.assertEqual(bool(k),min(a,b)>0)
            self.assertAlmostEqual(r,math.sqrt(a*b))
    def test_discordant_rejected(self):
        self.assertFalse(geometric([[2,1]],[[1,2]])[2][0])
