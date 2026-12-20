import itertools,unittest
import numpy as np
from optimal_pairs import match
class Check(unittest.TestCase):
    def test_oracle(self):
        rng=np.random.default_rng(649)
        for _ in range(14):
            w=dict(zip(itertools.combinations(range(6),2),rng.integers(0,20,15)))
            p=set()
            for z in itertools.permutations(range(6)):
                p.add(tuple(sorted(tuple(sorted(e)) for e in zip(z[::2],z[1::2]))))
            a=min((-sum(w[k] for k in q),q) for q in p)[1]
            self.assertEqual(match(6,w),a)
    def test_invalid(self):
        with self.assertRaises(ValueError):match(3,{})
