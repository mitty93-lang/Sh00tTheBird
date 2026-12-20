import itertools,unittest,numpy as np
from three_agree import confirm
class Test(unittest.TestCase):
    def test_truth_table(self):
        x=list(itertools.product(range(3),range(3),range(3),(False,True)))
        p,a,b,ok=map(np.array,zip(*x))
        scores,active=confirm(p,p/8,ok,a,b,a/8,b/8)
        self.assertEqual(scores.tolist(),[min(a,b,c)/8 for a,b,c,d in x])
        self.assertEqual(active.tolist(),[a==b==c and d for a,b,c,d in x])
