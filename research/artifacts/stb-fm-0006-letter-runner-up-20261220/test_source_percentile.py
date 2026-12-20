import itertools,unittest,numpy as np
from source_percentile import percentile
class Tests(unittest.TestCase):
    def test_bruteforce_counts_and_ties(self):
        a=np.array([[0,1,1],[1,1,3],[2,2,3],[2,4,1]])
        for q in itertools.product(range(5),repeat=3):
            self.assertEqual(percentile(a,np.array([q]))[0],min(sum(r[j]<=q[j] for r in a)/len(a) for j in range(3)))
