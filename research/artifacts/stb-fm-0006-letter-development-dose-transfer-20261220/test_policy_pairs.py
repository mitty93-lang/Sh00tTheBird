import unittest,itertools
from policy_pairs import compare
class Tests(unittest.TestCase):
    def test_truth_oracle(self):
        for a,b in itertools.product(itertools.product((None,0,1),repeat=3),repeat=2):
            x=compare({i:k for i,k in enumerate(a) if k is not None},{i:k for i,k in enumerate(b) if k is not None})
            self.assertEqual(x['same'],sum(l==r and l is not None for l,r in zip(a,b)))
            self.assertEqual(x['changed_label'],sum(l is not None and r is not None and l!=r for l,r in zip(a,b)))
            self.assertEqual(x['left_only'],sum(l is not None and r is None for l,r in zip(a,b)))
            self.assertEqual(x['right_only'],sum(l is None and r is not None for l,r in zip(a,b)))
