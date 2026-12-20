import itertools
import unittest
import numpy as np
from runner_concordance import fit,rank
class CalibrationTest(unittest.TestCase):
    def test_fraction_below_all_axes_with_exact_ties(self):
        vals=list(itertools.product(range(3),repeat=3))
        queries=list(itertools.product(range(-1,5),repeat=3))
        for ref in (vals,vals[::3],[(0,1,2),(0,2,2),(0,1,2)]):
            want=[min(sum(row[j]<q[j] for row in ref)/len(ref) for j in range(3)) for q in queries]
            np.testing.assert_array_equal(rank(fit(ref),queries),want)
    def test_nonfinite_or_malformed(self):
        for blob in ([],[[1,2]],[[0,float('nan'),0]]):
            with self.assertRaises(ValueError):fit(blob)
        with self.assertRaises(ValueError):rank(fit([[0,0,0]]),[[0,1,float('inf')]])
