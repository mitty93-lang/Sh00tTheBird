import itertools
import unittest
import numpy as np
from contested_margin import score
class ContestTest(unittest.TestCase):
    def test_independent_scalar_oracle(self):
        gr=list(itertools.product(range(3),repeat=3))
        for a,s,b in itertools.product(gr,gr[::5],gr[::7]):
            c=max(range(3),key=lambda i:a[i])
            p=np.arange(3)
            ref=[min(s[j]-s[c],b[j]-b[c]) for j in p]
            support=[j!=c and a.count(max(a))==1 for j in p]
            got,v=score(*[np.asarray([x]*3) for x in (a,s,b)],p)
            np.testing.assert_array_equal(got,support)
            np.testing.assert_array_equal(v,ref)
