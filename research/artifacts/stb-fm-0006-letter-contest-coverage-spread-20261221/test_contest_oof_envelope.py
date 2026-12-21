import itertools
import unittest
import numpy as np
from contest_oof_coalesce import lower_envelope
class EnvelopeTest(unittest.TestCase):
    def test_literal_worst_case_and_swap_invariance(self):
        vectors=list(itertools.product((0.,1.),repeat=4))
        for a,b in itertools.product(vectors,repeat=2):
            x=np.tile(np.arange(407,dtype=float),(2,1))
            x[0,:4]=a;x[1,:4]=b
            expected=[max(a[0],b[0]),min(a[1],b[1]),min(a[2],b[2]),max(a[3],b[3])]
            got=lower_envelope(x)
            np.testing.assert_array_equal(got[:4],expected)
            np.testing.assert_array_equal(got[4:],x[0,4:])
            np.testing.assert_array_equal(got,lower_envelope(x[::-1]))
            np.testing.assert_array_equal(lower_envelope(x[:1]),x[0])
