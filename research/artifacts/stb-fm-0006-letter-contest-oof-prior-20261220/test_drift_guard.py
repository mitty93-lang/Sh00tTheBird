import numpy as np,unittest
from drift_guard import shift,preserve
class Check(unittest.TestCase):
    def test_independent_shift(self):
        a=np.random.default_rng(123).integers(0,16,(64,16))/15
        expected=np.array([[min(1,v+int(j in (0,5,10,15))/15) for j,v in enumerate(r)] for r in a])
        np.testing.assert_allclose(shift(a),expected)
    def test_agreement(self):
        np.testing.assert_equal(preserve(np.array([1,1,0,0]),np.array([1,0,0,0]),np.array([True,True,False,True]),np.array([True,True,True,False])),[True,False,False,False])
