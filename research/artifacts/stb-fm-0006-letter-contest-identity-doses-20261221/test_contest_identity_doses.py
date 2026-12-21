import unittest
import numpy as np
from contest_identity_doses import dose_weights

class DoseWeightTests(unittest.TestCase):
    def test_unequal_oof_multiplicity_per_identity_and_dose(self):
        ids=np.array([5,5,5,5,19,19]);d=np.array([0,0,0,1,0,0])
        w=dose_weights(ids,d)
        np.testing.assert_allclose(w,[1/6,1/6,1/6,.5,.5,.5])
        for k in (5,19):self.assertAlmostEqual(w[ids==k].sum(),1)
        p=np.array([5,1,3,2,0,4])
        np.testing.assert_array_equal(dose_weights(ids[p],d[p]),w[p])

    def test_invalid_dose_axis(self):
        with self.assertRaises(ValueError):dose_weights([1,2],[1])
