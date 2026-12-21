import itertools
import unittest
import numpy as np
from contested_monotone import model
class MonotoneTest(unittest.TestCase):
    def test_synthetic_grid_direction_and_nonconstant_predictions(self):
        x=np.array(list(itertools.product(range(5),repeat=4)))
        y=(x[:,1]+x[:,2]>x[:,0]+x[:,3]).astype(int)
        m=model().fit(x,y); output=m.predict_proba(x)[:,1].reshape((5,)*4)
        self.assertGreater(np.ptp(output),.5)
        for j,sign in enumerate((-1,1,1,-1)):
            self.assertTrue(np.all(sign*np.diff(output,axis=j)>=-1e-13))
