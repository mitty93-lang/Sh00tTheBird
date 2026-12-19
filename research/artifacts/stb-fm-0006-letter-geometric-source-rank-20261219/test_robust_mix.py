import numpy as np,unittest,itertools,math
from robust_mix import choose
class Test(unittest.TestCase):
    def test_scalar_grid_oracle(self):
        for v in itertools.product((.2,.5,.8),repeat=6):
            cells=[(np.asarray([c]),np.asarray([d])) for c,d in zip(v[::2],v[1::2])]
            schedules=[]
            for i in range(11):
                p=[-math.log((1-i/10)*float(x[0])+i/10*float(y[0])) for x,y in cells]
                if p[1]<=-math.log(v[2])+.01:schedules.append((max(p),i))
            want=min(schedules)
            got,old,loss=choose(cells)
            # Equivalent flat minima can differ by one floating-point ulp.
            self.assertAlmostEqual(max(loss),want[0],places=12)
            self.assertLessEqual(loss[1],old[1]+.01)
    def test_invalid(self):
        with self.assertRaises(ValueError):choose([])
