import itertools,unittest,numpy as np
from fractions import Fraction
from harmonic_margin import harmonic_margin
class Test(unittest.TestCase):
    def test_fraction_oracle(self):
        for a,b,c in itertools.product(range(9),repeat=3):
            x,y,z=[np.array([t/8]) for t in (a,b,c)]
            want=0 if not a*b*c else Fraction(3)/(Fraction(8,a)+Fraction(8,b)+Fraction(8,c))
            self.assertAlmostEqual(harmonic_margin(x,y,z)[0],float(want))
