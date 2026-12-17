from itertools import product
import unittest
from quant_gate import perturb,stable
class Checks(unittest.TestCase):
 def test_exact_pairing(self):
    for a,b,c in product((None,0,1,2),repeat=3):
        x={a,b,c}
        self.assertEqual(stable(a,b,c),next(iter(x)) if len(x)==1 else None)
 def test_all_coordinate_levels(self):
    for value,direction in product(range(16),(-1,1)):
        r=perturb([value]*16,direction)
        self.assertEqual(r,[sorted((0,15,value+direction*(1 if j%2==0 else -1)))[1] for j in range(16)])
