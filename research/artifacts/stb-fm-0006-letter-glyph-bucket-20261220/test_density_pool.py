import itertools,unittest
import numpy as np
from density_pool import pool
class Test(unittest.TestCase):
 def test_every_small_two_class_distribution(self):
  for a,b in itertools.product(range(17),repeat=2):
   self.assertEqual(pool([[a/16,1-a/16]],[[b/16,1-b/16]]).tolist(),[[(a+b)/32,1-(a+b)/32]])
  with self.assertRaises(ValueError):pool([[1,0]],[[1]])
