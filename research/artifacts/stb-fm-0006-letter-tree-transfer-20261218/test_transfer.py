import unittest
import numpy as np
from transfer import mask,grouped,TRAIN_MASKS,HELD_MASK
class Checks(unittest.TestCase):
 def test_exact_independent_cell_oracle(self):
    a=np.ones((12,32));b=a
    for i,s in enumerate(TRAIN_MASKS,1):b=mask(b,s,i,4)
    for i in range(len(a)):
        for j in range(32):
            want=0 if i%4 and j%16 in TRAIN_MASKS[i%4-1] else 1
            self.assertEqual(b[i,j],want)
    self.assertTrue(a.all());self.assertNotIn(HELD_MASK,TRAIN_MASKS)
 def test_dedup_never_revisits_features(self):
    rows=[(0,*[i%16]*16) for i in range(16001)]
    self.assertEqual(sorted(sum(grouped(rows),[])),list(range(16)))
