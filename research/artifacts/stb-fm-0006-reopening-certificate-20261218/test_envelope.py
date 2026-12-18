from itertools import product
import unittest
from envelope import envelope,certificate
from reopen_gate import guards
class Checks(unittest.TestCase):
 def test_exhaustive_against_published_guard(self):
    sets=[tuple(x for i,x in enumerate((None,0,1)) if mask&(1<<i)) for mask in range(1,8)]
    n=0
    for opts in product(sets,repeat=5):
        truth={guards(row)[1][-1] for row in product(*opts)}
        self.assertEqual(envelope(opts),truth);n+=1
    self.assertEqual(n,16807)
 def test_order_matters_and_invalid(self):
    a=certificate([(1,),(None,1),(1,),(1,)])
    self.assertEqual(a['invariant_admitted_label'],1)
    b=certificate([(1,),(1,),(None,1),(1,)])
    self.assertTrue(b['abstention_possible'])
    self.assertIsNone(b['invariant_admitted_label'])
    with self.assertRaises(ValueError):envelope([(True,)])
