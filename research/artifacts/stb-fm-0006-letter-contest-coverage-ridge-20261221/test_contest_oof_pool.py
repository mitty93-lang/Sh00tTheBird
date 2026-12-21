import itertools
import unittest
from contest_oof_pool import combine
class PoolTest(unittest.TestCase):
    def test_all_small_corrupted_partitions_against_literal(self):
        ref=[([0],[0]),([1],[1])]
        for mask in itertools.product(range(3),repeat=4):
            a=[x for x in mask[:2] if x!=2];b=[x for x in mask[2:] if x!=2]
            valid=sorted(a+b)==[0,1]
            regime=[(a,10),(b,11)]
            if valid:self.assertEqual(combine([0,1],ref,regime),ref+regime)
            else:
                with self.assertRaises(ValueError):combine([0,1],ref,regime)
    def test_no_occurrence_can_hide_another_missing(self):
        a=[([0,1],None),([2,3],None)]
        b=[([1,2],None),([3,0],None)]
        self.assertEqual(combine(range(4),a,b),a+b)
        with self.assertRaises(ValueError):combine(range(4),a,[([0,1],None),([1,3],None)])
        with self.assertRaises(ValueError):combine([0,0],a,b)
