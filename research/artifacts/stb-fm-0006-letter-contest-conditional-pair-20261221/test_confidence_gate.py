import unittest
from confidence_gate import lower,gate,Z
class Test(unittest.TestCase):
    def test_score_test_inversion(self):
        for n in range(1,121):
            for k in range(n+1):
                self.assertEqual(lower(k,n)>=.9,(k/n-.9)>=Z*(.09/n)**.5)
    def test_support_and_one_failed_cell(self):
        self.assertIsNone(gate([[(.5,1)]*19]))
        self.assertIsNone(gate([[(.5,1)]*100,[(.5,0)]*20]))
        self.assertEqual(gate([[(.5,1)]*30]),.5)
