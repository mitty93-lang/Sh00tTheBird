import unittest
from identity_gate import choose
class Test(unittest.TestCase):
    def test_repetition_never_adds_support(self):
        self.assertIsNone(choose([[(1,.5,True)]*25]*3))
    def test_one_failure_per_identity(self):
        good=[(i,.8,True) for i in range(25)]
        self.assertEqual(choose([good,[(0,.8,False)]]),.8)
        self.assertIsNone(choose([good,[(i,.8,False) for i in range(3)]]))
