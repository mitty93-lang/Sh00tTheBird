import unittest
from identity_validate import validate
class Test(unittest.TestCase):
    def test_validation_not_part_of_fit(self):
        ev=[(i,.6,True) for i in range(0,60,2)]
        odd=[(i,.7,False) for i in range(1,60,2)]
        self.assertEqual(validate([ev+odd]),(None,{'fit_threshold':.6,'validation_correct':0,'validation_wrong':30}))
        self.assertEqual(validate([ev+[(i,s,True) for i,s,_ in odd]])[0],.6)
