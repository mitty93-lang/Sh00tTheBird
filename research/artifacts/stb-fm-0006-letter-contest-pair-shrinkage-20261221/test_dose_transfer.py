import unittest
from dose_transfer import audit
class Test(unittest.TestCase):
    def test_insufficient_transfer(self):
        a=[(.9,1)]*20;b=[(.9,0)]*20
        q,r=audit([a,a,b])
        self.assertIsNone(q)
        self.assertEqual(r[2],{'threshold':.9,'correct':0,'wrong':20,'pass':False})
    def test_supported(self):
        self.assertEqual(audit([[ (.7,1)]*20]*3)[0],.7)
