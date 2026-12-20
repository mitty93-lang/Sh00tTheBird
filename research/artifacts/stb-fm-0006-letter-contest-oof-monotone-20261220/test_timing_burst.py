import unittest
from timing_burst import burst
class Check(unittest.TestCase):
    def test_periods(self):
        for name,p in [('stagger',15),('pulse',23),('bipolar',266)]:
            for t in range(532):self.assertEqual(burst(t,name),burst(t+p,name))
    def test_invalid(self):
        with self.assertRaises(ValueError):burst(0,'unknown')
