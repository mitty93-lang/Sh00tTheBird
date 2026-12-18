import unittest
from interval import unique_interval
class TestGuard(unittest.TestCase):
 def test_expanding_uncertainty_removes_wide_collision_without_reassignment(self):
  left=[(1,'x',100),(2,'y',200)]
  right=[(1,'x',107),(3,'x',120),(2,'y',193)]
  narrow=set(unique_interval(left,right,8))
  wide=set(unique_interval(left,right,24))
  self.assertEqual(narrow,{(1,1),(2,2)})
  self.assertEqual(narrow & wide,{(2,2)})
