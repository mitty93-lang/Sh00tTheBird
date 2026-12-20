import unittest,itertools
from cell_gate import gate
class Test(unittest.TestCase):
    def test_exhaustive_two_cells(self):
        for t in itertools.product((0,1),repeat=8):
            a,b=list(zip(range(4),t[:4])),list(zip(range(4),t[4:]))
            good=[q for q in range(4) if all(sum(ok for s,ok in v if s>=q)==4-q and q<=2 for v in (a,b))]
            self.assertEqual(gate([a,b],2),min(good,default=None))
    def test_does_not_mask_failed_cell(self):
        self.assertIsNone(gate([[(.5,1)]*200,[(.5,0)]*20]))
