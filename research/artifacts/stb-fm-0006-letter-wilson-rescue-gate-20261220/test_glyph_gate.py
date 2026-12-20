import unittest,numpy as np
from glyph_gate import train,apply
class Tests(unittest.TestCase):
    def test_grouping_and_missing_group(self):
        cells=[[(12,.4,True,True)]*12+[(13,.8,True,False)]*12]*3
        self.assertEqual(train(cells),[.4,None])
        got=apply(np.array([12,13,12,12]),np.array([.4,.99,.39,.9]),np.array([True,True,True,False]),[.4,None])
        self.assertEqual(got.tolist(),[True,False,False,False])
