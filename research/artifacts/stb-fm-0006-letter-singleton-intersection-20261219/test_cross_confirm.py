import itertools
import unittest
import numpy as np
from cross_confirm import confirm
class Evidence(unittest.TestCase):
    def test_enumeration(self):
        pairs=list(itertools.product(range(4),repeat=6))
        a=np.array([p[:3] for p in pairs])
        b=np.array([p[3:] for p in pairs])
        labels,gaps,ok=confirm(a,b)
        for x,y,p,g,k in zip(a,b,labels,gaps,ok):
            sx,sy=sorted(x),sorted(y)
            self.assertEqual(bool(k),sx[-1]>sx[-2] and sy[-1]>sy[-2] and x[p]==sx[-1] and y[p]==sy[-1])
            self.assertEqual(g,min(sx[-1]-sx[-2],sy[-1]-sy[-2]))
    def test_invalid(self):
        with self.assertRaises(ValueError):confirm([[1]],[[1]])
