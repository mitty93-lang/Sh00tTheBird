import itertools
import unittest
from interval import unique_interval


class IntervalTest(unittest.TestCase):
    def test_exhaustive_finite_oracle(self):
        items = [(k,t) for k in 'ab' for t in (-1,0,1)]
        seq = list(itertools.product(items, repeat=2))
        cases = 0
        for a,b,q in itertools.product(seq,seq,range(3)):
            x = [(i,*v) for i,v in enumerate(a)]
            y = [(i,*v) for i,v in enumerate(b)]
            edges = [(i,j) for i,k,t in x for j,h,s in y if k==h and abs(t-s)<=q]
            wanted = sorted((i,j) for i,j in edges
                            if sum(k==i for k,_ in edges)==sum(k==j for _,k in edges)==1)
            self.assertEqual(unique_interval(x,y,q),wanted)
            cases+=1
        self.assertEqual(cases,3888)

    def test_no_partial_ambiguous_matching(self):
        a=[(0,'A',15),(1,'A',16)]
        b=[(0,'A',23),(1,'A',24)]
        self.assertEqual(unique_interval(a,b,8),[])
        self.assertEqual(unique_interval(a[:1],b[:1],8),[(0,0)])
        self.assertEqual(unique_interval(a[:1],b[:1],7),[])
        self.assertEqual(unique_interval(a[:1],[],8),[])

    def test_invalid_tolerance(self):
        for q in (-1,True,1.0):
            with self.assertRaises(ValueError):
                unique_interval([],[],q)
