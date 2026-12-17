import itertools,unittest
from margin_gate import GRID,select_weight,split_development
class Gate(unittest.TestCase):
 def test_independent_exhaustive_rank(self):
    choices=[(.5,.1,True),(.8,.1,False),(.7,.5,True),(.9,.6,True)]
    vectors=list(itertools.product(choices,repeat=2))
    cases=0
    for paths in itertools.product(vectors,repeat=2):
        ranks=[]
        for j in GRID:
            fitted=[list((((4-j)*c+j*m)/4,g) for c,m,g in frame) for frame in paths]
            valid=[]
            for cut in {s for rows in fitted for s,_ in rows}:
                accepted=[[g for s,g in r if s>=cut] for r in fitted]
                if all(a and all(a) for a in accepted):valid.append((cut,tuple(map(len,accepted))))
            if valid:
                sizes=min(valid)[1]
                ranks.append((min(sizes),sum(sizes),-j))
        self.assertEqual(select_weight(paths,1),-max(ranks)[2] if ranks else 0)
        cases+=1
    self.assertEqual(cases,256)
 def test_disjoint_rows_and_fallback(self):
    a,b=split_development(range(100));self.assertEqual(len(a)+len(b),100)
    self.assertTrue(set(a).isdisjoint(b))
    self.assertEqual(select_weight([[(.9,.2,False)]],1),0)
