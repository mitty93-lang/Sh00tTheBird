import itertools,unittest
from pair_transitions import compare
class Test(unittest.TestCase):
    def test_every_small_transition(self):
        states=['skip','right','wrong'];pairs=[(0,8),(1,9),(2,7)];labels=[2,4,6]
        for a,b in itertools.product(itertools.product(range(3),repeat=3),repeat=2):
            def encode(c):return [(labels[i]+(q==2),i,j) for (i,j),q in zip(pairs,c) if q]
            got=compare(pairs,encode(a),encode(b),labels)
            self.assertEqual(got,{x:{y:sum(i==k and j==l for i,j in zip(a,b)) for l,y in enumerate(states)} for k,x in enumerate(states)})
    def test_identity_guards(self):
        for pairs,left in [([(0,1),(0,1)],[]), ([(0,1)],[(2,0,2)]), ([(0,1)],[(2,0,1),(3,0,1)])]:
            with self.assertRaises(ValueError):compare(pairs,left,[],[2])
