import itertools,math,unittest
from collections import Counter
import numpy as np
from learned_pairs import pair_order,code
class Check(unittest.TestCase):
    def test_oracle(self):
        rng=np.random.default_rng(322)
        a=rng.integers(0,4,(128,6));y=rng.integers(0,3,128);scores=[]
        for i,j in itertools.combinations(range(6),2):
            z=a[:,i]*16+a[:,j];xz,yz=Counter(z),Counter(y)
            v=sum(n*math.log(n*len(y)/(xz[x]*yz[k]))/len(y) for (x,k),n in Counter(zip(z,y)).items())
            scores.append((-v,i,j))
        chosen=[];free=set(range(6))
        for _,i,j in sorted(scores):
            if {i,j}<=free:chosen.append((i,j));free-={i,j}
        self.assertEqual(pair_order(a,y),chosen)
        np.testing.assert_equal(code(a/15,chosen),[[int(r[i])*16+int(r[j]) for i,j in chosen] for r in a])
