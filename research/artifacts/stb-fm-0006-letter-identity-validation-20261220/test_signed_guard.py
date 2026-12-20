import itertools,unittest,numpy as np
from signed_guard import neighbors,corroborated
from dose_drift import signed_dose
class Test(unittest.TestCase):
    def test_cartesian_truth_table(self):
        cases=list(itertools.product(range(3),range(2),range(3),range(2),range(3),range(2)))
        q=[np.array(x,dtype=bool if i%2 else int) for i,x in enumerate(zip(*cases))]
        self.assertEqual(corroborated(*q).tolist(),[bool(b and d and f and a==c==e) for a,b,c,d,e,f in cases])
    def test_signed_conversion(self):
        r=[[i]*16 for i in range(16)];ids=list(range(16))
        for a,k in zip(neighbors(np.asarray(r,dtype=np.float32)/15,ids),(-1,1)):
            self.assertEqual(np.rint(a*15).astype(int).tolist(),[signed_dose(x,i,k) for x,i in zip(r,ids)])
        with self.assertRaises(ValueError):neighbors(r,[])
