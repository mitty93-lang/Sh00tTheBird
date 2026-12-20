import unittest,itertools
from recovery_cohort import cohort
class Check(unittest.TestCase):
    def test_exhaustive(self):
        for bits in itertools.product((0,1),repeat=8):
            rows=[(str(i%4),i//4,i//4,bool(bits[i//4+6])) for i in range(6) if bits[i]]
            out=cohort(rows); ids={p for _,p,_,_ in rows}
            self.assertEqual(out['trace_count'],len(rows))
            self.assertEqual(out['ever_wrong'],len({p for _,p,_,ok in rows if not ok}))
            self.assertEqual(out['unique_examples'],len(ids))
            self.assertEqual(out['repeat_examples'],len({p for p in ids if sum(a==p for _,a,_,_ in rows)>1}))
    def test_duplicate(self):
        with self.assertRaises(ValueError):cohort([('a',1,1,True)]*2)
