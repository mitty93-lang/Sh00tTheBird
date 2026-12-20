import itertools
import unittest
from admissibility_audit import audit

class AuditTest(unittest.TestCase):
    def test_all_boolean_paths_against_literal_prefix(self):
        labels = list('ABCDEFGHIJKLMNOPQRSTUVWXYZ')
        for seen,b,a,s,o,above,correct in itertools.product((False,True),repeat=7):
            reasons = ['baseline_already_admitted','B_disagreement','A_disagreement','specialist_disagreement','original_label_disagreement','below_development_cutoff']
            controls = [not seen,b,a,s,o,above]
            reason = next((r for r,ok in zip(reasons,controls) if not ok),'added')
            self.assertEqual(audit(labels,[13],[seen],[b],[a],[s],[o],[int(above)],1,[correct]),
                             {'A-F':{},'G-M':{},'N-S':{reason+('_correct' if correct else '_wrong'):1},'T-Z':{}})

    def test_fixed_buckets_and_none_cutoff(self):
        buckets=audit(list('ABCDEFGHIJKLMNOPQRSTUVWXYZ'),[0,6,13,19],[False]*4,*([[True]*4]*4),[1]*4,None,[True]*4)
        self.assertEqual(list(buckets.values()),[{'below_development_cutoff_correct':1}]*4)
