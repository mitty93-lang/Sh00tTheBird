import itertools,unittest
from mask_gate import robust,counts
class TestMask(unittest.TestCase):
 def test_independent_exhaustive(self):
    seq=list(itertools.product(itertools.product((.1,.9),(False,True)),repeat=2))
    audited=0
    for frames in itertools.product(seq,repeat=3):
        for minimum in (1,2):
            possible=[]
            for threshold in sorted({s for f in frames for s,_ in f}):
                selected=[[correct for score,correct in f if score>=threshold] for f in frames]
                if all(len(r)>=minimum and sum(r)==len(r) for r in selected):possible.append(threshold)
            self.assertEqual(robust(frames,minimum),min(possible) if possible else None)
            audited+=1
    self.assertEqual(audited,8192)
 def test_pooled_hides_one_mask_failure_and_ties_stay_together(self):
    frames=[[(.8,True)]*100,[(.8,True)]*100,[(.8,True)]*25+[(.8,False)]]
    flat=sum(frames,[])
    self.assertEqual(robust([flat],100),.8)
    self.assertIsNone(robust(frames,25))
    self.assertEqual(counts(frames[-1],.8),dict(correct=25,wrong=1))
    self.assertEqual(counts(frames[-1],None),dict(correct=0,wrong=0))
