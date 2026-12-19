"""Choose class vote thresholds from a disjoint development set."""
from collections import defaultdict

def threshold(records, percent=98, minimum=40):
    if not 1<=percent<=100 or minimum<1:raise ValueError('invalid target')
    for q in (1,2,3):
        n=sum(s>=q for s,c in records)
        good=sum(s>=q and c for s,c in records)
        if n>=minimum and good*100>=percent*n:return q
    return 4

def calibrate(records, labels):
    groups=defaultdict(list)
    for p,s,correct in records:groups[p].append((s,correct))
    glob=threshold([(s,c) for p,s,c in records])
    out={}
    for p in labels:
        g=groups[p]
        # Insufficient predicted-class cohort falls back to the global rule.
        out[p]=threshold(g) if len(g)>=40 else glob
    return glob,out
