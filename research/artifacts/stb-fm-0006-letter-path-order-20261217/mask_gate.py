"""Choose one consensus cutoff requiring precision separately in each development mask."""
from itertools import groupby
def robust(frames,minimum=25,numerator=98,denominator=100):
    if not frames or minimum<1 or not 0<=numerator<=denominator:
        raise ValueError('invalid coverage or precision requirement')
    scores=sorted(((s,i,g) for i,rows in enumerate(frames) for s,g in rows),reverse=True)
    n=[0]*len(frames);good=[0]*len(frames);cut=None
    for score, group in groupby(scores, key=lambda r:r[0]):
        for _,i,correct in group:
            n[i]+=1;good[i]+=bool(correct)
        if all(t>=minimum and c*denominator>=numerator*t for t,c in zip(n,good)):
            cut=float(score)
    return cut

def counts(rows,cut):
    flags=[c for s,c in rows if cut is not None and s>=cut]
    return dict(correct=sum(bool(c) for c in flags),wrong=sum(not c for c in flags))
