"""Worst per-view gap against the pooled runner-up."""
from margin import margin

def rival_gap(vectors,w):
    leader,_=margin(vectors,w)
    pooled=[sum(x*y for x,y in zip(w,col)) for col in zip(*vectors)]
    rival=max((i for i in range(len(pooled)) if i!=leader),key=pooled.__getitem__)
    return leader,min(row[leader]-row[rival] for row in vectors)
