"""Infer a shared block timestamp offset from unlabeled descriptor correspondences."""
from collections import defaultdict
from interval import unique_interval
GRID=(-96,-24,-8,0,8,24,96)

def infer(left,right,grid=GRID,support=3):
    scores=[]
    for shift in grid:
        pairs=unique_interval(left,[(j,k,t-shift) for j,k,t in right],0)
        scores.append((len(pairs),shift,pairs))
    scores.sort(key=lambda x:x[0],reverse=True)
    a=scores[0]
    if a[0]<support or a[0]==scores[1][0]:
        return None,[]
    return a[1],a[2]

def blocks(left,right):
    a,b=defaultdict(list),defaultdict(list)
    for label,item in left:a[label].append(item)
    for label,item in right:b[label].append(item)
    answer=[]; outcomes={}
    for label in sorted(a.keys()|b.keys()):
        shift,pairs=infer(a[label],b[label])
        outcomes[label]=shift
        answer.extend(pairs)
    return sorted(answer),outcomes
