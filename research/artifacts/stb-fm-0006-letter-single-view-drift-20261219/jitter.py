"""Group coherent skew candidates with bounded timing tolerance and abstention."""
from collections import defaultdict
from interval import unique_interval

def repair(left,right):
    ix=defaultdict(list)
    for j,k,t in right:ix[k].append(t)
    ds={r-t+e for _,k,t in left for r in ix[k] for e in (-2,-1,0,1,2) if abs(r-t+e)<=100}
    kept=[]
    # Greedy support evaluated on unassigned observations. Do not use class.
    for _ in range(2):
        best=[]
        for shift in sorted(ds):
            rr=[(j,k,t-shift) for j,k,t in right]
            pairs=unique_interval(left,rr,2)
            if len(pairs)>=3:best.append((len(pairs),shift,tuple(pairs)))
        if not best:break
        top=max(score for score,_,_ in best)
        winners={edges for score,_,edges in best if score==top}
        if len(winners)!=1:break
        picked=winners.pop();kept.extend(picked)
        lset={i for i,_ in picked};rset={j for _,j in picked}
        left=[x for x in left if x[0] not in lset];right=[x for x in right if x[0] not in rset]
    return sorted(kept)

def blocks(left,right):
    a,b=defaultdict(list),defaultdict(list)
    for label,item in left:a[label].append(item)
    for label,item in right:b[label].append(item)
    return sorted(pair for label in a.keys()|b.keys() for pair in repair(a[label],b[label]))
