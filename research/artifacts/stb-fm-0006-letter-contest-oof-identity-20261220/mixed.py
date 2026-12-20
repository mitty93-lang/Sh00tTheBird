"""Allow two block offsets, discarding any correspondence ambiguous across them."""
from collections import defaultdict
from interval import unique_interval

def propose(left,right):
    lookup=defaultdict(list)
    for _,key,t in right:lookup[key].append(t)
    shifts={s-t for _,key,t in left for s in lookup[key] if abs(s-t)<=100}
    scored=[]
    for d in shifts:
        p=unique_interval(left,[(j,k,t-d) for j,k,t in right],0)
        if len(p)>=3:scored.append((len(p),d,p))
    scored.sort(key=lambda x:(-x[0],x[1]))
    if len(scored)>2 and scored[1][0]==scored[2][0]:
        return []
    edges={pair for _,_,pairs in scored[:2] for pair in pairs}
    f,r=defaultdict(set),defaultdict(set)
    for i,j in edges:f[i].add(j);r[j].add(i)
    return sorted((i,j) for i,j in edges if len(f[i])==len(r[j])==1)

def blocks(left,right):
    a,b=defaultdict(list),defaultdict(list)
    for label,item in left:a[label].append(item)
    for label,item in right:b[label].append(item)
    return sorted(pair for label in a.keys()|b.keys() for pair in propose(a[label],b[label]))
