"""Coalesce only truly matched OOF training records across fold regimes."""
from collections import defaultdict
import numpy as np

def lower_envelope(a):
    out=a.mean(axis=0)
    out[:4]=[a[:,0].max(),a[:,1].min(),a[:,2].min(),a[:,3].max()]
    return out

def coalesce(batches,envelope=False):
    if len(batches)%3:raise ValueError('every fold must describe all three doses')
    groups=defaultdict(list)
    before=0
    for position,(x,y,ids) in enumerate(batches):
        if x.ndim!=2 or x.shape[1]!=407:
            raise ValueError('expected symmetric contender feature block')
        for row,ok,i in zip(x,y,ids,strict=True):
            p=int(np.argmax(row[4:30]));r=int(np.argmax(row[30:56]))
            groups[(int(i),position%3,p,r)].append((row,int(ok)))
            before+=1
    result=[]
    for (i,k,p,r),w in sorted(groups.items()):
        if len({ok for _,ok in w})!=1:raise ValueError('conflicting correctness for a matched candidate')
        a=np.asarray([v for v,_ in w])
        result.append((lower_envelope(a) if envelope else a.mean(axis=0),w[0][1],i))
    if not result:return batches,dict(before=before,after=0,matched_groups=0)
    x,y,i=map(np.asarray,zip(*result))
    return [(x,y,i)],dict(before=before,after=len(result),matched_groups=sum(len(x)>1 for x in groups.values()))
