"""Development-selected rescue of abstentions, never override accepted labels."""
from fractions import Fraction
import numpy as np

def fit_rescue(scores,eligible,correct,min_n=20,min_precision=Fraction(9,10)):
    pool=sorted(((float(s),int(c)) for s,a,c in zip(scores,eligible,correct) if a),reverse=True)
    n=good=0;best=None
    for i,(s,c) in enumerate(pool):
        n+=1;good+=c
        if i+1<len(pool) and pool[i+1][0]==s:continue
        if n>=min_n and Fraction(good,n)>=min_precision:best=s
    return best

def features(left,right,lscore,rscore,cut):
    return (left==right)&(lscore<cut),np.minimum(lscore,rscore)

def evaluate(models,rows,dev,held,cols,thresholds,matrix,score):
    left,right=models['duplicated_clean'],models['signed_training']; base=thresholds['duplicated_clean']
    def evidence(ids,dose):
        x=matrix(rows,ids,cols,dose);a,am=score(left,x);b,bm=score(right,x)
        eligible,s=features(a,b,am,bm,base)
        return a,am,eligible,s
    ds=[];de=[];dc=[]
    for k in (-1,0,1):
        a,am,e,s=evidence(dev,k)
        ds.extend(s);de.extend(e);dc.extend(a==np.array([rows[i][0] for i in dev]))
    limit=fit_rescue(ds,de,dc)
    y=np.array([rows[i][0] for i in held]);result={}
    for k in (-2,-1,0,1,2):
        p,m,e,s=evidence(held,k);added=e&(s>=limit) if limit is not None else e&False; old=m>=base
        assert not np.any(added&old)
        result[str(k)]={'added_correct':int(np.sum(added&(p==y))),'added_wrong':int(np.sum(added&(p!=y)))}
    return {'cutoff':limit,'development_view_rows':len(ds),'eligible_dev_view_rows':int(sum(de)),'held':result}
