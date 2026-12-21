"""Development-only cross-fit by identity; score from three separate margins."""
import numpy as np
from sklearn.linear_model import LogisticRegression
from cell_gate import gate

def crossfit(cells):
    xx,yy,ii=[np.concatenate([c[j] for c in cells]) for j in range(3)]
    if any(len(set(yy[ii%3!=j]))<2 for j in range(3)):
        return None,None
    oof=np.zeros(len(yy))
    for j in range(3):
        tr=ii%3!=j; te=~tr
        fit=LogisticRegression(C=1,solver='lbfgs').fit(xx[tr],yy[tr])
        if te.any():oof[te]=fit.predict_proba(xx[te])[:,1]
    buckets=[];at=0
    for x,y,i in cells:
        buckets.append(list(zip(oof[at:at+len(y)],y)));at+=len(y)
    return gate(buckets),LogisticRegression(C=1,solver='lbfgs').fit(xx,yy)
