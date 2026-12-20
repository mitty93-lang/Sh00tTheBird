"""Fit a disputed class scorer on training rows only; no dev refit."""
import numpy as np
from sklearn.linear_model import LogisticRegression
from cell_gate import gate
from widened_rank import support

def calibrate(training,development):
    x,y,i=[np.concatenate([c[j] for c in training]) for j in range(3)]
    settings=[set(c[2]) for c in development]
    if any(set(i).intersection(ids) for ids in settings):
        raise ValueError('training and calibration identities overlap')
    meta=dict(fit_identities=len(set(i)),fit_rows=len(y),fit_correct=int(y.sum()),
              dev_identities=len(set().union(*settings)),dev_rows_by_dose=[len(c[1]) for c in development],
              support_ceiling=0)
    if len(set(y))<2:return None,None,meta
    model=LogisticRegression(C=1,solver='lbfgs').fit(x,y)
    buckets=[]
    for fx,z,_ in development:
        bins=model.predict_proba(fx)[:,1] if len(z) else []
        buckets.append(list(zip(bins,z)))
    meta['support_ceiling']=support(buckets)
    return gate(buckets),model,meta
