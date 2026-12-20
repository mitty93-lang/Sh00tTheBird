"""Fit contested-letter corroboration on disjoint development identities."""
import numpy as np
from sklearn.linear_model import LogisticRegression
from cell_gate import gate
from widened_rank import support

def features(a,s,b,p):
    row=np.arange(len(p)); r=np.argmax(a,axis=1)
    return np.column_stack([a[row,r]-a[row,p],s[row,p]-s[row,r],b[row,p]-b[row,r],
                            np.abs(s[row,p]-b[row,p])])

def calibrate(cells):
    x,y,ids=[np.concatenate([c[j] for c in cells]) for j in range(3)]
    train=ids%3==1
    audit={'fitted_rows':int(train.sum()),'fitted_identities':len(set(ids[train])),
           'calibration_rows':int((~train).sum()),'calibration_identities':len(set(ids[~train])),
           'fit_correct':int(y[train].sum()),'support_ceiling':0,'calibration_rows_by_dose':[]}
    assert not set(ids[train]).intersection(ids[~train])
    if len(set(y[train]))<2:
        return None,None,audit
    model=LogisticRegression(C=1,solver='lbfgs').fit(x[train],y[train])
    buckets=[]
    for f,z,i in cells:
        m=i%3!=1
        q=model.predict_proba(f[m])[:,1] if m.any() else []
        buckets.append(list(zip(q,z[m])))
    audit['support_ceiling']=support(buckets)
    audit['calibration_rows_by_dose']=[len(g) for g in buckets]
    cut=gate(buckets)
    return cut,model,audit
