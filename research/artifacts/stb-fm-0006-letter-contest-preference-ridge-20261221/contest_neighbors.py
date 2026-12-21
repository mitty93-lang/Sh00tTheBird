"""Identity-balanced five-neighbor corroboration fit on development only."""
import numpy as np
from cell_gate import gate
from widened_rank import support

def build(x,y,ids):
    # One representative per identity prevents copies across doses voting repeatedly.
    uniq=sorted(set(ids))
    centers=np.array([np.median(x[ids==i],axis=0) for i in uniq])
    label=np.array([np.min(y[ids==i]) for i in uniq])
    scale=np.std(centers,axis=0) if uniq else np.ones(x.shape[1])
    return centers,label,np.where(scale>0,scale,1),np.asarray(uniq)

def rank(model, rows):
    center,label,scale,ids=model
    d=((rows[:,None,:]-center[None,:,:])/scale)**2
    order=np.argsort(d.sum(axis=2),axis=1,kind='stable')[:,:5]
    return label[order].mean(axis=1)

def calibrate(cells):
    xx,yy,ii=[np.concatenate([c[j] for c in cells]) for j in range(3)]
    fit=ii%3==1
    model=build(xx[fit],yy[fit],ii[fit])
    audit=dict(fit_identities=len(model[3]),calibration_identities=len(set(ii[~fit])),
               positive_fit_identities=int(model[1].sum()))
    assert not set(model[3]).intersection(ii[~fit])
    if len(model[3])<5:return None,None,audit
    groups=[]
    for x,y,i in cells:
        ok=i%3!=1
        groups.append(list(zip(rank(model,x[ok]),y[ok])))
    audit.update(support_ceiling=support(groups),calibration_rows_by_dose=[len(g) for g in groups])
    return gate(groups),model,audit
