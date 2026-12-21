"""Bound the influence of large matched training-regime logit differences."""
from collections import defaultdict
import numpy as np

def differences(x,ids,dose,regime):
    groups=defaultdict(list)
    for j,row in enumerate(x):
        groups[(ids[j],dose[j],np.argmax(row[4:30]),np.argmax(row[30:56]))].append(j)
    result=[]
    for subset in groups.values():
        z=np.asarray(subset); kinds=np.unique(regime[z])
        if len(kinds)==2:
            a,b=(x[z[regime[z]==k],:4].mean(axis=0) for k in kinds)
            result.append(a-b)
    return np.asarray(result).reshape(-1,4)

def huber(v,d,delta=.1):
    if not len(d):return 0.,np.zeros_like(v)
    z=d@v
    a=np.abs(z)
    value=np.where(a<=delta,z*z,2*delta*a-delta**2).mean()/4
    gradient=d.T@np.clip(z,-delta,delta)/(2*len(d))
    return float(value),gradient
