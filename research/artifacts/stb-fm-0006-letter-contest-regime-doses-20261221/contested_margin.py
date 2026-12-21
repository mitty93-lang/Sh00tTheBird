"""Measure corroboration against source A's specific rival, not an unrelated class."""
import numpy as np

def score(a,s,b,p):
    idx=np.arange(len(p))
    rival=np.argmax(a,axis=1)
    solo=(a==a[idx,rival][:,None]).sum(axis=1)==1
    return solo & (rival!=p),np.minimum(s[idx,p]-s[idx,rival],b[idx,p]-b[idx,rival])
